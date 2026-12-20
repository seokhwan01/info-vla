"""Trajectory replay and language metadata for Info-VLA training."""

import dataclasses
import hashlib
import json
import logging
import math
from pathlib import Path
import tempfile

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Sampler, Subset

from openpi.models.model import Observation
from openpi.shared import normalize
from openpi.training import data_loader
from openpi import transforms


def _instruction(text: str) -> str:
    return text.strip().replace("_", " ").replace("\n", " ")


def _episode_tasks(episode: dict) -> set[str]:
    return {_instruction(task) for task in episode["tasks"]}


def _episode_ranges(metadata):
    start = 0
    for episode_id, episode in sorted(metadata.episodes.items()):
        end = start + episode["length"]
        yield episode_id, _episode_tasks(episode), range(start, end)
        start = end


class ReplayDataset(Dataset):
    def __init__(self, paths: list[Path]):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return torch.load(self.paths[index], map_location="cpu", weights_only=False)


def _load_replay(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text())
    paths = [directory / f"{index}.pt" for index in range(manifest["num_frames"])]
    if not paths or not all(path.is_file() for path in paths):
        raise RuntimeError(f"Replay memory is incomplete: {directory}")
    return paths, manifest["instructions"]


def _save_replay(directory, dataset, episodes, seed, *, norm_stats=None):
    """Persist one complete, randomly chosen demonstration per instruction."""
    if directory.exists():
        return
    candidates = {}
    for episode_id, instructions, frames in episodes:
        for instruction in sorted(instructions):
            candidates.setdefault(instruction, []).append((episode_id, frames))
    if not candidates:
        raise ValueError("The task dataset has no demonstrations to store for replay")

    rng = np.random.default_rng(seed)
    chosen = {}
    for instruction, options in sorted(candidates.items()):
        episode_id, frames = options[int(rng.integers(len(options)))]
        chosen[episode_id] = frames

    # Atomic publication allows a resumed run to use the same selected trajectories.
    with tempfile.TemporaryDirectory(prefix="replay-", dir=directory.parent) as temporary:
        temporary = Path(temporary)
        count = 0
        for frames in chosen.values():
            for index in frames:
                torch.save(dataset[index], temporary / f"{count}.pt")
                count += 1
        manifest = {
            "episode_ids": sorted(chosen),
            "instructions": sorted(candidates),
            "num_frames": count,
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if norm_stats is not None:
            normalize.save(temporary, norm_stats)
        temporary.rename(directory)


def _load_plan_norm_stats(plan_path: Path, num_stages: int):
    plan = json.loads(plan_path.read_text())
    if plan["normalization"] != "per_task_quantile" or len(plan["tasks"]) < num_stages:
        raise ValueError(f"Expected at least {num_stages} stages with per-task quantile stats in {plan_path}")

    stats = []
    for task in plan["tasks"][:num_stages]:
        task_id = task["suite_task_id"]
        directory = plan_path.parent / "normalization" / f"task_{task_id:02d}"
        path = directory / "norm_stats.json"
        contents = path.read_bytes()
        expected_hash = task.get("norm_stats_sha256")
        if expected_hash is not None and hashlib.sha256(contents).hexdigest() != expected_hash:
            raise ValueError(f"Normalization stats differ from the stats recorded in {plan_path}: {path}")
        stats.append(normalize.deserialize_json(contents.decode()))
    return stats


def _load_plan_stage(plan_path: Path, stage: int):
    plan = json.loads(plan_path.read_text())
    task = plan["tasks"][stage]
    indices_path = plan_path.parent / task["indices"]
    if hashlib.sha256(indices_path.read_bytes()).hexdigest() != task["indices_sha256"]:
        raise ValueError(f"Frame indices changed after the plan was created: {indices_path}")
    indices = np.load(indices_path, allow_pickle=False)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or not len(indices):
        raise ValueError(f"Expected a nonempty array of integer frame indices in {indices_path}")
    if indices.min() < 0 or len(np.unique(indices)) != len(indices) or len(indices) != task["num_frames"]:
        raise ValueError(f"Invalid frame indices in {indices_path}")
    return plan["repo_id"], Path(plan["data_root"]), indices.tolist()


def _select_plan_episodes(episodes, current_indices):
    selected = set(current_indices)
    complete = [episode for episode in episodes if selected.issuperset(episode[2])]
    if set(index for _, _, frames in complete for index in frames) != selected:
        raise ValueError("Info-VLA plan indices must select complete trajectories")
    return complete


class MixedSampler(Sampler):
    """Sample current frames and uniformly sampled replay frames in every local batch."""

    def __init__(self, current_size, replay_size, batch_size, seed, replay_fraction):
        if current_size <= 0 or batch_size <= 0:
            raise ValueError("Info-VLA requires current-task samples and a positive local batch size")
        self.current_size = current_size
        self.replay_size = replay_size
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.replay_count = 0
        if replay_size:
            if batch_size < 2:
                raise ValueError("Info-VLA replay requires a local batch size of at least two")
            if replay_fraction is None:
                replay_fraction = replay_size / (replay_size + current_size)
            if not 0 < replay_fraction < 1:
                raise ValueError("Info-VLA replay fraction must be between zero and one")
            self.replay_count = min(batch_size - 1, max(1, round(batch_size * replay_fraction)))
        self.current_count = batch_size - self.replay_count
        self.num_batches = max(1, math.ceil(current_size / self.current_count))

    def __len__(self):
        return self.num_batches * self.batch_size

    def __iter__(self):
        order = torch.randperm(self.current_size, generator=self.generator)
        needed = self.num_batches * self.current_count
        if needed > len(order):
            padding = torch.randint(self.current_size, (needed - len(order),), generator=self.generator)
            order = torch.cat([order, padding])
        for index in range(self.num_batches):
            start = index * self.current_count
            current = order[start:start + self.current_count]
            if self.replay_count <= self.replay_size:
                replay = torch.randperm(self.replay_size, generator=self.generator)[:self.replay_count]
            else:
                replay = torch.randint(self.replay_size, (self.replay_count,), generator=self.generator)
            indices = torch.cat([current, replay + self.current_size])
            yield from indices[torch.randperm(self.batch_size, generator=self.generator)].tolist()


class TaggedDataset(Dataset):
    def __init__(self, dataset, is_replay: bool):
        self.dataset = dataset
        self.is_replay = is_replay

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return {**self.dataset[index], "is_replay": np.bool_(self.is_replay)}


class InfoVLADataLoader(data_loader.DataLoaderImpl):
    """Expose the metadata for the same batch consumed by the policy."""

    batch_metadata = None

    def __iter__(self):
        for batch in self._data_loader:
            self.batch_metadata = {
                key: batch[key]
                for key in ("instruction_tokens", "instruction_mask", "instruction_id", "is_replay")
            }
            yield Observation.from_dict(batch), batch["actions"]


def create_info_vla_loader(config, repo_id, checkpoint_dir, previous_dirs, rank, world_size):
    data_config = config.data.create(config.assets_dirs / repo_id, config.model)
    if data_config.rlds_data_dir is not None:
        raise ValueError("Info-VLA requires a LeRobot dataset with episode metadata")
    plan_stats = None
    if config.info_vla_norm_plan is not None:
        plan_stats = _load_plan_norm_stats(Path(config.info_vla_norm_plan), len(previous_dirs) + 1)
        data_config = dataclasses.replace(
            data_config, norm_stats=plan_stats[-1], use_quantile_norm=True, use_safe_quantile_norm=False
        )

    # Preserve a pure language condition even when pi0.5 tokenizes the robot state into the prompt.
    model_transforms = data_config.model_transforms
    if not any(isinstance(transform, transforms.TokenizePrompt) for transform in model_transforms.inputs):
        raise ValueError("Info-VLA requires the pi0/pi0.5 prompt tokenizer")
    data_config = dataclasses.replace(data_config, model_transforms=dataclasses.replace(
        model_transforms,
        inputs=tuple(
            dataclasses.replace(transform, include_instruction=True)
            if isinstance(transform, transforms.TokenizePrompt) else transform
            for transform in model_transforms.inputs
        ),
    ))

    replay_datasets = []
    seen_instructions = set()
    for stage, previous in enumerate(previous_dirs):
        replay_dir = previous / "replay"
        paths, instructions = _load_replay(replay_dir)
        seen_instructions.update(instructions)
        if plan_stats is not None:
            norm_stats = plan_stats[stage]
        elif (replay_dir / "norm_stats.json").is_file():
            norm_stats = normalize.load(replay_dir)
        else:
            # Older replay buffers contain raw frames and used assets outside the checkpoint.
            source_repo_id = Path(repo_id).with_name(previous.name)
            source_config = config.data.create(config.assets_dirs / source_repo_id, config.model)
            norm_stats = source_config.norm_stats
        replay_config = dataclasses.replace(data_config, norm_stats=norm_stats)
        replay = data_loader.transform_dataset(ReplayDataset(paths), replay_config)
        replay_datasets.append(TaggedDataset(replay, is_replay=True))

    source_repo = repo_id
    root = None
    plan_indices = None
    if config.info_vla_use_plan_data:
        if config.info_vla_norm_plan is None:
            raise ValueError("--info-vla-use-plan-data requires --info-vla-norm-plan")
        source_repo, root, plan_indices = _load_plan_stage(
            Path(config.info_vla_norm_plan), len(previous_dirs)
        )

    dataset_kwargs = {"root": root} if root is not None else {}
    metadata = lerobot_dataset.LeRobotDatasetMetadata(source_repo, **dataset_kwargs)
    raw_dataset = data_loader.create_torch_dataset(
        data_config, config.model.action_horizon, config.model, source_repo, **dataset_kwargs
    )
    episodes = list(_episode_ranges(metadata))
    # The repository also supports datasets already containing historical demonstrations.
    # Use their new-instruction episodes as the current dataset and the saved replay memory as history.
    if plan_indices is not None:
        current_episodes = _select_plan_episodes(episodes, plan_indices)
        current_indices = plan_indices
    else:
        new_episodes = [episode for episode in episodes if episode[1] - seen_instructions]
        current_episodes = new_episodes or episodes
        current_indices = [index for _, _, frames in current_episodes for index in frames]
    if rank == 0 and not (checkpoint_dir / "replay").exists():
        _save_replay(
            checkpoint_dir / "replay", raw_dataset, current_episodes, config.seed + len(previous_dirs),
            norm_stats=data_config.norm_stats,
        )
        # Do not reuse a LeRobot video decoder opened in the main process inside workers.
        del raw_dataset
        raw_dataset = data_loader.create_torch_dataset(
            data_config, config.model.action_horizon, config.model, source_repo, **dataset_kwargs
        )
    if world_size > 1:
        torch.distributed.barrier()

    current = data_loader.transform_dataset(Subset(raw_dataset, current_indices), data_config)
    replay_size = sum(len(dataset) for dataset in replay_datasets)
    combined = ConcatDataset([TaggedDataset(current, is_replay=False), *replay_datasets])
    local_batch_size = config.batch_size // world_size
    sampler = MixedSampler(len(current), replay_size, local_batch_size, config.seed + rank, config.info_vla_replay_fraction)
    logging.info("Info-VLA %s: current=%d replay=%d frames, replay per local batch=%d", repo_id, len(current), replay_size, sampler.replay_count)
    loader = data_loader.TorchDataLoader(
        combined,
        local_batch_size=local_batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        seed=config.seed + rank,
        framework="pytorch",
    )
    return InfoVLADataLoader(data_config, loader)
