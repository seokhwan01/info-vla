import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import safetensors.torch
import torch
from torch import nn
from torch.nn import functional as F

from openpi.agents.info_vla import InfoVLAAgent
from openpi.agents import info_vla_data
from openpi.agents.info_vla_data import MixedSampler, ReplayDataset, _load_replay, _save_replay
from openpi.agents.info_vla_losses import CMIHeads, pool_vision, replay_anchor_loss
from openpi.models_pytorch.info_vla_lora import LoRALinear, enable_lora, restore_lora_architecture
from openpi.shared import normalize
from openpi.training.config import DataConfig
from openpi import transforms


def test_rac_uses_all_teacher_negatives_and_only_replay_queries():
    student = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], requires_grad=True)
    teacher = student.detach().clone().requires_grad_(True)
    replay = torch.tensor([True, False, False])
    labels = torch.arange(3)
    loss = replay_anchor_loss(student, teacher, replay, labels, 0.5)
    expected = F.cross_entropy(F.normalize(student[:1]) @ F.normalize(teacher).T / 0.5, labels[:1])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert teacher.grad is None
    assert student.grad[1:].count_nonzero() == 0


def test_cmi_matches_pairwise_mlp_and_conditional_infonce():
    torch.manual_seed(0)
    student = torch.randn(3, 4, requires_grad=True)
    teacher = torch.randn(3, 4, requires_grad=True)
    language = torch.randn(3, 4)
    ids = torch.tensor([1, 1, 2])
    heads = CMIHeads(4, hidden_dim=8, marginal_dim=5)

    mi, mc = heads(student, teacher, language, ids, ids, torch.arange(3))
    explicit_scores = torch.stack([
        torch.cat([heads.score(torch.cat([student[i], teacher[j], language[i]])) for j in range(3)])
        for i in range(3)
    ])
    expected_mi = F.cross_entropy(explicit_scores.masked_fill(ids[:, None] != ids[None, :], -torch.inf), torch.arange(3))
    expected_mc = F.kl_div(heads.marginal(student).softmax(-1).mean(0).log(), heads.marginal(teacher).softmax(-1).mean(0), reduction="sum")
    torch.testing.assert_close(mi, expected_mi)
    torch.testing.assert_close(mc, expected_mc)
    (mi + mc).backward()
    assert teacher.grad is None
    assert student.grad is not None
    assert all(parameter.grad is not None for parameter in heads.parameters())


def test_pool_vision_ignores_language_and_missing_camera():
    prefix = torch.tensor([[[1.0], [3.0], [10.0], [20.0], [100.0]]])
    pooled = pool_vision(prefix, [torch.tensor([True]), torch.tensor([False])], language_length=1)
    torch.testing.assert_close(pooled, torch.tensor([[2.0]]))


def test_replay_trajectory_is_persisted_and_mixed(tmp_path):
    dataset = [{"index": index} for index in range(7)]
    episodes = [(0, {"a"}, range(0, 2)), (1, {"a"}, range(2, 4)), (2, {"b"}, range(4, 7))]
    directory = tmp_path / "replay"
    _save_replay(directory, dataset, episodes, seed=1)
    paths, instructions = _load_replay(directory)
    assert instructions == ["a", "b"]
    assert len(paths) == 5
    replay = ReplayDataset(paths)
    indices = [replay[index]["index"] for index in range(len(replay))]
    assert indices[:2] in ([0, 1], [2, 3])
    assert indices[2:] == [4, 5, 6]
    _save_replay(directory, dataset, episodes, seed=2)
    assert [replay[index]["index"] for index in range(len(replay))] == indices

    sampler = MixedSampler(10, len(replay), 4, seed=2, replay_fraction=0.25)
    sampled = list(sampler)
    assert len(sampled) == len(sampler)
    for offset in range(0, len(sampled), 4):
        assert sum(index >= 10 for index in sampled[offset:offset + 4]) == 1
    assert set(range(10)).issubset(sampled)


@pytest.mark.parametrize("legacy_qv", [False, True])
def test_lora_checkpoint_restores_inference_architecture(tmp_path, legacy_qv):
    def layer(attention_names, mlp_names):
        block = nn.Module()
        block.self_attn = nn.ModuleDict({name: nn.Linear(4, 4) for name in attention_names})
        block.mlp = nn.ModuleDict({name: nn.Linear(4, 4) for name in mlp_names})
        return block

    def policy():
        vlm = nn.Module()
        vlm.language_model = nn.Module()
        vlm.language_model.layers = nn.ModuleList([
            layer(("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj"))
        ])
        vlm.vision_tower = nn.Module()
        vlm.vision_tower.vision_model = nn.Module()
        vlm.vision_tower.vision_model.encoder = nn.Module()
        vlm.vision_tower.vision_model.encoder.layers = nn.ModuleList([
            layer(("q_proj", "k_proj", "v_proj", "out_proj"), ("fc1", "fc2"))
        ])
        vlm.multi_modal_projector = nn.Linear(4, 4)
        model = nn.Module()
        model.paligemma_with_expert = nn.Module()
        model.paligemma_with_expert.paligemma = vlm
        model.paligemma_with_expert.gemma_expert = nn.Linear(4, 4)
        return model

    model = policy()
    enable_lora(model, rank=2, legacy_qv=legacy_qv)
    adapters = {name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    assert len(adapters) == (2 if legacy_qv else 13)
    vlm = model.paligemma_with_expert.paligemma
    assert all(parameter.requires_grad == name.endswith((".lora_a", ".lora_b"))
               for name, parameter in vlm.named_parameters())
    assert all(parameter.requires_grad for parameter in model.paligemma_with_expert.gemma_expert.parameters())
    x = torch.randn(2, 4)
    sum(module(x).square().mean() for module in adapters.values()).backward()
    assert all(module.lora_b.grad is not None for module in adapters.values())
    with torch.no_grad():
        for module in adapters.values():
            module.lora_b.fill_(0.2)
    path = tmp_path / "model.safetensors"
    safetensors.torch.save_model(model, path)

    restored = policy()
    restore_lora_architecture(restored, path)
    safetensors.torch.load_model(restored, path)
    restored_adapters = {name: module for name, module in restored.named_modules() if isinstance(module, LoRALinear)}
    assert restored_adapters.keys() == adapters.keys()
    for name, module in adapters.items():
        torch.testing.assert_close(module(x), restored_adapters[name](x))


def test_agent_step_uses_paired_teacher_inputs_and_backpropagates():
    class TinyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.prefix = nn.Parameter(torch.randn(3, 5, 4))
            self.embedding = nn.Embedding(8, 4)

        @property
        def paligemma_with_expert(self):
            return SimpleNamespace(embed_language_tokens=self.embedding)

        def _preprocess_observation(self, observation, train):
            return None, [torch.ones(3, dtype=torch.bool)], None, None, None

        def sample_noise(self, shape, device):
            return torch.randn(shape, device=device)

        def sample_time(self, batch_size, device):
            return torch.rand(batch_size, device=device)

        def forward(self, observation, actions, noise, time, dill, preprocessed_observation):
            self.last_inputs = (noise, time, preprocessed_observation)
            loss = (self.prefix.mean() - actions).square()
            return None, loss, None, self.prefix

    agent = InfoVLAAgent.__new__(InfoVLAAgent)
    agent.model = TinyPolicy()
    agent.teacher = TinyPolicy().requires_grad_(False)
    agent.heads = CMIHeads(4, hidden_dim=8, marginal_dim=5)
    agent.lambda_rac = agent.lambda_cmi = 0.1
    agent.temperature = 0.07
    agent.loader = SimpleNamespace(batch_metadata={
        "instruction_tokens": torch.tensor([[1, 2], [1, 2], [3, 4]]),
        "instruction_mask": torch.ones(3, 2, dtype=torch.bool),
        "instruction_id": torch.tensor([0, 0, 1]),
        "is_replay": torch.tensor([True, False, False]),
    })
    observation = SimpleNamespace(tokenized_prompt=torch.zeros(3, 1, dtype=torch.long))
    loss = agent.compute_loss(observation, torch.randn(3, 2, 4), torch.device("cpu"))
    parts = agent.last_losses
    torch.testing.assert_close(loss.detach(), parts["bc"] + 0.1 * (parts["rac"] + parts["mi"] + parts["mc"]))
    assert all(a is b for a, b in zip(agent.model.last_inputs, agent.teacher.last_inputs))
    loss.backward()
    assert agent.model.prefix.grad is not None
    assert all(parameter.grad is None for parameter in agent.teacher.parameters())


@pytest.mark.parametrize("use_norm_plan,use_plan_data", [(False, False), (True, False), (True, True)])
def test_loader_preserves_source_normalization_and_conditions_on_instruction(tmp_path, monkeypatch, use_norm_plan, use_plan_data):
    class Tokenizer:
        def tokenize(self, prompt, state=None):
            # Simulate the extra state tokens in a pi0.5 policy prompt.
            tokens = np.array([ord(prompt), int(state[0]) if state is not None else 0], dtype=np.int32)
            return tokens, np.ones(2, dtype=bool)

    def frame(prompt, state):
        return {
            "image": {"base_0_rgb": np.zeros((2, 2, 3), dtype=np.float32)},
            "image_mask": {"base_0_rgb": np.bool_(True)},
            "state": np.array([state], dtype=np.float32),
            "actions": np.zeros((1, 1), dtype=np.float32),
            "prompt": prompt,
        }

    data = {"task0": [frame("a", 1), frame("a", 2)], "task1": [frame("a", 3), frame("b", 4), frame("b", 5)]}
    episodes = {
        "task0": {0: {"length": 2, "tasks": ["a"]}},
        "task1": {0: {"length": 1, "tasks": ["a"]}, 1: {"length": 2, "tasks": ["b"]}},
    }
    if use_plan_data:
        data["source"] = [frame("a", 1), frame("a", 2), frame("b", 4), frame("b", 5)]
        episodes["source"] = {0: {"length": 2, "tasks": ["a"]}, 1: {"length": 2, "tasks": ["b"]}}
    monkeypatch.setattr(info_vla_data.lerobot_dataset, "LeRobotDatasetMetadata", lambda repo, **kwargs: SimpleNamespace(episodes=episodes[repo]))
    monkeypatch.setattr(info_vla_data.data_loader, "create_torch_dataset", lambda *args, **kwargs: data[args[-1]])
    def quantile_stats(low, high):
        return normalize.NormStats(mean=np.zeros(1), std=np.ones(1), q01=np.array([low]), q99=np.array([high]))

    task_stats = {
        "task0": {"state": quantile_stats(-0.25, 1.75), "actions": quantile_stats(-1.0, 1.0)},
        "task1": {"state": quantile_stats(-0.25, 1.75), "actions": quantile_stats(0.0, 2.0)},
    }

    def create_config(assets_path, _model):
        return DataConfig(
            repo_id="libero/test",
            norm_stats=None if use_norm_plan else task_stats[assets_path.name],
            use_quantile_norm=True,
            model_transforms=transforms.Group(inputs=[transforms.TokenizePrompt(Tokenizer(), discrete_state_input=True)]),
        )

    plan_path = None
    if use_norm_plan:
        tasks = []
        for stage, (task_id, stats) in enumerate(zip([5, 8], task_stats.values(), strict=True)):
            stats_dir = tmp_path / "normalization" / f"task_{task_id:02d}"
            normalize.save(stats_dir, stats)
            digest = hashlib.sha256((stats_dir / "norm_stats.json").read_bytes()).hexdigest()
            indices = tmp_path / f"task_{task_id:02d}.npy"
            np.save(indices, np.arange(2 * stage, 2 * stage + 2))
            tasks.append({"suite_task_id": task_id, "norm_stats_sha256": digest,
                          "indices": indices.name, "indices_sha256": hashlib.sha256(indices.read_bytes()).hexdigest(), "num_frames": 2})
        plan_path = tmp_path / "plan.json"
        plan_path.write_text(json.dumps({"normalization": "per_task_quantile", "tasks": tasks,
                                        "repo_id": "source", "data_root": str(tmp_path)}))

    config = SimpleNamespace(
        data=SimpleNamespace(create=create_config), model=SimpleNamespace(action_horizon=1),
        assets_dirs=tmp_path, seed=42, batch_size=2, num_workers=0, info_vla_replay_fraction=0.5,
        info_vla_norm_plan=plan_path, info_vla_use_plan_data=use_plan_data,
    )
    first = tmp_path / "task0"
    second = tmp_path / "task1"
    first.mkdir()
    second.mkdir()
    base = info_vla_data.create_info_vla_loader(config, "task0", first, [], 0, 1)
    observation, _ = next(iter(base))
    assert not base.batch_metadata["is_replay"].any()
    assert observation.tokenized_prompt[:, 1].unique().numel() == 2
    assert base.batch_metadata["instruction_id"].unique().numel() == 1

    incremental = info_vla_data.create_info_vla_loader(config, "task1", second, [first], 0, 1)
    observation, actions = next(iter(incremental))
    replay_mask = incremental.batch_metadata["is_replay"]
    assert replay_mask.sum() == 1
    assert observation.tokenized_prompt[replay_mask, 0].item() == ord("a")
    assert observation.tokenized_prompt[~replay_mask, 0].item() == ord("b")
    assert observation.tokenized_prompt[replay_mask, 1].item() in (0, 1)
    assert actions[replay_mask].item() == pytest.approx(0.0, abs=1e-6)
    assert actions[~replay_mask].item() == pytest.approx(-1.0)
