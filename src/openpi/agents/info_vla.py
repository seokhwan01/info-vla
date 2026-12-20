"""Info-VLA continual imitation learning (RAC + conditional MI + marginal KL)."""

import copy
import logging

import safetensors.torch
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from openpi.agents.base import BaseAgent
from openpi.agents.info_vla_data import create_info_vla_loader
from openpi.agents.info_vla_losses import CMIHeads, gather_teacher, pool_vision, replay_anchor_loss
from openpi.models_pytorch.info_vla_lora import enable_lora


class InfoVLAAgent(BaseAgent):
    def __init__(self, config):
        super().__init__(config)
        self.lambda_rac = config.info_vla_lambda_rac
        self.lambda_cmi = config.info_vla_lambda_cmi
        self.temperature = config.info_vla_temperature
        if min(self.lambda_rac, self.lambda_cmi) < 0 or self.temperature <= 0:
            raise ValueError("Info-VLA loss weights must be nonnegative and temperature must be positive")

        use_ddp, _, device, *_ = self.stat
        width = self.unwrap_model().paligemma_with_expert.paligemma.language_model.embed_tokens.weight.shape[1]
        self.heads = CMIHeads(width).to(device)
        if use_ddp:
            self.heads = DistributedDataParallel(self.heads, device_ids=[device.index] if device.type == "cuda" else None)
        self.teacher = None
        self.loader = None
        self.last_losses = {}

    def configure_model(self, model, config):
        enable_lora(model, config.info_vla_lora_rank, legacy_qv=config.info_vla_legacy_qv)

    def trainable_parameters(self):
        return [parameter for parameter in self.model.parameters() if parameter.requires_grad] + list(self.heads.parameters())

    def get_extra_checkpoint_state(self):
        return {"cmi_heads": self.unwrap_model(self.heads).state_dict()}

    def load_extra_checkpoint_state(self, state, device):
        del device
        self.unwrap_model(self.heads).load_state_dict(state["cmi_heads"])

    def max_steps_for_task(self, config, task_idx):
        return config.info_vla_base_steps if task_idx == 0 else config.info_vla_task_steps

    def build_data_loader(self, config, repo_id, shuffle=True, framework="pytorch"):
        del shuffle
        if framework != "pytorch":
            raise ValueError("Info-VLA is implemented for the PyTorch policy")
        self.teacher = None
        use_ddp, *_ = self.stat
        rank = dist.get_rank() if use_ddp else 0
        previous_dirs = [
            self._checkpoint_root(config) / self._replace_task_index(repo_id, index)
            for index in range(self._active_task_index)
        ]
        for directory in previous_dirs:
            if not self._has_checkpoints(directory):
                raise FileNotFoundError(f"Missing previous-task checkpoint: {directory}")
        self.loader = create_info_vla_loader(
            config, repo_id, self.checkpoint_dir, previous_dirs, rank,
            dist.get_world_size() if use_ddp else 1,
        )
        return self.loader

    def on_train_begin(self, config, repo_id, device, loader, local_rank, is_main, continue_same_task, global_step):
        del config, repo_id, loader, local_rank, is_main, continue_same_task, global_step
        self.teacher = None
        self.last_losses = {}
        self.heads.train()
        if self._active_task_index == 0:
            return
        latest_step = self.get_latest_checkpoint_step(self.previous_task_checkpoint_dir)
        teacher_path = self.previous_task_checkpoint_dir / str(latest_step) / "model.safetensors"
        teacher = copy.deepcopy(self.unwrap_model())
        safetensors.torch.load_model(teacher, teacher_path, device="cpu")
        teacher.requires_grad_(False)
        teacher.eval()
        teacher.gradient_checkpointing_disable()
        self.teacher = teacher

    def compute_loss(self, observation, actions, device):
        if self.teacher is None or (self.lambda_rac == 0 and self.lambda_cmi == 0):
            return super().compute_loss(observation, actions, device)

        metadata = {key: value.to(device) for key, value in self.loader.batch_metadata.items()}
        student = self.unwrap_model()
        # Use exactly the same image augmentation, flow noise and flow time for both models.
        preprocessed = student._preprocess_observation(observation, train=True)
        noise = student.sample_noise(actions.shape, device)
        time = student.sample_time(actions.shape[0], device)
        _, behavior_loss, _, student_prefix = self.model(
            observation, actions, noise=noise, time=time, dill=True, preprocessed_observation=preprocessed,
        )
        with torch.no_grad():
            _, _, _, teacher_prefix = self.teacher(
                observation, actions, noise=noise, time=time, dill=True, preprocessed_observation=preprocessed,
            )
            tokens = self.teacher.paligemma_with_expert.embed_language_tokens(metadata["instruction_tokens"])
            token_mask = metadata["instruction_mask"].unsqueeze(-1)
            language = (tokens.float() * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp_min(1)

        language_length = observation.tokenized_prompt.shape[1]
        student_z = pool_vision(student_prefix, preprocessed[1], language_length)
        teacher_z = gather_teacher(pool_vision(teacher_prefix, preprocessed[1], language_length))
        teacher_ids = gather_teacher(metadata["instruction_id"])
        rank = dist.get_rank() if dist.is_initialized() else 0
        labels = torch.arange(actions.shape[0], device=device) + rank * actions.shape[0]

        rac = replay_anchor_loss(student_z, teacher_z, metadata["is_replay"], labels, self.temperature)
        mi, mc = self.heads(student_z, teacher_z, language, metadata["instruction_id"], teacher_ids, labels)
        bc = behavior_loss.mean()
        self.last_losses = {"bc": bc.detach(), "rac": rac.detach(), "mi": mi.detach(), "mc": mc.detach()}
        return bc + self.lambda_rac * rac + self.lambda_cmi * (mi + mc)

    def on_step_end(self, config, repo_id, device, global_step, loss, observation, actions, loader):
        del repo_id, device, loss, observation, actions, loader
        if self.stat[3] and self.last_losses and (global_step == 1 or global_step % config.log_interval == 0):
            logging.info("Info-VLA step %d: %s", global_step, " ".join(
                f"{name}={value.item():.5f}" for name, value in self.last_losses.items()
            ))
