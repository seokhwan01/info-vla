"""LoRA adapters for the SigLIP and Gemma backbones used by Info-VLA."""

import math

import safetensors
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Low-rank update with alpha equal to rank, giving unit scaling."""

    def __init__(self, linear: nn.Linear, rank: int):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight.requires_grad_(False)
        self.bias = linear.bias
        if self.bias is not None:
            self.bias.requires_grad_(False)
        # Keep the small trainable matrices and their optimizer state in float32.
        self.lora_a = nn.Parameter(torch.empty(rank, self.in_features, device=self.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank, device=self.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        update = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b)
        return base + update.to(base.dtype)


def enable_lora(model, rank: int, *, legacy_qv: bool = False) -> None:
    """Adapt SigLIP and Gemma attention and FFN projections with frozen base weights."""
    if rank <= 0:
        raise ValueError("Info-VLA LoRA rank must be positive")
    vlm = model.paligemma_with_expert.paligemma
    vlm.requires_grad_(False)
    if legacy_qv:
        for layer in vlm.language_model.layers:
            layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, rank)
            layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, rank)
        return

    for layer in vlm.language_model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name), rank))
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, name, LoRALinear(getattr(layer.mlp, name), rank))

    for layer in vlm.vision_tower.vision_model.encoder.layers:
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name), rank))
        for name in ("fc1", "fc2"):
            setattr(layer.mlp, name, LoRALinear(getattr(layer.mlp, name), rank))


def restore_lora_architecture(model, weight_path: str) -> None:
    """Install the saved projections, including earlier Q/V-only checkpoints."""
    prefix = "paligemma_with_expert.paligemma."
    with safetensors.safe_open(weight_path, framework="pt") as checkpoint:
        for key in checkpoint.keys():
            if key.startswith(prefix) and key.endswith(".lora_a"):
                parent_path, _, name = key.removesuffix(".lora_a").rpartition(".")
                parent = model.get_submodule(parent_path)
                rank = checkpoint.get_slice(key).get_shape()[0]
                setattr(parent, name, LoRALinear(getattr(parent, name), rank))
