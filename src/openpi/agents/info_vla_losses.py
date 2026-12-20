"""Info-VLA representation losses from equations (1), (3), and (4)."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.distributed.nn.functional import all_reduce


def gather_teacher(tensor):
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor.detach()
    parts = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, tensor.detach().contiguous())
    return torch.cat(parts, dim=0)


def replay_anchor_loss(student, teacher, replay_mask, labels, temperature):
    """Replay queries contrast against every teacher example in the mini-batch."""
    if not replay_mask.any():
        return student.sum() * 0.0
    queries = F.normalize(student[replay_mask].float(), dim=-1)
    anchors = F.normalize(teacher.detach().float(), dim=-1)
    logits = queries @ anchors.T / temperature
    return F.cross_entropy(logits, labels[replay_mask])


class CMIHeads(nn.Module):
    def __init__(self, width, hidden_dim=256, marginal_dim=256):
        super().__init__()
        self.width = width
        self.score = nn.Sequential(nn.Linear(3 * width, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.marginal = nn.Linear(width, marginal_dim)

    def conditional_scores(self, student, teacher, language):
        # Evaluate MLP([student_i, teacher_j, language_i]) without materializing
        # the much larger [batch, batch, 3 * width] concatenation.
        first = self.score[0]
        w_student, w_teacher, w_language = first.weight.split(self.width, dim=1)
        query = F.linear(student, w_student, first.bias) + F.linear(language, w_language)
        key = F.linear(teacher, w_teacher)
        hidden = self.score[1](query[:, None, :] + key[None, :, :])
        return self.score[2](hidden).squeeze(-1)

    def forward(self, student, teacher, language, instruction_ids, teacher_ids, labels):
        student = student.float()
        teacher = teacher.detach().float()
        language = language.detach().float()
        scores = self.conditional_scores(student, teacher, language)
        same_instruction = instruction_ids[:, None] == teacher_ids[None, :]
        mi_loss = F.cross_entropy(scores.masked_fill(~same_instruction, -torch.inf), labels)

        student_marginal = self.marginal(student).softmax(dim=-1).mean(dim=0)
        if dist.is_initialized() and dist.get_world_size() > 1:
            student_marginal = all_reduce(student_marginal) / dist.get_world_size()
        with torch.no_grad():
            teacher_marginal = self.marginal(teacher).softmax(dim=-1).mean(dim=0)
        mc_loss = F.kl_div(student_marginal.clamp_min(1e-8).log(), teacher_marginal, reduction="sum")
        return mi_loss, mc_loss


def pool_vision(prefix, camera_masks, language_length):
    """Mean-pool contextual vision tokens, excluding masked/padded camera views."""
    vision = prefix[:, :prefix.shape[1] - language_length].float()
    batch, _, width = vision.shape
    masks = torch.stack(camera_masks, dim=1).bool()
    vision = vision.reshape(batch, masks.shape[1], -1, width)
    per_camera = vision.mean(dim=2)
    return (per_camera * masks[..., None]).sum(dim=1) / masks.sum(dim=1, keepdim=True).clamp_min(1)
