"""AdamW optimizer with weight-decay groups and gradient clipping."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.optim import Optimizer


def decay_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """2-D weights decay; norms, biases and embeddings do not."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2 and "embed_tokens" not in name and "lm_head" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    groups.append({"params": no_decay, "weight_decay": 0.0})
    return [g for g in groups if g["params"]]


def build_optimizer(model: nn.Module, lr: float = 3e-4, weight_decay: float = 0.1,
                    betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8,
                    fused: bool | None = None) -> torch.optim.AdamW:
    groups = decay_groups(model, weight_decay)
    kwargs = {}
    if fused is None:
        fused = torch.cuda.is_available()
    if fused:
        try:
            kwargs["fused"] = True
        except Exception:
            kwargs = {}
    try:
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, **kwargs)
    except (RuntimeError, TypeError, AssertionError):
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)


def clip_gradients(model: nn.Module, max_norm: float) -> float:
    if max_norm <= 0:
        return 0.0
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return float(total)


class SGD(Optimizer):
    """Plain SGD with optional momentum, implemented explicitly."""

    def __init__(self, params, lr: float = 0.1, momentum: float = 0.0,
                 weight_decay: float = 0.0) -> None:
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if wd:
                    grad = grad.add(p, alpha=wd)
                if momentum:
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.clone(grad).detach()
                        state["momentum_buffer"] = buf
                    else:
                        buf.mul_(momentum).add_(grad)
                    grad = buf
                p.add_(grad, alpha=-lr)
        return loss


def optimizer_state_size(optimizer: Optimizer) -> int:
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
    return total


def cosine_with_warmup(step: int, warmup: int, total: int, base_lr: float,
                       min_lr: float = 0.0) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    if total <= warmup:
        return base_lr
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
