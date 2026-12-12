"""Learning-rate schedules with explicit, checkpointable state."""

from __future__ import annotations

import math
from dataclasses import dataclass

from torch.optim import Optimizer


@dataclass
class ScheduleState:
    step: int = 0


class WarmupCosineScheduler:
    """Linear warmup followed by cosine decay to ``min_lr``."""

    def __init__(self, optimizer: Optimizer, warmup_steps: int, max_steps: int,
                 min_lr_ratio: float = 0.1, base_lr: float | None = None) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.optimizer = optimizer
        self.warmup_steps = max(0, int(warmup_steps))
        self.max_steps = int(max_steps)
        self.base_lr = float(base_lr if base_lr is not None else optimizer.param_groups[0]["lr"])
        self.min_lr = self.base_lr * float(min_lr_ratio)
        self.step_count = 0

    def get_lr(self, step: int | None = None) -> float:
        s = self.step_count if step is None else step
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return self.base_lr * (s + 1) / self.warmup_steps
        progress = (s - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))

    def step(self) -> float:
        lr = self.get_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.step_count += 1
        return lr

    @property
    def last_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> dict:
        return {"step": self.step_count, "warmup_steps": self.warmup_steps,
                "max_steps": self.max_steps, "base_lr": self.base_lr, "min_lr": self.min_lr}

    def load_state_dict(self, state: dict) -> None:
        self.step_count = int(state.get("step", 0))
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.max_steps = int(state.get("max_steps", self.max_steps))
        self.base_lr = float(state.get("base_lr", self.base_lr))
        self.min_lr = float(state.get("min_lr", self.min_lr))


class ConstantScheduler:
    def __init__(self, optimizer: Optimizer, lr: float | None = None) -> None:
        self.optimizer = optimizer
        self.step_count = 0
        if lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = lr

    def step(self) -> float:
        self.step_count += 1
        return self.optimizer.param_groups[0]["lr"]

    @property
    def last_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> dict:
        return {"step": self.step_count}

    def load_state_dict(self, state: dict) -> None:
        self.step_count = int(state.get("step", 0))
