"""Multi-process training helpers (torch.distributed).

CPU runs use Gloo, NVIDIA runs use NCCL. Single-process execution is the
default and needs no configuration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistributedContext:
    enabled: bool = False
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    backend: str = "gloo"


def setup_distributed(backend: str | None = None) -> DistributedContext:
    """Initialize the process group when launched with torchrun."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return DistributedContext()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return DistributedContext(enabled=True, rank=rank, world_size=world_size,
                              local_rank=local_rank, backend=backend)


def wrap_model(model: torch.nn.Module, ctx: DistributedContext) -> torch.nn.Module:
    if not ctx.enabled:
        return model
    device = torch.device("cuda", ctx.local_rank) if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    if torch.cuda.is_available():
        return torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[ctx.local_rank], output_device=ctx.local_rank,
            find_unused_parameters=False,
        )
    return torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=False)


def is_main_process(ctx: DistributedContext) -> bool:
    return (not ctx.enabled) or ctx.rank == 0


def all_reduce_scalar(value: float, ctx: DistributedContext, device: torch.device | None = None) -> float:
    if not ctx.enabled:
        return float(value)
    t = torch.tensor([float(value)], dtype=torch.float64,
                     device=device or torch.device("cuda", ctx.local_rank) if torch.cuda.is_available() else "cpu")
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item() / ctx.world_size)


def barrier(ctx: DistributedContext) -> None:
    if ctx.enabled:
        dist.barrier()


def cleanup(ctx: DistributedContext) -> None:
    if ctx.enabled and dist.is_initialized():
        dist.destroy_process_group()
