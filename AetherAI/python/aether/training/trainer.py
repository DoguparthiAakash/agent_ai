"""Training engine: pretraining, fine-tuning, checkpointing and live metrics."""

from __future__ import annotations

import contextlib
import math
import os
import signal
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..config import ModelConfig
from ..datasets.streaming import PackedTokenDataset
from ..export.safetensors_io import save_model
from ..hardware import resolve_device
from ..utils import CsvWriter, JsonlWriter, get_logger, human_bytes, human_count, human_duration, set_seed, write_json
from .checkpoint import load_checkpoint, save_checkpoint
from .distributed import DistributedContext, all_reduce_scalar, cleanup, is_main_process, setup_distributed, wrap_model
from .optimizer import build_optimizer, clip_gradients
from .scheduler import WarmupCosineScheduler

log = get_logger()

PRECISIONS = ("auto", "fp32", "fp16", "bf16")

METRIC_FIELDS = [
    "step", "epoch", "train_loss", "val_loss", "perplexity", "lr", "grad_norm",
    "tokens_per_sec", "tokens_total", "elapsed_s", "eta_s", "ram_bytes", "vram_bytes",
    "gpu_util", "event",
]


@dataclass
class TrainerConfig:
    max_steps: int = 1000
    num_epochs: float | None = None
    micro_batch_size: int = 8
    grad_accum: int = 1
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 50
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 20
    checkpoint_interval: int = 200
    log_interval: int = 10
    precision: str = "auto"
    device: str = "auto"
    seed: int = 1337
    early_stopping_patience: int = 0
    output_dir: str = "runs"
    models_dir: str = "models"
    run_name: str | None = None
    resume: str | None = None
    save_final_model: bool = True
    time_limit_s: float | None = None
    ddp: bool = False

    def __post_init__(self) -> None:
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if self.micro_batch_size < 1 or self.grad_accum < 1:
            raise ValueError("micro_batch_size and grad_accum must be >= 1")
        if self.lr <= 0:
            raise ValueError("learning rate must be positive")
        if self.max_steps < 1 and not self.num_epochs:
            raise ValueError("set max_steps or num_epochs")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrainerConfig":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum


def _ram_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def _vram_bytes() -> int:
    if torch.cuda.is_available():
        return int(torch.cuda.memory_allocated())
    return 0


def _gpu_util() -> float | None:
    if torch.cuda.is_available() and hasattr(torch.cuda, "utilization"):
        try:
            return float(torch.cuda.utilization())
        except Exception:
            return None
    return None


class Trainer:
    """Next-token training loop with evaluation, early stopping and resume."""

    def __init__(self, model: nn.Module, train_dataset, config: TrainerConfig,
                 val_dataset: PackedTokenDataset | None = None, model_config: ModelConfig | None = None,
                 tokenizer_path: str | Path | None = None,
                 scheduler_total_steps: int | None = None) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config
        self.model_config = model_config or getattr(model, "config", None)
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path else None

        self.device = torch.device(resolve_device(config.device))
        if config.device.lower().startswith("cuda") and not str(self.device).startswith("cuda"):
            log.warning("CUDA was requested but is not available; falling back to CPU")
        self.model.to(self.device)

        self.precision = self._resolve_precision(config.precision)
        self.ctx: DistributedContext = DistributedContext()
        self._stop_requested = False
        self._original_sigint = None

        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.step = 0
        self.tokens_seen = 0
        self.best_val_loss = float("inf")
        self.bad_evals = 0
        self.start_time = 0.0
        self.train_start_time = 0.0
        self.samples_since_log = 0
        self.history: list[dict] = []
        self.paused = False
        self._total_steps = config.max_steps
        self._scheduler_total = scheduler_total_steps

        self.run_dir = Path(config.output_dir) / (config.run_name or time.strftime("run-%Y%m%d-%H%M%S"))
        self.metrics_jsonl: JsonlWriter | None = None
        self.metrics_csv: CsvWriter | None = None

    # ---- setup ----------------------------------------------------------

    @staticmethod
    def _resolve_precision(precision: str) -> str:
        if precision != "auto":
            return precision
        if torch.cuda.is_available():
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        return "fp32"

    def _param_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def setup(self) -> None:
        cfg = self.config
        set_seed(cfg.seed)
        if cfg.ddp:
            self.ctx = setup_distributed()
            self.model = wrap_model(self.model, self.ctx)
        main = is_main_process(self.ctx)
        if main:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.metrics_jsonl = JsonlWriter(self.run_dir / "metrics.jsonl")
            self.metrics_csv = CsvWriter(self.run_dir / "metrics.csv", METRIC_FIELDS)
            write_json(self.run_dir / "run_config.json", {
                "trainer": cfg.to_dict(),
                "model": self.model_config.to_dict() if self.model_config else {},
                "device": str(self.device),
                "precision": self.precision,
                "parameters": self._param_count(),
                "effective_batch_size": cfg.effective_batch_size * self.ctx.world_size,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            if self.tokenizer_path and Path(self.tokenizer_path).exists():
                import shutil

                shutil.copy2(self.tokenizer_path, self.run_dir / "tokenizer.json")

        self.optimizer = build_optimizer(self.model, lr=cfg.lr, weight_decay=cfg.weight_decay,
                                         betas=(cfg.beta1, cfg.beta2), eps=cfg.eps)
        total = self._resolve_total_steps()
        self._total_steps = total
        self.scheduler = WarmupCosineScheduler(self.optimizer, cfg.warmup_steps, total,
                                               min_lr_ratio=cfg.min_lr_ratio)
        total_batches = total * cfg.grad_accum * self.ctx.world_size

        if self.precision == "fp16" and self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda", enabled=True)

        resumed = False
        if cfg.resume:
            from .checkpoint import resolve_resume

            path = resolve_resume(cfg.resume, self.run_dir)
            if path:
                payload = load_checkpoint(path, self.model, self.optimizer, self.scheduler,
                                          map_location="cpu", restore_rng=True)
                self.step = int(payload.get("step", 0))
                self.tokens_seen = int(payload.get("tokens_seen", 0))
                self.best_val_loss = float(payload.get("metrics", {}).get("best_val_loss", float("inf")))
                ds_state = payload.get("dataset_state", {})
                if hasattr(self.train_dataset, "load_state_dict") and ds_state.get("train"):
                    self.train_dataset.load_state_dict(ds_state["train"])
                if self.val_dataset is not None and hasattr(self.val_dataset, "load_state_dict") \
                        and ds_state.get("val"):
                    self.val_dataset.load_state_dict(ds_state["val"])
                resumed = True
                if main:
                    log.info("resumed from %s at step %d", path, self.step)
        if main and main_process_check(self.ctx):
            self._banner(total)

    def _resolve_total_steps(self) -> int:
        cfg = self.config
        if cfg.num_epochs:
            batches_per_epoch = max(1, len(self.train_dataset) // (cfg.effective_batch_size * max(1, self.ctx.world_size)))
            derived = int(cfg.num_epochs * batches_per_epoch)
            return max(1, min(derived, cfg.max_steps) if cfg.max_steps else derived)
        return max(1, cfg.max_steps)

    def _banner(self, total: int) -> None:
        cfg = self.config
        print("=" * 74)
        print(f"Aether training run: {self.run_dir.name}")
        if self.model_config:
            print(f"model      : {self.model_config.summary()}")
        print(f"device     : {self.device}   precision: {self.precision}")
        print(f"batch      : micro={cfg.micro_batch_size} accum={cfg.grad_accum} "
              f"effective={cfg.effective_batch_size * self.ctx.world_size}")
        print(f"steps      : {total}  warmup={cfg.warmup_steps}  lr={cfg.lr:g}")
        print(f"train data : {getattr(self.train_dataset, 'num_tokens', 0):,} tokens")
        print(f"output     : {self.run_dir}")
        print("=" * 74, flush=True)

    # ---- runtime helpers ------------------------------------------------

    @contextlib.contextmanager
    def _autocast(self):
        if self.precision == "bf16":
            device_type = self.device.type
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                yield
        elif self.precision == "fp16" and self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                yield
        else:
            with contextlib.nullcontext():
                yield

    def request_stop(self, *_args) -> None:
        self._stop_requested = True
        print("\nstop requested: saving a resumable checkpoint after this step", flush=True)

    def _install_sigint(self) -> None:
        try:
            self._original_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self.request_stop)
        except (ValueError, OSError):
            self._original_sigint = None

    def _restore_sigint(self) -> None:
        if self._original_sigint is not None:
            try:
                signal.signal(signal.SIGINT, self._original_sigint)
            except (ValueError, OSError):
                pass

    def _is_oom(self, exc: BaseException) -> bool:
        text = str(exc).lower()
        return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in text

    def _backward_micro(self, x: torch.Tensor, y: torch.Tensor, weight: float) -> torch.Tensor:
        """One forward/backward pass. On OOM, retry with half the batch."""
        try:
            with self._autocast():
                out = self.model(input_ids=x, targets=y)
                loss = out.loss
            if loss is None or not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {self.step}: {loss}")
            scaled = loss * weight
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()
            return loss.detach()
        except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
            if not self._is_oom(exc):
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if x.shape[0] <= 1:
                raise RuntimeError(
                    "out of memory even with a single sequence. Lower --seq-len, use a smaller "
                    "model preset, or close other GPU programs."
                ) from exc
            half = x.shape[0] // 2
            self.optimizer.zero_grad(set_to_none=True)
            log.warning("out of memory: retrying with micro-batch %d", x.shape[0] // 2)
            l1 = self._backward_micro(x[:half], y[:half], weight * 0.5)
            l2 = self._backward_micro(x[half:], y[half:], weight * 0.5)
            return (l1 + l2) / 2

    # ---- eval -----------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict:
        if self.val_dataset is None:
            return {}
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        batches = 0
        correct = 0
        tokens = 0
        for x, y in self.val_dataset.sequential_batches(self.config.micro_batch_size * 2, str(self.device)):
            with self._autocast():
                out = self.model(input_ids=x, targets=y)
            if out.loss is None:
                continue
            total_loss += float(out.loss)
            batches += 1
            pred = out.logits.argmax(dim=-1)
            mask = y != -100
            correct += int(((pred == y) & mask).sum())
            tokens += int(mask.sum())
            if self.config.eval_batches and batches >= self.config.eval_batches:
                break
        self.model.train(was_training)
        if batches == 0:
            return {}
        loss = total_loss / batches
        return {
            "val_loss": loss,
            "perplexity": math.exp(min(loss, 50.0)),
            "next_token_accuracy": correct / max(1, tokens),
            "batches": batches,
        }

    # ---- logging --------------------------------------------------------

    def _log(self, event: str = "train", train_loss: float | None = None,
             grad_norm: float | None = None, val: dict | None = None) -> None:
        elapsed = time.perf_counter() - self.start_time
        tps = self.tokens_seen / max(1e-9, elapsed)
        total = self._total_steps
        eta = (elapsed / self.step) * max(0, total - self.step) if self.step else 0.0
        tokens_per_step = self.config.effective_batch_size * self.ctx.world_size * getattr(self.train_dataset, "seq_len", 0)
        epoch = (self.tokens_seen / max(1, getattr(self.train_dataset, "num_tokens", 1)))
        record = {
            "step": self.step,
            "epoch": round(epoch, 4),
            "train_loss": round(train_loss, 5) if train_loss is not None else None,
            "val_loss": round(val["val_loss"], 5) if val else None,
            "perplexity": round(val["perplexity"], 4) if val else None,
            "lr": self.scheduler.last_lr if self.scheduler else self.config.lr,
            "grad_norm": round(grad_norm, 4) if grad_norm is not None else None,
            "tokens_per_sec": round(tps, 1),
            "tokens_total": self.tokens_seen,
            "elapsed_s": round(elapsed, 1),
            "eta_s": round(eta, 1),
            "ram_bytes": _ram_bytes(),
            "vram_bytes": _vram_bytes(),
            "gpu_util": _gpu_util(),
            "event": event,
            "tokens_per_step": tokens_per_step,
        }
        if self.metrics_jsonl:
            self.metrics_jsonl.write(record)
        if self.metrics_csv:
            self.metrics_csv.write({k: record.get(k) for k in METRIC_FIELDS})
        self.history.append(record)
        if is_main_process(self.ctx):
            val_part = ""
            if val:
                val_part = (f" | val {val['val_loss']:.4f} ppl {val['perplexity']:.2f}"
                            f" acc {val['next_token_accuracy']*100:.1f}%")
            loss_part = f"loss {train_loss:.4f}" if train_loss is not None else f"{event}"
            print(
                f"step {self.step:>6}/{total} | {loss_part}{val_part} | "
                f"lr {record['lr']:.2e} | {human_count(tps)} tok/s | "
                f"{human_count(self.tokens_seen)} tok | {human_duration(elapsed)} "
                f"| ETA {human_duration(eta)} | RAM {human_bytes(record['ram_bytes'])}"
                + (f" | VRAM {human_bytes(record['vram_bytes'])}"
                   if record["vram_bytes"] else ""),
                flush=True,
            )

    # ---- main loop ------------------------------------------------------

    def train(self) -> dict:
        self.setup()
        cfg = self.config
        self.start_time = time.perf_counter()
        self.train_start_time = self.start_time
        self._install_sigint()
        self.model.train()
        running_loss = 0.0
        loss_tokens = 0
        micro_in_step = 0
        last_grad_norm = None
        self.optimizer.zero_grad(set_to_none=True)
        interrupted = False
        try:
            while self.step < self._total_steps:
                if self._stop_requested:
                    interrupted = True
                    break
                x, y = self.train_dataset.sample_batch(cfg.micro_batch_size, str(self.device))
                # Loss is averaged over accumulated micro-batches.
                loss = self._backward_micro(x, y, 1.0 / cfg.grad_accum)
                running_loss += float(loss)
                loss_tokens += 1
                micro_in_step += 1

                if micro_in_step == cfg.grad_accum:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                    last_grad_norm = clip_gradients(self.model, cfg.grad_clip)
                    if self.scaler is not None:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.step += 1
                    batch_tokens = cfg.effective_batch_size * self.ctx.world_size * x.shape[1]
                    self.tokens_seen += batch_tokens
                    micro_in_step = 0

                    if self.step % cfg.log_interval == 0 or self.step == self._total_steps:
                        avg_loss = running_loss / max(1, loss_tokens)
                        self._log("train", avg_loss, last_grad_norm)
                        running_loss = 0.0
                        loss_tokens = 0
                    if cfg.eval_interval and self.step % cfg.eval_interval == 0:
                        val = self.evaluate()
                        if val:
                            self._log("eval", None, None, val)
                            if val["val_loss"] < self.best_val_loss - 1e-6:
                                self.best_val_loss = val["val_loss"]
                                self.bad_evals = 0
                                if is_main_process(self.ctx):
                                    self._save("best.pt", {"best_val_loss": self.best_val_loss}, val)
                            else:
                                self.bad_evals += 1
                                if cfg.early_stopping_patience and self.bad_evals >= cfg.early_stopping_patience:
                                    if is_main_process(self.ctx):
                                        log.info("early stopping: validation loss did not improve for %d evaluations",
                                                 self.bad_evals)
                                    break
                    if cfg.checkpoint_interval and self.step % cfg.checkpoint_interval == 0:
                        if is_main_process(self.ctx):
                            self._save(f"step_{self.step:06d}.pt", {}, None)
                    if cfg.time_limit_s and time.perf_counter() - self.start_time > cfg.time_limit_s:
                        interrupted = True
                        break
        finally:
            self._restore_sigint()

        if is_main_process(self.ctx):
            self._save("latest.pt", {}, None)
            if interrupted:
                self.paused = True
                self._save("paused.pt", {"paused": True}, None)
            summary = self._finalize(interrupted)
            return summary
        return {}

    def _save(self, name: str, extra: dict, metrics: dict | None) -> Path:
        flags = {"paused": self.paused, "best_val_loss": self.best_val_loss, **extra}
        ds_state = {
            "train": self.train_dataset.state_dict() if hasattr(self.train_dataset, "state_dict") else {},
            "val": self.val_dataset.state_dict() if self.val_dataset is not None and hasattr(self.val_dataset, "state_dict") else {},
        }
        return save_checkpoint(
            self.run_dir / name, getattr(self.model, "module", self.model), self.step, self.tokens_seen,
            config=self.model_config.to_dict() if self.model_config else {},
            optimizer=self.optimizer, scheduler=self.scheduler, dataset_state=ds_state,
            extra=flags, metrics=metrics or {"best_val_loss": self.best_val_loss},
        )

    def _finalize(self, interrupted: bool) -> dict:
        val = self.evaluate()
        summary = {
            "run_dir": str(self.run_dir),
            "steps": self.step,
            "tokens_seen": self.tokens_seen,
            "elapsed_s": round(time.perf_counter() - self.start_time, 1),
            "best_val_loss": self.best_val_loss if math.isfinite(self.best_val_loss) else None,
            "final_val_loss": val.get("val_loss"),
            "perplexity": val.get("perplexity"),
            "interrupted": interrupted,
            "paused": self.paused,
        }
        if self.metrics_jsonl:
            self.metrics_jsonl.close()
        if self.metrics_csv:
            self.metrics_csv.close()
        write_json(self.run_dir / "metrics_summary.json", summary)
        if not interrupted and self.config.save_final_model and self.model_config is not None:
            name = self.model_config.name or self.model_config.preset
            out = Path(self.config.models_dir) / name
            save_model(getattr(self.model, "module", self.model), self.model_config, out,
                       self.tokenizer_path, extra_manifest={"run_dir": str(self.run_dir), "steps": self.step})
            summary["model_dir"] = str(out)
            log.info("saved trained model -> %s", out)
        print("=" * 74)
        print("training finished" if not interrupted else "training paused")
        print(f"  steps      : {summary['steps']}")
        print(f"  tokens     : {summary['tokens_seen']:,}")
        print(f"  elapsed    : {human_duration(summary['elapsed_s'])}")
        if summary["best_val_loss"] is not None:
            print(f"  best val   : {summary['best_val_loss']:.4f}")
        if summary.get("model_dir"):
            print(f"  model      : {summary['model_dir']}")
        if self.paused:
            print(f"  resume with: aether train --resume {self.run_dir / 'paused.pt'}")
        print("=" * 74, flush=True)
        return summary


def main_process_check(ctx: DistributedContext) -> bool:
    return is_main_process(ctx)


def train_model(model: nn.Module, train_dataset, model_config: ModelConfig,
                trainer_config: TrainerConfig, val_dataset=None,
                tokenizer_path: str | Path | None = None) -> dict:
    trainer = Trainer(model, train_dataset, trainer_config, val_dataset=val_dataset,
                      model_config=model_config, tokenizer_path=tokenizer_path)
    try:
        return trainer.train()
    finally:
        cleanup(trainer.ctx)
