"""Supervised fine-tuning and instruction tuning with loss masking."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

from ..config import ModelConfig
from ..export.safetensors_io import load_model
from ..tokenizer.bpe import BPETokenizer
from ..utils import get_logger, write_json
from .lora import LoRAConfig, apply_lora, lora_summary, mark_only_lora_as_trainable, merge_lora, save_adapter

log = get_logger()

ROLE_TOKEN = {"system": "<SYSTEM>", "user": "<USER>", "assistant": "<ASSISTANT>"}


def messages_from_record(rec: dict) -> list[dict]:
    if isinstance(rec.get("messages"), list):
        out = []
        for m in rec["messages"]:
            if not isinstance(m, dict):
                continue
            out.append({"role": m.get("role", "user"), "content": m.get("content", "")})
        return out
    if "instruction" in rec or "prompt" in rec:
        instruction = rec.get("instruction") or rec.get("prompt") or ""
        extra = rec.get("input") or ""
        answer = rec.get("output") or rec.get("response") or rec.get("answer") or ""
        user = f"{instruction}\n{extra}".strip() if extra else str(instruction)
        return [{"role": "user", "content": user}, {"role": "assistant", "content": str(answer)}]
    if "text" in rec:
        return [{"role": "user", "content": str(rec["text"])}]
    return []


def load_sft_records(paths: Sequence[str | Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        p = Path(path)
        files = [p] if p.is_file() else sorted(p.rglob("*.jsonl"))
        for file in files:
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return records


def encode_example(tokenizer: BPETokenizer, messages: Sequence[dict], max_seq_len: int
                   ) -> tuple[list[int], list[int]]:
    """Token ids plus labels: -100 for prompt tokens, ids for the answer."""
    bos = tokenizer.token_id("<BOS>")
    eos = tokenizer.token_id("<EOS>")
    ids: list[int] = [bos]
    labels: list[int] = [-100]
    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        special = ROLE_TOKEN.get(role)
        if special is None:
            continue
        content = str(msg.get("content", ""))
        prefix_ids = [tokenizer.token_id(special)]
        content_ids = tokenizer.encode(content, allow_special=False)
        suffix = [eos]
        piece = prefix_ids + content_ids + suffix
        if role == "assistant" and content_ids:
            ids.extend(prefix_ids)
            labels.extend([-100] * len(prefix_ids))
            ids.extend(content_ids)
            labels.extend(content_ids)
            ids.extend(suffix)
            labels.extend(suffix)
        else:
            ids.extend(piece)
            labels.extend([-100] * len(piece))
        if len(ids) >= max_seq_len:
            ids = ids[:max_seq_len]
            labels = labels[:max_seq_len]
            break
    return ids, labels


class SFTDataset:
    """Fixed-length padded instruction samples with masked prompt tokens."""

    def __init__(self, tokenizer: BPETokenizer, records: Iterable[dict], max_seq_len: int,
                 seed: int = 1337, pad_id: int | None = None, min_answer_tokens: int = 1) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id if pad_id is not None else tokenizer.token_id("<PAD>")
        self.examples: list[tuple[list[int], list[int]]] = []
        skipped = 0
        for rec in records:
            messages = messages_from_record(rec)
            if not messages:
                skipped += 1
                continue
            ids, labels = encode_example(tokenizer, messages, max_seq_len)
            if sum(1 for x in labels if x >= 0) < min_answer_tokens:
                skipped += 1
                continue
            self.examples.append((ids, labels))
        if not self.examples:
            raise ValueError("no usable instruction examples after filtering")
        self.rng = np.random.default_rng(seed)
        self.samples_consumed = 0
        self.skipped = skipped
        self.num_tokens = sum(len(x) for x, _ in self.examples)
        self.seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.examples)

    def _pad(self, ids: list[int], labels: list[int]) -> tuple[list[int], list[int]]:
        pad = self.max_seq_len - len(ids)
        if pad > 0:
            ids = ids + [self.pad_id] * pad
            labels = labels + [-100] * pad
        return ids, labels

    def _batch(self, idxs) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self._pad(*self.examples[i]) for i in idxs]
        x = torch.tensor([r[0] for r in rows], dtype=torch.long)
        y = torch.tensor([r[1] for r in rows], dtype=torch.long)
        return x, y

    def sample_batch(self, batch_size: int, device: str = "cpu"):
        idxs = self.rng.integers(0, len(self.examples), size=batch_size)
        self.samples_consumed += batch_size
        x, y = self._batch(idxs)
        return x.to(device), y.to(device)

    def sequential_batches(self, batch_size: int = 8, device: str = "cpu"):
        for i in range(0, len(self.examples), batch_size):
            x, y = self._batch(list(range(i, min(i + batch_size, len(self.examples)))))
            yield x.to(device), y.to(device)

    def state_dict(self) -> dict:
        return {"samples_consumed": self.samples_consumed,
                "rng": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict) -> None:
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]
        self.samples_consumed = int(state.get("samples_consumed", 0))


def run_finetune(model_dir: str | Path, data_paths: Sequence[str | Path], output_dir: str | Path,
                 trainer_config=None, lora: LoRAConfig | None = None, qlora: bool = False,
                 val_fraction: float = 0.05, seed: int = 1337, max_seq_len: int | None = None,
                 merge: bool = True) -> dict:
    """Fine-tune an existing Aether model (full precision or LoRA)."""
    from ..training.trainer import Trainer, TrainerConfig

    records = load_sft_records(data_paths)
    if len(records) < 2:
        raise ValueError("need at least two instruction records for fine-tuning")
    random.Random(seed).shuffle(records)
    n_val = max(1, int(len(records) * val_fraction))

    if qlora:
        from .lora import load_qlora_model

        model, config, tokenizer, qinfo = load_qlora_model(model_dir)
        if tokenizer is None:
            raise FileNotFoundError(f"tokenizer.json missing in {model_dir}")
        lora = lora or LoRAConfig()
        apply_lora(model, lora)
        mark_only_lora_as_trainable(model)
    else:
        model, config, tokenizer = load_model(model_dir, device="cpu", dtype="fp32")
        qinfo = {}
        if tokenizer is None:
            raise FileNotFoundError(f"tokenizer.json missing in {model_dir}")
        if lora is not None:
            wrapped = apply_lora(model, lora)
            mark_only_lora_as_trainable(model)
            qinfo["lora_layers"] = wrapped
            log.info("LoRA applied to %d linear layers", wrapped)
    seq = max_seq_len or config.max_seq_len

    train_ds = SFTDataset(tokenizer, records[n_val:], seq, seed=seed)
    val_ds = SFTDataset(tokenizer, records[:n_val], seq, seed=seed + 1)
    cfg = trainer_config or TrainerConfig(max_steps=200, micro_batch_size=2, grad_accum=1,
                                          lr=1e-3 if lora else 2e-5, warmup_steps=10,
                                          eval_interval=50, checkpoint_interval=100,
                                          log_interval=10, run_name="sft")
    cfg.save_final_model = False  # written explicitly below after optional merge
    cfg.models_dir = str(output_dir)

    trainer = Trainer(model, train_ds, cfg, val_dataset=val_ds, model_config=config)
    summary = trainer.train()

    out = Path(output_dir) / config.name
    adapter_info = None
    if lora is not None:
        adapter_info = save_adapter(model, Path(output_dir) / f"{config.name}.lora.pt", lora,
                                    meta={"base_model": str(model_dir), "steps": summary.get("steps")})
    if merge and lora is not None and not qlora:
        merged = merge_lora(model)
        qinfo["merged_layers"] = merged
    if not qlora:
        from ..export.safetensors_io import save_model

        save_model(model, config, out, tokenizer, extra_manifest={"finetune": qinfo})
        summary["model_dir"] = str(out)
    summary["adapter"] = adapter_info
    summary["lora"] = lora_summary(model) if lora is not None else None
    write_json(Path(output_dir) / "finetune_summary.json", summary)
    return summary
