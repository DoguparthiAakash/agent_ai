"""Model evaluation on a held-out split, plus sample generations."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from ..datasets.streaming import PackedTokenDataset
from ..export.safetensors_io import load_model
from ..hardware import resolve_device
from ..inference.engine import Generator
from ..inference.sampling import SamplingParams
from ..utils import write_json
from .metrics import generation_report, perplexity_from_loss


@torch.no_grad()
def evaluate_model_dir(model_dir: str | Path, tokenized_dir: str | Path | None = None,
                       split: str = "val", seq_len: int | None = None, batches: int = 20,
                       batch_size: int = 8, device: str = "auto", prompts: list[str] | None = None,
                       max_new_tokens: int = 48, out_path: str | Path | None = None) -> dict:
    dev = resolve_device(device)
    load_start = time.perf_counter()
    model, config, tokenizer = load_model(model_dir, device=dev)
    load_time = time.perf_counter() - load_start
    if tokenizer is None:
        raise FileNotFoundError(f"tokenizer.json missing in {model_dir}")
    result: dict = {
        "model": str(model_dir),
        "parameters": config.num_parameters(),
        "device": dev,
        "load_time_s": round(load_time, 4),
    }
    seq = seq_len or min(config.max_seq_len, 256)

    if tokenized_dir:
        d = Path(tokenized_dir)
        bin_path = d / f"{split}.bin"
        if not bin_path.exists():
            bin_path = d / "tokens" / f"{split}.bin"
        if bin_path.exists():
            ds = PackedTokenDataset(bin_path, seq, name=split)
            total_loss = 0.0
            correct = 0
            total = 0
            used = 0
            model.eval()
            for x, y in ds.sequential_batches(batch_size, dev):
                out = model(input_ids=x, targets=y)
                if out.loss is None:
                    continue
                total_loss += float(out.loss)
                pred = out.logits.argmax(-1)
                mask = y != -100
                correct += int(((pred == y) & mask).sum())
                total += int(mask.sum())
                used += 1
                if batches and used >= batches:
                    break
            if used:
                loss = total_loss / used
                result.update({
                    "split": split,
                    "seq_len": seq,
                    "batches": used,
                    "loss": loss,
                    "perplexity": perplexity_from_loss(loss),
                    "next_token_accuracy": correct / max(1, total),
                    "tokens_evaluated": total,
                })

    if prompts:
        gen = Generator(model, tokenizer, dev)
        samples = []
        start = time.perf_counter()
        for prompt in prompts:
            r = gen.generate(prompt, SamplingParams(max_new_tokens=max_new_tokens,
                                                    temperature=0.8, top_k=40, top_p=0.9, seed=1234))
            samples.append({"prompt": prompt, "text": r.text,
                            "tokens": r.generated_tokens, "tok_per_s": r.tokens_per_second})
        report = generation_report([s["text"] for s in samples])
        report["seconds"] = round(time.perf_counter() - start, 3)
        result["generation"] = report
        result["samples"] = samples

    if out_path:
        write_json(out_path, result)
    return result


def load_eval_report(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
