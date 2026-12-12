"""Text generation with KV caching, streaming and chat formatting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import torch

from ..export.safetensors_io import load_model
from ..model.transformer import AetherLM
from ..tokenizer.bpe import BPETokenizer
from ..utils import get_logger
from .sampling import SamplingParams, make_generator, sample_next

log = get_logger()

StreamCallback = Callable[[str], None]


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    finish_reason: str
    elapsed_s: float
    time_to_first_token_s: float | None = None

    @property
    def tokens_per_second(self) -> float:
        decode_time = self.elapsed_s - (self.time_to_first_token_s or 0.0)
        return self.generated_tokens / decode_time if decode_time > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text, "token_ids": self.token_ids,
            "prompt_tokens": self.prompt_tokens, "generated_tokens": self.generated_tokens,
            "finish_reason": self.finish_reason, "elapsed_s": round(self.elapsed_s, 4),
            "time_to_first_token_s": (round(self.time_to_first_token_s, 4)
                                      if self.time_to_first_token_s is not None else None),
            "tokens_per_second": round(self.tokens_per_second, 2),
        }


class Generator:
    """Autoregressive decoder with KV cache and streaming output."""

    def __init__(self, model: AetherLM, tokenizer: BPETokenizer, device: str | torch.device = "cpu") -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.eos_id = tokenizer.token_id("<EOS>")
        self.bos_id = tokenizer.token_id("<BOS>")

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, device: str = "auto",
                        dtype: str | None = None) -> "Generator":
        from ..hardware import resolve_device

        dev = resolve_device(device)
        model, config, tokenizer = load_model(model_dir, device=dev, dtype=dtype)
        if tokenizer is None:
            raise FileNotFoundError(f"tokenizer.json missing in {model_dir}")
        return cls(model, tokenizer, dev)

    # ---- prompt construction -------------------------------------------

    def encode_prompt(self, prompt: str, add_bos: bool = True) -> list[int]:
        ids = self.tokenizer.encode(prompt, add_bos=add_bos, allow_special=True)
        if len(ids) > self.model.config.max_seq_len:
            raise ValueError(
                f"prompt has {len(ids)} tokens, model context is {self.model.config.max_seq_len}"
            )
        return ids

    def chat_ids(self, messages: Sequence[dict]) -> list[int]:
        """Format chat messages with special tokens as direct token ids."""
        ids = [self.bos_id]
        role_ids = {"system": "<SYSTEM>", "user": "<USER>", "assistant": "<ASSISTANT>"}
        for msg in messages:
            role = str(msg.get("role", "user")).lower()
            special = role_ids.get(role)
            if special is None:
                raise ValueError(f"unknown chat role: {role}")
            ids.append(self.tokenizer.token_id(special))
            content = str(msg.get("content", ""))
            ids.extend(self.tokenizer.encode(content, allow_special=False))
            ids.append(self.tokenizer.token_id("<EOS>"))
        ids.append(self.tokenizer.token_id("<ASSISTANT>"))
        max_len = self.model.config.max_seq_len
        if len(ids) > max_len:
            raise ValueError(
                f"chat prompt has {len(ids)} tokens, model context is {max_len}; shorten the history"
            )
        return ids

    # ---- generation -----------------------------------------------------

    @torch.no_grad()
    def generate_ids(self, input_ids: list[int], params: SamplingParams | None = None,
                     stream: StreamCallback | None = None,
                     stop_ids: Iterable[int] = ()) -> GenerationResult:
        params = params or SamplingParams()
        if not input_ids:
            raise ValueError("prompt produced no tokens")
        max_ctx = self.model.config.max_seq_len
        if len(input_ids) > max_ctx:
            raise ValueError(f"prompt has {len(input_ids)} tokens, context is {max_ctx}")
        generator = make_generator(params.seed, self.device)
        stop_set = set(int(i) for i in stop_ids)
        stop_set.add(self.eos_id)
        generated: list[int] = []
        caches = None
        start = time.perf_counter()
        ttft: float | None = None
        emitted = ""
        finish_reason = "length"

        x = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=x, use_cache=True)
        caches = out.kv_caches
        logits = out.logits[:, -1, :]
        prompt_len = len(input_ids)

        for i in range(params.max_new_tokens):
            if prompt_len + len(generated) >= max_ctx:
                finish_reason = "context_limit"
                break
            token = sample_next(logits[0], params, generator, generated)
            if token in stop_set:
                finish_reason = "stop"
                break
            generated.append(token)
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            if params.stop:
                cut = min((text.find(s) for s in params.stop if s and s in text), default=-1)
                if cut >= 0:
                    text = text[:cut]
                    finish_reason = "stop_sequence"
            if stream is not None and text.startswith(emitted) and len(text) > len(emitted):
                chunk = text[len(emitted):]
                stream(chunk)
                emitted = text
            if finish_reason == "stop_sequence":
                break
            if i + 1 >= params.max_new_tokens:
                break
            nxt = torch.tensor([[token]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=nxt, kv_caches=caches, use_cache=True)
            caches = out.kv_caches
            logits = out.logits[:, -1, :]
            if ttft is None:
                ttft = time.perf_counter() - start

        elapsed = time.perf_counter() - start
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if finish_reason == "stop_sequence" and params.stop:
            cut = min((text.find(s) for s in params.stop if s and s in text), default=-1)
            if cut >= 0:
                text = text[:cut]
        return GenerationResult(
            text=text, token_ids=generated, prompt_tokens=prompt_len,
            generated_tokens=len(generated), finish_reason=finish_reason,
            elapsed_s=elapsed, time_to_first_token_s=ttft,
        )

    def generate(self, prompt: str, params: SamplingParams | None = None,
                 stream: StreamCallback | None = None) -> GenerationResult:
        ids = self.encode_prompt(prompt)
        return self.generate_ids(ids, params, stream)

    def chat(self, messages: Sequence[dict], params: SamplingParams | None = None,
             stream: StreamCallback | None = None) -> GenerationResult:
        return self.generate_ids(self.chat_ids(messages), params, stream)

    def logits_for(self, token_ids: Sequence[int]) -> torch.Tensor:
        """Reference logits for parity tests against the Rust runtime."""
        x = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        with torch.no_grad():
            return self.model(input_ids=x).logits[0]
