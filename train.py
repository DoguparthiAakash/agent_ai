"""Training loop for the agent_ai code model."""

import os

import math

import torch
from tqdm import tqdm

import config
from dataset import Corpus
from model import GPT
from tokenizer import load as load_tokenizer


def estimate_loss(model, corpus):
    model.eval()
    losses = torch.zeros(config.EVAL_ITERS)
    for i in range(config.EVAL_ITERS):
        _, loss = model(*corpus.batch())
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def lr_at(it: int) -> float:
    """Warmup then cosine decay (GPT-style schedule)."""
    if it < config.WARMUP_ITERS:
        return config.LEARNING_RATE * (it + 1) / config.WARMUP_ITERS
    if it > config.LR_DECAY_ITERS:
        return config.MIN_LR
    ratio = (it - config.WARMUP_ITERS) / (config.LR_DECAY_ITERS - config.WARMUP_ITERS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return config.MIN_LR + coeff * (config.LEARNING_RATE - config.MIN_LR)


def main():
    torch.manual_seed(config.SEED)
    device = config.DEVICE
    print(f"Using device: {device}")

    merges, vocab_size = load_tokenizer(config.TOKENIZER_PATH)
    print(f"Vocab size: {vocab_size}")

    corpus = Corpus()
    print(f"Corpus tokens: {len(corpus):,}")
    if len(corpus) < config.BLOCK_SIZE + 1:
        raise SystemExit(
            "Corpus too small. Add more source files to data/ (any of: "
            + ", ".join(config.CODE_EXTENSIONS) + ")"
        )

    model = GPT(vocab_size).to(device)
    print(f"Model parameters: {model.num_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, "model.pt")

    model.train()
    pbar = tqdm(range(config.MAX_ITERS))
    for it in pbar:
        lr = lr_at(it)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        for _ in range(config.GRAD_ACCUM_STEPS):
            x, y = corpus.batch(device)
            _, loss = model(x, y)
            (loss / config.GRAD_ACCUM_STEPS).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()

        if it % config.EVAL_INTERVAL == 0 or it == config.MAX_ITERS - 1:
            val = estimate_loss(model, corpus)
            pbar.write(f"iter {it}: train_loss {loss.item():.4f} | eval_loss {val:.4f} | lr {lr:.2e}")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab_size": vocab_size,
                    "iter": it,
                    "eval_loss": val,
                },
                ckpt_path,
            )

    print(f"Training done. Checkpoint saved to {ckpt_path}")


if __name__ == "__main__":
    main()
