"""Interactive code generation from a trained checkpoint."""

import argparse

import torch

import config
from model import GPT
from tokenizer import load as load_tokenizer, Tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="def quicksort(arr):")
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    args = parser.parse_args()

    ckpt = torch.load(
        f"{config.CHECKPOINT_DIR}/model.pt", map_location=config.DEVICE, weights_only=True
    )
    model = GPT(ckpt["vocab_size"]).to(config.DEVICE)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint (iter {ckpt['iter']}, eval_loss {ckpt['eval_loss']:.4f})")

    merges, _ = load_tokenizer(config.TOKENIZER_PATH)
    tok = Tokenizer(merges)

    ids = tok.encode(args.prompt)
    x = torch.tensor([ids], dtype=torch.long, device=config.DEVICE)
    out = model.generate(x, args.tokens, args.temperature, args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
