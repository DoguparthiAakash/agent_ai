"""Minimal byte-level BPE tokenizer, trained on the code corpus.

Saves merges to tokenizer.json. Decoding always works because every byte is
in the vocabulary (robust for arbitrary programming languages).
"""

import argparse
import json
import os
from collections import Counter

import config


def iter_corpus_text(data_dir: str, extensions):
    """Yield text from all matching files under data_dir."""
    for root, _, files in os.walk(data_dir):
        for name in files:
            if name.lower().endswith(extensions):
                try:
                    with open(os.path.join(root, name), "r", encoding="utf-8", errors="ignore") as f:
                        yield f.read()
                except OSError:
                    continue


def get_stats(tokens):
    counts = Counter()
    for pair in zip(tokens, tokens[1:]):
        counts[pair] += 1
    return counts


def merge(tokens, pair, new_id):
    out = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


def train(corpus_text: str, vocab_size: int):
    tokens = list(corpus_text.encode("utf-8"))
    merges = {}  # (a, b) -> new_id
    next_id = 256
    for i in range(vocab_size - 256):
        stats = get_stats(tokens)
        if not stats:
            break
        (a, b), count = stats.most_common(1)[0]
        if count < 2:
            # stop merging when no pair repeats — prevents pathological
            # chain-merging that would collapse the whole corpus into
            # a handful of tokens on small datasets
            break
        merges[(a, b)] = next_id
        tokens = merge(tokens, (a, b), next_id)
        next_id += 1
    return merges


def save(merges, path):
    data = {
        "version": 1,
        "vocab_size": 256 + len(merges),
        # JSON keys must be strings; store pairs as "a b"
        "merges": {f"{a} {b}": new_id for (a, b), new_id in merges.items()},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    merges = {tuple(map(int, k.split())): v for k, v in data["merges"].items()}
    return merges, data["vocab_size"]


class Tokenizer:
    def __init__(self, merges):
        self.merges = merges
        # encode cache: pair -> new id
        self.merge_table = merges

    def encode(self, text: str):
        tokens = list(text.encode("utf-8"))
        # apply merges in order of learned priority (lower id = earlier)
        while len(tokens) >= 2:
            stats = get_stats(tokens)
            pair = min(stats, key=lambda p: self.merge_table.get(p, float("inf")))
            if pair not in self.merge_table:
                break
            tokens = merge(tokens, pair, self.merge_table[pair])
        return tokens

    def decode(self, tokens):
        def token_to_bytes(t):
            if t < 256:
                return bytes([t])
            for (a, b), idx in self.merge_table.items():
                if idx == t:
                    return token_to_bytes(a) + token_to_bytes(b)
            return b""

        data = b"".join(token_to_bytes(t) for t in tokens)
        return data.decode("utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="train the tokenizer on data/")
    parser.add_argument("--test", type=str, default=None, help="round-trip test a string")
    args = parser.parse_args()

    if args.train:
        text_parts = list(iter_corpus_text(config.DATA_DIR, config.CODE_EXTENSIONS))
        corpus = "\n".join(text_parts)
        if not corpus:
            corpus = (
                "def hello(name):\n    print(f'hello {name}')\n"
                "function add(a, b) { return a + b; }\n"
                "SELECT * FROM users WHERE id = 1;\n"
            )
            print("WARNING: data/ is empty; training tokenizer on a tiny demo corpus.")
        merges = train(corpus, config.VOCAB_SIZE)
        save(merges, config.TOKENIZER_PATH)
        print(f"Trained tokenizer: {256 + len(merges)} merges-based vocab saved to {config.TOKENIZER_PATH}")
        return

    if args.test is not None:
        merges, vocab_size = load(config.TOKENIZER_PATH)
        tok = Tokenizer(merges)
        ids = tok.encode(args.test)
        back = tok.decode(ids)
        print(f"vocab_size={vocab_size}")
        print(f"ids ({len(ids)}): {ids[:64]}")
        print(f"round-trip ok: {back == args.test}")
        return

    print("Nothing to do. Use --train or --test 'some code'.")


if __name__ == "__main__":
    main()
