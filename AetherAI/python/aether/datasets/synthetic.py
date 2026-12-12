"""Original synthetic corpus for offline pipeline tests.

The text is generated from templates by this module. It is not natural
language and says nothing about language understanding; it exists so that
tokenizer training, model training and inference can be exercised without
downloading anything.
"""

from __future__ import annotations

import random

SUBJECTS = ["the navigator", "the archivist", "the engineer", "the pilot", "the gardener",
            "the cartographer", "the librarian", "the lighthouse keeper"]
VERBS = ["records", "measures", "repairs", "describes", "charts", "carries", "tests", "labels"]
OBJECTS = ["the quiet signal", "a copper key", "the morning ledger", "a broken antenna",
           "the northern route", "an old map", "the salt wind", "a small battery"]
PLACES = ["at the harbor", "in the observatory", "near the river", "on the upper deck",
          "beside the workshop", "under the glass roof"]
TIMES = ["before sunrise", "after the storm", "at noon", "late in the evening", "every third day"]

FACTS = [
    ("the harbor bell", "rings", "twice"),
    ("the observatory", "opens", "at dawn"),
    ("the river", "freezes", "in winter"),
    ("the antenna", "points", "north"),
    ("the workshop", "closes", "on sunday"),
    ("the lighthouse", "flashes", "every minute"),
]

ADJECTIVES = ["careful", "steady", "curious", "patient", "quiet", "bright"]


def _sentence(rng: random.Random) -> str:
    choice = rng.random()
    if choice < 0.45:
        return (f"{rng.choice(SUBJECTS).capitalize()} {rng.choice(VERBS)} "
                f"{rng.choice(OBJECTS)} {rng.choice(PLACES)} {rng.choice(TIMES)}.")
    if choice < 0.7:
        subject, verb, obj = rng.choice(FACTS)
        return f"Fact: {subject} {verb} {obj}."
    if choice < 0.85:
        a, b = rng.randint(1, 20), rng.randint(1, 20)
        op = rng.choice(["+", "-", "*"])
        result = a + b if op == "+" else a - b if op == "-" else a * b
        return f"Question: what is {a} {op} {b}? Answer: {result}."
    adj = rng.choice(ADJECTIVES)
    return (f"A {adj} {rng.choice(['plan', 'notebook', 'route', 'signal', 'measurement'])} "
            f"was logged {rng.choice(PLACES)} {rng.choice(TIMES)}.")


def generate_sample_corpus(n_docs: int = 400, sentences_per_doc: int = 12,
                           seed: int = 42) -> str:
    rng = random.Random(seed)
    docs = []
    for _ in range(n_docs):
        sentences = [_sentence(rng) for _ in range(sentences_per_doc)]
        docs.append(" ".join(sentences))
    return "\n\n".join(docs) + "\n"


def generate_instruction_records(n: int = 120, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    records = []
    for _ in range(n):
        style = rng.random()
        if style < 0.5:
            a, b = rng.randint(1, 50), rng.randint(1, 50)
            records.append({
                "messages": [
                    {"role": "user", "content": f"What is {a} + {b}?"},
                    {"role": "assistant", "content": f"{a} + {b} = {a + b}."},
                ]
            })
        else:
            subject, verb, obj = rng.choice(FACTS)
            records.append({
                "messages": [
                    {"role": "user", "content": f"What do you know about {subject}?"},
                    {"role": "assistant", "content": f"The {subject.lstrip('the ')} {verb} {obj}."},
                ]
            })
    return records


def write_sample_files(directory: str, n_docs: int = 400, seed: int = 42) -> list[str]:
    from pathlib import Path
    import json

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    corpus = d / "synthetic_corpus.txt"
    corpus.write_text(generate_sample_corpus(n_docs=n_docs, seed=seed), encoding="utf-8")
    sft = d / "synthetic_instructions.jsonl"
    with open(sft, "w", encoding="utf-8") as f:
        for rec in generate_instruction_records(seed=seed):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return [str(corpus), str(sft)]
