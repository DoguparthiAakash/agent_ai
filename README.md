# agent_ai

A compact, from-scratch GPT-style language model training pipeline focused on **code generation across many programming languages** (Python, JavaScript, Go, C, Rust, SQL, ...).

> This pipeline lives alongside the existing project components (`agent/`, `model/`, `train/`, `app/`, Colab notebook). The files below are self-contained and do not conflict with them.

## What's inside

| File | Purpose |
| --- | --- |
| `config.py` | All hyperparameters (model size, training, data) in one place |
| `tokenizer.py` | Byte-level BPE tokenizer trained on the code corpus |
| `dataset.py` | Streaming dataset: reads source files, packs them into fixed-length token blocks |
| `model.py` | Decoder-only transformer (pre-norm GPT) with causal self-attention |
| `train.py` | Training loop: AdamW, cosine LR schedule, gradient clipping, checkpointing |
| `generate.py` | Interactive code completion from a trained checkpoint |
| `data/` | Put your training corpus here (`.py`, `.js`, `.go`, `.rs`, `.c`, `.sql`, ...) |

## Quick start

```bash
pip install -r requirements.txt

# 1. Put raw source code files into data/
# 2. Train the tokenizer
python tokenizer.py --train

# 3. Train the model
python train.py

# 4. Generate code
python generate.py --prompt "def quicksort(arr):"
```

## Scaling up

The default config is a ~10M-parameter "nano" model that trains on a laptop.
For a serious code model, scale in `config.py`:

- `n_layer`, `n_head`, `n_embd` (e.g. 12/12/768 ≈ 125M params, needs a GPU)
- `max_iters`, `warmup_iters`
- Corpus size: tens of GB of permissively-licensed code (e.g. The Stack subsets)

## Honest note

A model "more powerful than" a frontier assistant cannot be produced from this
pipeline alone — that requires industrial-scale compute and data. This repo gives
you a correct, extensible foundation: architecture, tokenizer, data pipeline and
training loop all match the standard GPT recipe used by real code LLMs.
