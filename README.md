# agent_ai

A compact, from-scratch GPT-style language model training pipeline focused on **code generation across many programming languages** (Python, JavaScript, Go, C, Rust, SQL, ...).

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

## Training run (completed 2026-12-25)

- Tokenizer: byte-level BPE, 1024 vocab (`tokenizer.json`), trained on a 1MB corpus sample
- Corpus: 3MB of `input.txt` -> 1,290,312 tokens (`build_tokens.py`)
- Model: 4 layers / 4 heads / 256 dims = **3,475,712 parameters**
- Training: 2,000 iterations, AdamW + warmup/cosine LR, batch 16 x block 256
- Loss: **6.99 -> 3.60** (see `SAMPLES.md` for generated output)

For a serious model, run the same pipeline on GPU/Colab with a much larger corpus and scaled-up config.

## Honest note

A model "more powerful than" a frontier assistant cannot be produced from this
pipeline alone — that requires industrial-scale compute and data. This repo gives
you a correct, extensible foundation: architecture, tokenizer, data pipeline and
training loop all match the standard GPT recipe used by real code LLMs.

## Documentation

- [`docs/index.html`](docs/index.html) — website: the code model from scratch, training methods, usage, open data and contributions (has a light/dark theme switch)
- [`docs/agent_ai-documentation.md`](docs/agent_ai-documentation.md) — full documentation (Markdown)
- [`docs/agent_ai-documentation.pdf`](docs/agent_ai-documentation.pdf) — same documentation as PDF
- [`docs/agent_ai-documentation.docx`](docs/agent_ai-documentation.docx) — same documentation as Word
