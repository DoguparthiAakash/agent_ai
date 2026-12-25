# agent_ai — Documentation

*A from-scratch language-model lab: a GPT-style code model, the Sail AI app, and the AetherAI framework*

- Repository: github.com/Nux-Lang/agent_ai (fork of github.com/DoguparthiAakash/agent_ai)
- Document date: 25 December 2026


## 1. Overview


### 1.1 What agent_ai is

agent_ai is a small research-and-learning repository that builds language models from scratch: no pre-trained weights and no cloud APIs. It holds three layers that grew over time. The first is a GPT-style code-LLM pipeline (tokenizer, dataset, transformer, training loop and generator), added on 25 December 2026. The second is Sail AI, a local chat-and-train web application (FastAPI servers and a browser UI) from the original repository. The third is AetherAI, a larger from-scratch framework in Python and Rust covering datasets, a tokenizer, model presets, training, LoRA/SFT fine-tuning, quantisation, export and a local API server.

The repository's description on GitHub is "an ai agent built upon my curiosity". It is a learning project with honest scope: the code model has 3,475,712 parameters and was trained on 1,290,312 tokens. The README states plainly that a model "more powerful than" a frontier assistant cannot come from this pipeline alone.


### 1.2 Repository at a glance

| Attribute | Value |
| --- | --- |
| Full name | Nux-Lang/agent_ai |
| Upstream | DoguparthiAakash/agent_ai (fork) |
| Created (upstream) | 28 December 2025 |
| Last push | 25 December 2026 |
| Languages | Python 364 KB, Rust 217 KB, Jupyter Notebook 24 KB, HTML 22 KB, CSS 4 KB, Batch 1.6 KB, JavaScript 1.2 KB, Shell 0.3 KB |
| Tracked files | 177 |
| Documentation | docs/ — website (index.html) and this document (.md, .pdf, .docx) |
| Repository size | about 375 MB (mostly trained .pt checkpoints) |
| Licence | none at the repository root; the AetherAI sub-project is MIT |
| Stars | 2 on the upstream repository, 0 on the fork |
| Default branch | main |


### 1.3 The three layers

| Layer | Main files | What it does | Added |
| --- | --- | --- | --- |
| Code-LLM pipeline | config.py, tokenizer.py, dataset.py, model.py, train.py, generate.py, build_tokens.py | Trains a small GPT on code text from scratch | 25 Dec 2026 |
| Sail AI app | app/, agent/, model/, train/, run_app.bat, run_app.sh | Local web UI to chat with, and keep training, a model called Sail | 28 Dec 2025 to 12 Dec 2026 |
| AetherAI | AetherAI/python/aether/, AetherAI/rust/ | Framework: presets, dataset pipeline, tokenizer, training, fine-tuning, quantisation, export, server | 12 Dec 2026 |


## 2. From scratch: the GPT-style code model

The newest part of the repository is a complete, readable GPT training recipe in seven files. Each file does one job and they are wired together by a single config module.


### 2.1 The pipeline in one picture

1. Corpus. Source files placed in data/, matched by 18 extensions: .py .js .ts .jsx .tsx .go .rs .c .h .cpp .java .rb .php .sh .sql .swift .kt .cs.
2. Tokenizer (tokenizer.py --train). Byte-level BPE, 1,024-token vocabulary, merges saved to tokenizer.json.
3. Dataset (dataset.py, build_tokens.py). Every file is encoded into one flat token stream and cached as data/tokens.npy.
4. Model (model.py). Decoder-only pre-norm transformer: 4 layers, 4 heads, 256 embedding dimensions.
5. Training (train.py). AdamW with warm-up and cosine decay for 2,000 iterations; writes checkpoints/model.pt.
6. Generation (generate.py). A prompt becomes tokens with temperature 0.8 and top-k 50.


### 2.2 config.py: every knob in one file

| Setting | Value | Meaning |
| --- | --- | --- |
| VOCAB_SIZE | 1024 | BPE vocabulary size |
| BLOCK_SIZE | 256 | context length in tokens |
| N_LAYER | 4 | transformer blocks |
| N_HEAD | 4 | attention heads |
| N_EMBD | 256 | embedding width |
| DROPOUT | 0.1 | dropout probability |
| BIAS | False | no bias terms in linear layers and LayerNorm |
| BATCH_SIZE | 16 | sequences per training step |
| MAX_ITERS | 2000 | training steps |
| EVAL_INTERVAL | 200 | evaluate every 200 steps |
| EVAL_ITERS | 20 | batches per evaluation |
| LEARNING_RATE | 3e-4 | peak learning rate |
| WEIGHT_DECAY | 0.1 | AdamW weight decay |
| GRAD_CLIP | 1.0 | gradient-norm clipping |
| WARMUP_ITERS | 200 | linear warm-up steps |
| MIN_LR | 3e-5 | cosine decay floor |
| SEED | 1337 | random seed |


### 2.3 tokenizer.py: byte-level BPE

- Starts from 256 raw byte tokens, so any UTF-8 text, in any programming language, can be encoded and decoded.
- Learns merges by repeatedly replacing the most frequent adjacent pair. It stops when the best pair appears fewer than 2 times, which prevents over-merging on small corpora.
- Vocabulary = 256 + number of merges, up to VOCAB_SIZE = 1024. Merges are saved as JSON ("a b": new_id) in tokenizer.json; the committed file holds 1,024 vocabulary entries (768 merges).
- encode() applies merges in learned priority order; decode() expands tokens back to bytes and decodes UTF-8 with replacement characters.
- python tokenizer.py --train builds the tokenizer from data/; --test 'text' round-trips a string and reports the token ids.


### 2.4 dataset.py: one long stream of tokens

- Walks data/ recursively, reads every file with a code extension, encodes it, and appends token 10 (newline) between files so the model sees file boundaries.
- The whole corpus becomes a flat array and is cached as data/tokens.npy.
- get_batch() draws random windows of BLOCK_SIZE tokens: x is the window, y is the same window shifted by one token. That is next-token prediction.
- build_tokens.py is the fast path for a single corpus file: it applies each BPE merge once, vectorised in numpy (equivalent to greedy BPE), and caps the text at 3,000,000 characters.


### 2.5 model.py: the transformer

- Decoder-only, pre-norm GPT: token embedding plus learned positional embedding for BLOCK_SIZE positions, N_LAYER blocks, a final LayerNorm, and a language-model head tied to the token embedding.
- Each block: LayerNorm, causal self-attention (QKV projection, scaled dot-product attention through PyTorch's fused scaled_dot_product_attention with is_causal=True, output projection), residual; then LayerNorm, 4x MLP with GELU, residual.
- Initialisation: normal(0, 0.02); residual output projections scaled by 1/sqrt(2*N_LAYER) (the GPT-2 recipe); bias off (config.BIAS = False).
- Loss: cross-entropy on the next token. During generation the forward pass returns only the last position.
- generate(): temperature scaling, top-k filtering (default 50), multinomial sampling, context truncated to BLOCK_SIZE.


### 2.6 train.py: the loop

- AdamW (learning rate 3e-4, weight decay 0.1), gradient clipping at 1.0, one batch per step (GRAD_ACCUM_STEPS = 1).
- Learning rate: linear warm-up for the first 200 steps, then cosine decay to MIN_LR (3e-5) by step 2,000.
- Every 200 steps, and on the last step, it estimates loss on 20 random batches and writes checkpoints/model.pt with model_state, vocab_size, iter and eval_loss.
- Seed 1337; runs on CUDA when torch reports it, otherwise on CPU.


### 2.7 generate.py: sampling

- Reads checkpoints/model.pt, rebuilds GPT with the checkpoint's vocab_size, loads the tokenizer, encodes the prompt and samples.
- Flags: --prompt (default "def quicksort(arr):"), --tokens 200, --temperature 0.8, --top_k 50.


### 2.8 The completed training run

| Item | Result |
| --- | --- |
| Tokenizer | byte-level BPE, 1,024-token vocabulary, trained on a 1 MB corpus sample (README) |
| Tokenizer file | tokenizer.json, 12 KB, 768 merges, committed in c079571 (see section 7: it is not valid JSON) |
| Corpus | 3 MB of input.txt, 1,290,312 tokens after BPE |
| Model | 4 layers, 4 heads, 256 dims = 3,475,712 parameters (README). config.parameter_count() returns 3,475,456 because it omits the final LayerNorm's 256 weights. |
| Training | 2,000 iterations, batch 16 x block 256, AdamW with warm-up and cosine decay |
| Loss | 6.99 at initialisation, 3.60 averaged over the last 50 iterations |
| Checkpoint | model.pt, 4.8 MB, at the repository root |

> **What the samples show.** The three prompts in SAMPLES.md ("def train", "SELECT * FROM", "the attention mechanism") continue with word-shaped text that is not coherent code. That is expected: a 3.5-million-parameter model trained on 1.29 million tokens of academic prose has learned spelling and some phrasing, not programming syntax. The corpus is ICLR 2021 paper text, not source code, and that mismatch is worth fixing before the next run.


## 3. Training methods

The repository contains four ways to train or fine-tune a model. They share the same idea (predict the next token) but differ in scale, data source and control surface.


### 3.1 Pretraining from scratch (the CLI pipeline)

1. pip install -r requirements.txt
2. Put files in data/ (or point build_tokens.py at your own corpus file).
3. python tokenizer.py --train writes tokenizer.json.
4. python build_tokens.py writes data/tokens.npy (optional: dataset.py builds the array on first use).
5. python train.py writes checkpoints/model.pt.
6. python generate.py --prompt "def quicksort(arr):" samples from the checkpoint.


### 3.2 Sail AI in-app training (train/train.py)

The Sail AI web app does more than chat: its training server can keep training the Sail model from the browser.

- Custom training: a folder path or pasted text, an optional noise level from 0.0 to 1.0, and a category tag.
- Continuous learning: if sail.pt exists the old weights are loaded and the old vocabulary is merged with the new text's vocabulary before training.
- Category tracking: model/category_manager.py stores per-category training counts, sessions and vocabulary sizes in category_metadata.json. Predefined categories are text, code, video, image, math, history, science, grammar and custom.
- Instruction tuning: train/instruction_loader.py reads JSON instruction/response pairs and formats them as "[INSTRUCTION] question [RESPONSE] answer <EOS>".
- Grammar training with WordNet: train/wordnet_loader.py downloads the NLTK WordNet corpus and generates definition, reverse-definition, synonym and antonym instruction pairs.
- Auto-train from the internet: agent/data_collector.py fetches a Wikipedia page (wikipediaapi, with an opensearch fallback) or any URL (requests and BeautifulSoup) and trains on that text.
- Grammar checking: agent/grammar_checker.py uses spaCy (en_core_web_sm) for POS tags, dependency parses and named entities.
- Jobs: app/job_manager.py tracks training jobs and their progress for the UI.

The Sail model itself is defined in model/config.py: a word-level tokenizer (AdvancedTokenizer, 5,000 words plus specials), 12 layers, 12 heads, 384 embedding dimensions, block size 256, dropout 0.1 and learning rate 3e-4. model/transformer.py adds RMSNorm and rotary position embeddings (RoPE). Four checkpoints are committed: sail.pt (88 MB), sail_1920e819.pt, sail_39a1a781.pt and sail_fb9bf60f.pt.


### 3.3 AetherAI: the framework

AetherAI is the package aether-ai 0.1.0 (MIT licence, Python 3.11 or newer). Its dependencies are torch, numpy and safetensors; optional extras add pyarrow and pypdf for data, fastapi and uvicorn for the API, and pytest and psutil for development. It has no dependency on pre-trained weights or cloud services: every model starts from random initialisation.

| Preset | Layers | Width | Heads / KV heads | MLP width | Context | Vocab |
| --- | --- | --- | --- | --- | --- | --- |
| nano | 4 | 128 | 4 / 2 | 512 | 256 | 4096 |
| micro | 8 | 256 | 8 / 4 | 1024 | 512 | 8192 |
| mini | 12 | 512 | 8 / 4 | 2048 | 1024 | 8192 |
| small | 16 | 768 | 12 / 4 | 3072 | 2048 | 32768 |
| base | 24 | 1536 | 16 / 4 | 6144 | 2048 | 32768 |
| large | 32 | 2560 | 20 / 4 | 10240 | 4096 | 32768 |

The architecture is a decoder-only transformer with RMSNorm, a SwiGLU feed-forward block, grouped-query attention (num_kv_heads) and RoPE. Parameter counts are computed from the architecture, never hard-coded.

| Command group | What it does |
| --- | --- |
| aether doctor / init / presets | Check hardware, dependencies and workspace; create the workspace and a sample dataset; list presets with parameter counts |
| aether dataset import / download / prepare / tokenize / stats / mix | Copy local data with provenance; download a licensed dataset (https only, --yes required, provenance.json written); clean, deduplicate and split; tokenize to .bin; document statistics; mix datasets by weight |
| aether tokenizer train | Train and inspect the byte-level BPE tokenizer |
| aether model create / inspect | Create a randomly initialised model from a preset; show architecture, parameter count and files |
| aether train / evaluate / finetune | Pretraining; validation loss, perplexity and sample generations; supervised or instruction fine-tuning with optional LoRA |
| aether generate / chat | Generate text; interactive chat in the terminal |
| aether quantize / export | Quantise weights with the Rust engine; export safetensors or aether format in fp16/bf16 |
| aether serve / benchmark | Start the local Rust API server; measure load time, time-to-first-token and tokens per second |

The Rust workspace has eleven crates: aether-tensor (N-dimensional f32 tensors with SIMD), aether-autograd (ops and optimisers), aether-nn, aether-tokenizer, aether-transformer (grouped-query attention and KV cache), aether-training, aether-inference (sampling), aether-quantization, aether-bindings (Python), aether-cli and server. The server exposes a local HTTP API with partial OpenAI compatibility: /health, /v1/models, /v1/completions, /v1/chat/completions, /v1/tokenize, /v1/detokenize and /v1/system, with SSE streaming. Its own documentation lists the limits: no tool calls, no logprobs, no multi-model routing, no batching across requests, and n must be 1. Hardware detection reports a backend only when it is actually detected at runtime.


### 3.4 The Colab notebook

- agent_ai_colab.ipynb (16 cells) is a self-contained "Agent AI - From Scratch" notebook: it installs torch, numpy, tqdm and requests, writes model/config.py, model/tokenizer.py, model/transformer.py, train/dataset.py, train/train.py, agent/inference.py and agent/runner.py into the Colab filesystem, then trains and runs.
- export_to_colab.py regenerates the notebook from Python source strings.


## 4. Usage


### 4.1 Code model quick start

`shell`

```bash
pip install -r requirements.txt
# 1. put source files in data/
python tokenizer.py --train
python train.py
python generate.py --prompt "def quicksort(arr):" --tokens 200 --temperature 0.8 --top_k 50
```


### 4.2 Sail AI web app

`shell (Windows: run_app.bat)`

```bash
python -m uvicorn app.api:app --port 8000
python -m uvicorn app.train_server:app --port 8001
```

- Chat server on port 8000 serves the UI and /api/chat and /api/grammar/*.
- Training server on port 8001 has no UI. It handles /api/train, /api/train/auto, /api/train/wordnet, /api/train/instruction, /api/jobs, /api/status and /api/reset.
- Open http://localhost:8000. The UI has modes for TXT Agent, Code Gen, Video Creator, Image Editor and Train Model.
- Note: a comment in app/train_server.py says port 8002, while the start scripts and SERVER_ARCHITECTURE.md use 8001.


### 4.3 AetherAI CLI

`shell`

```bash
cd AetherAI/python && pip install -e .
aether doctor
aether init
aether dataset import ./my_data --license CC-BY-4.0
aether dataset prepare && aether dataset tokenize
aether tokenizer train
aether model create --preset nano --name my-model
aether train --model my-model
aether evaluate --model my-model
aether generate --model my-model --prompt "Once upon a time"
aether serve --model my-model
```


### 4.4 Interactive chat and verification scripts

- python -m agent.runner opens a terminal chat with sail.pt (type quit to exit).
- test_servers.py, verify_gen.py, verify_split.py, verify_train.py and verify_three_servers.py are small verification scripts.


## 5. Open data used


### 5.1 In the repository

- input.txt (6,378,190 bytes, 137,113 lines): text of ICLR 2021 conference papers. It contains 18 occurrences of the ICLR 2021 header; the first paper is GraphCodeBERT: Pre-training Code Representations with Data Flow (Guo et al., ICLR 2021). build_tokens.py uses the first 3,000,000 characters, which become 1,290,312 tokens.
- data/demo_corpus.py: hand-written demo snippets (quicksort, fibonacci, a stack and binary search in Python, plus a JavaScript quicksort).
- tokenizer.pkl, vocab.json and category_metadata.json: tokenizer and category metadata produced by the Sail AI training runs.


### 5.2 External open data the code can use

| Source | Where in the code | Licence | How it is used |
| --- | --- | --- | --- |
| ICLR 2021 papers (input.txt) | build_tokens.py, dataset.py | Paper text: copyright belongs to the authors and ICLR; check before redistribution | Pretraining corpus for the code model |
| WordNet 3.0 (NLTK) | train/wordnet_loader.py | WordNet licence (permissive, attribution) | Generates definition, synonym and antonym instruction pairs |
| Wikipedia | agent/data_collector.py | CC BY-SA 4.0 | Auto-train topic text; attribution and share-alike apply to derived text |
| TinyShakespeare (Karpathy char-rnn) | train/train.py fallback | Public domain | Fallback corpus when input.txt is missing |
| The Stack (BigCode) | suggested in README | Per-file; permissive subset available | Recommended corpus for scaling; not included |
| User-supplied datasets | AetherAI dataset import and download | Whatever the user declares | --license is recorded in provenance.json |


### 5.3 Provenance and responsible use

- AetherAI records a provenance.json entry for every download: URL, declared licence, file name, byte size and UTC timestamp. Downloads require https and an explicit --yes after the licence is checked; a size limit aborts oversized downloads.
- The repository root has no LICENSE file; AetherAI carries MIT. Add a licence before distributing the repository or the checkpoints.
- ICLR papers are not source code and are not licensed for bulk training by default. For a code model, replace input.txt with permissively licensed code (for example The Stack subsets) and record the licence.
- Wikipedia text is CC BY-SA: share-alike obligations apply to text produced from it.


## 6. Contributions


### 6.1 Timeline

| Date | Author | Commit | What it added |
| --- | --- | --- | --- |
| 28 Dec 2025 | Doguparthi Aakash | initial commits, "feat: Implement basic web UI with API..." | Sail AI: model, tokenizer, training, web UI |
| 8 Feb 2026 | Doguparthi Aakash | "updates" | fixes to the app |
| 12 Dec 2026 | Nux-Lang | "Main developments and some changes in the project" | AetherAI (Python and Rust) |
| 25 Dec 2026 | Nux-Lang | "Add GPT-style code-LLM training pipeline..." | config, tokenizer, dataset, model, train, generate, README |
| 25 Dec 2026 | Nux-Lang | "Add trained-model artifacts..." | SAMPLES.md, build_tokens.py, trained model.pt, README results |
| 25 Dec 2026 | Nux-Lang | "Add trained BPE tokenizer (1024 vocab...)" | tokenizer.json (1,024 vocabulary entries, 768 merges) |


### 6.2 Contribution map

| Area | Files | Contribution |
| --- | --- | --- |
| Tokenizer | tokenizer.py, model/tokenizer.py, AetherAI/.../tokenizer/ | Byte-level BPE from scratch (code model); word-level tokenizer (Sail); full BPE package with trainer and vocabulary (AetherAI) |
| Model | model.py, model/transformer.py, AetherAI/.../model/ | Pre-norm GPT with tied embeddings; GPT with RMSNorm and RoPE (Sail); modular transformer with grouped-query attention and SwiGLU (AetherAI) |
| Data | dataset.py, build_tokens.py, train/data_loader.py, AetherAI/.../datasets/ | Token packing; loaders for text, CSV, PDF and JSON; cleaning, deduplication, streaming and mixing |
| Training | train.py, train/train.py, AetherAI/.../training/ | From-scratch loop; continuous, category, instruction and WordNet training; full trainer with checkpoints, distributed support, scheduler and metrics |
| Inference | generate.py, agent/inference.py, AetherAI/.../inference/ | Sampling; chat engine for Sail checkpoints; generation engine with KV cache |
| Apps | app/, AetherAI/rust/server/ | FastAPI chat and training servers with a browser UI; OpenAI-style local HTTP server |
| Tooling | export_to_colab.py, verify_*.py, test_servers.py | Colab export and verification scripts |
| Docs | README.md, SAMPLES.md, SERVER_ARCHITECTURE.md | Usage, samples and server architecture |


### 6.3 How to contribute

- Fork Nux-Lang/agent_ai (or the upstream repository), create a branch and open a pull request. The repository has issues enabled and no open issues at the time of writing.
- Highest-value first contributions: a real code corpus, a larger config, a fix for the tokenizer.json brace, a top-level LICENSE, and tests for the training loop.


## 7. Limits, honest notes and roadmap

- Scale: 3.48 million parameters and 1.29 million tokens is a teaching-scale run. The loss fell from 6.99 to 3.60, but the samples are not usable code. Scaling in config.py (for example 12 layers, 12 heads and 768 dims, about 125 million parameters) needs a GPU and a much larger, licensed code corpus.
- Data mismatch: input.txt is ICLR paper prose, not code. The pipeline's code extensions are ready; the corpus is not.
- Artifacts: tokenizer.json is now committed (12 KB, 768 merges) but it is not valid JSON: it ends with one extra closing brace, so tokenizer.load() raises JSONDecodeError. build_tokens.py also reads data/input.txt while the corpus file sits at the repository root.
- Ports: the comment in app/train_server.py says 8002; the documentation and start scripts use 8001.
- Repository hygiene: __pycache__ files and several large .pt checkpoints are committed; the repository is about 375 MB.
- Licence: there is no root LICENSE.
- AetherAI: the Rust server documents its own limits (no tool calls, no logprobs, no multi-model routing, no batching across requests).

Suggested roadmap: replace the corpus with licensed code, fix the tokenizer.json brace, scale on GPU or Colab, add evaluation (perplexity, pass@k), connect AetherAI's quantise, export and serve steps to the Sail app, and add tests for the training loop.


## 8. Glossary

| Term | Meaning |
| --- | --- |
| BPE | Byte Pair Encoding: a tokenizer that starts from bytes and learns frequent byte pairs to merge into tokens. |
| Token | The unit a model reads and predicts; here one of 1,024 BPE tokens or one of 5,000 words in the Sail tokenizer. |
| Context window / block size | How many tokens the model sees at once (256 here). |
| Parameter | A learned number in the model; the code model has 3,475,712. |
| Loss | Cross-entropy on the next token; lower is better. 6.99 at start, 3.60 at the end. |
| Perplexity | exp(loss), an interpretable version of the loss. |
| AdamW | The optimiser used for training. |
| Warm-up / cosine decay | The learning-rate schedule: rise for 200 steps, then smoothly fall to 3e-5. |
| Gradient clipping | Caps the gradient norm at 1.0 to keep steps stable. |
| Checkpoint | A saved copy of the weights (model.pt, sail.pt). |
| RoPE | Rotary position embedding, used by the Sail and AetherAI models. |
| RMSNorm | Root-mean-square LayerNorm, used by the Sail and AetherAI models. |
| GQA | Grouped-query attention: fewer key/value heads than query heads. |
| SwiGLU | The gated feed-forward block used by AetherAI. |
| LoRA | Low-rank adaptation: fine-tune a small set of added weights. |
| SFT | Supervised fine-tuning on instruction and response pairs. |
| Quantisation | Storing weights in fewer bits (int8, int4) to save memory. |
| KV cache | Saved attention keys and values so generation does not recompute them. |
| Temperature / top-k | Sampling controls: temperature 0.8 and top-k 50 by default. |


## 9. References

- Repository: https://github.com/Nux-Lang/agent_ai (fork of https://github.com/DoguparthiAakash/agent_ai)
- Guo et al., GraphCodeBERT: Pre-training Code Representations with Data Flow, ICLR 2021 (paper text in input.txt).
- Karpathy, char-rnn and tiny Shakespeare: https://github.com/karpathy/char-rnn
- BigCode, The Stack: https://www.bigcode-project.org
- Princeton WordNet: https://wordnet.princeton.edu
- NLTK, spaCy and the Wikipedia API (wikipediaapi).
