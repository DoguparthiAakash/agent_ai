"""The ``aether`` command line interface."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

from . import __version__
from .config import PRESETS, ModelConfig, get_preset, preset_table
from .hardware import describe, detect_hardware
from .utils import human_bytes, human_count, set_seed

DEFAULT_DIRS = {
    "raw": "datasets/raw",
    "processed": "datasets/processed",
    "models": "models",
    "runs": "runs",
    "checkpoints": "checkpoints",
    "benchmarks": "benchmarks/results",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _print_hw(hw) -> None:
    print(describe(hw))


def _resolve_model_dir(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.exists():
        return p
    candidate = Path(DEFAULT_DIRS["models"]) / name_or_path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"model '{name_or_path}' not found. Run 'aether model create --preset nano --name {name_or_path}' first."
    )


def _find_tokenizer(model_dir: Path | None, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"tokenizer not found: {p}")
        return p
    if model_dir and (model_dir / "tokenizer.json").exists():
        return model_dir / "tokenizer.json"
    for candidate in (Path(DEFAULT_DIRS["processed"]) / "tokenizer.json",
                      Path("datasets/processed/tokenizer.json")):
        if candidate.exists():
            return candidate
    return None


def _rust_binary(name: str = "aether") -> Path | None:
    env = os.environ.get("AETHER_RS_BIN")
    if env and Path(env).exists():
        return Path(env)
    here = Path(__file__).resolve().parents[2]
    for cand in (
        here / "rust" / "target" / "release" / (name + (".exe" if os.name == "nt" else "")),
        here / "rust" / "target" / "debug" / (name + (".exe" if os.name == "nt" else "")),
        Path("rust") / "target" / "release" / (name + (".exe" if os.name == "nt" else "")),
    ):
        if cand.exists():
            return cand
    found = shutil.which(name)
    return Path(found) if found else None


def _require_rust(name: str = "aether") -> Path:
    exe = _rust_binary(name)
    if exe is None:
        print(
            f"error: the Rust binary '{name}' was not found.\n"
            f"build it with:  cd rust && cargo build --release\n"
            f"or set AETHER_RS_BIN to its path.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return exe


def _print_resources(cfg: ModelConfig, batch: int, seq: int) -> None:
    est = cfg.estimate_resources(batch_size=batch, seq_len=seq)
    print(f"parameters    : {est['parameters']:,} ({est['parameters'] / 1e6:.2f}M)")
    print(f"weights       : {human_bytes(est['weights_bytes'])}")
    print(f"training RAM  : {human_bytes(est['training_ram_bytes'])} (estimate)")
    print(f"training VRAM : {human_bytes(est['training_vram_bytes'])} (estimate)")
    print(f"inference RAM : {human_bytes(est['inference_ram_bytes'])} (estimate)")
    print(f"kv cache      : {human_bytes(est['kv_cache_bytes'])} for batch {batch} x {seq} tokens")


# ---------------------------------------------------------------------------
# doctor / init
# ---------------------------------------------------------------------------

def cmd_doctor(args) -> int:
    hw = detect_hardware()
    _print_hw(hw)
    print("-" * 60)
    checks: list[tuple[str, bool, str]] = []
    try:
        import torch

        checks.append(("torch", True, torch.__version__))
        checks.append(("cuda", torch.cuda.is_available(),
                       torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not available"))
    except Exception as exc:
        checks.append(("torch", False, str(exc)))
    for mod in ("numpy", "safetensors", "pytest"):
        try:
            m = __import__(mod)

            checks.append((mod, True, getattr(m, "__version__", "installed")))
        except Exception:
            checks.append((mod, False, "missing"))
    exe = _rust_binary("aether")
    checks.append(("rust aether", exe is not None, str(exe) if exe else "not built (cd rust && cargo build --release)"))
    server = _rust_binary("aether-server")
    checks.append(("rust server", server is not None, str(server) if server else "not built"))
    for name, ok, detail in checks:
        print(f"[{'ok' if ok else '--'}] {name:<12} {detail}")
    print("-" * 60)
    dirs = [Path("datasets/raw"), Path("datasets/processed"), Path("models"), Path("runs")]
    missing = [d for d in dirs if not d.exists()]
    if missing:
        print("missing directories:", ", ".join(str(d) for d in missing), "(run 'aether init')")
    else:
        print("workspace directories: ok")
    return 0 if all(ok for name, ok, _ in checks if name in ("torch", "numpy", "safetensors")) else 1


def cmd_init(args) -> int:
    from .datasets.synthetic import write_sample_files

    root = Path(args.directory)
    for d in ("datasets/raw", "datasets/processed", "models", "checkpoints", "runs",
              "configs", "benchmarks/results", "examples"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for name in PRESETS:
        p = root / "configs" / f"{name}.json"
        if not p.exists():
            get_preset(name).save(p)
    corpus = root / "datasets" / "raw" / "synthetic_corpus.txt"
    sft = root / "datasets" / "raw" / "synthetic_instructions.jsonl"
    if not corpus.exists() or not sft.exists():
        write_sample_files(str(root / "datasets" / "raw"))
        print("created sample corpus: datasets/raw/synthetic_corpus.txt")
        print("created sample instructions: datasets/raw/synthetic_instructions.jsonl")
    print("\nworkspace ready at", root.resolve())
    print("\nnext:")
    print("  aether dataset prepare --input datasets/raw --output datasets/processed")
    print("  aether tokenizer train --dataset datasets/processed --vocab-size 4096")
    print("  aether model create --preset nano --name my-first-model")
    print("  aether train --model my-first-model --dataset datasets/processed --steps 1000")
    return 0


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------

def cmd_dataset_import(args) -> int:
    raw = Path(args.output or DEFAULT_DIRS["raw"])
    raw.mkdir(parents=True, exist_ok=True)
    imported = []
    record = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "license": args.license, "files": []}
    for item in args.input:
        src = Path(item)
        if not src.exists():
            print(f"error: {src} does not exist", file=sys.stderr)
            return 2
        if src.is_dir():
            dest = raw / src.name
            if dest.exists():
                shutil.rmtree(dest) if args.overwrite else None
                if not args.overwrite and dest.exists():
                    print(f"error: {dest} exists; use --overwrite", file=sys.stderr)
                    return 2
            shutil.copytree(src, dest)
            record["files"].append({"source": str(src.resolve()), "dest": str(dest)})
            imported.append(str(dest))
        else:
            dest = raw / src.name
            if dest.exists() and not args.overwrite:
                print(f"error: {dest} exists; use --overwrite", file=sys.stderr)
                return 2
            shutil.copy2(src, dest)
            record["files"].append({"source": str(src.resolve()), "dest": str(dest)})
            imported.append(str(dest))
    prov = raw / "provenance.json"
    history = []
    if prov.exists():
        try:
            history = json.loads(prov.read_text(encoding="utf-8"))
            if isinstance(history, dict):
                history = [history]
        except Exception:
            history = []
    history.append(record)
    prov.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    for p in imported:
        print("imported", p)
    return 0


def cmd_dataset_download(args) -> int:
    if not args.url.startswith("https://"):
        print("error: only https:// URLs are accepted", file=sys.stderr)
        return 2
    if not args.yes:
        print("refusing to download without --yes (check the dataset license first)")
        print(f"url: {args.url}\nlicense: {args.license}\nexpected output: {args.output}")
        return 2
    out = Path(args.output or DEFAULT_DIRS["raw"])
    out.mkdir(parents=True, exist_ok=True)
    target = out / (args.filename or Path(args.url).name or "download.txt")
    limit = int(args.max_mb) * 1024 * 1024
    print(f"downloading {args.url} -> {target} (limit {args.max_mb} MB)")
    with urllib.request.urlopen(args.url, timeout=60) as resp, open(target, "wb") as f:
        total = 0
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                f.close()
                target.unlink(missing_ok=True)
                print(f"error: download exceeded {args.max_mb} MB; aborted", file=sys.stderr)
                return 2
            f.write(chunk)
    prov = out / "provenance.json"
    rec = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "url": args.url, "license": args.license, "file": target.name, "bytes": target.stat().st_size}
    prov.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print("downloaded", target, human_bytes(target.stat().st_size))
    return 0


def cmd_dataset_prepare(args) -> int:
    from .datasets.pipeline import PrepareConfig, prepare_dataset

    cfg = PrepareConfig(
        license=args.license, min_chars=args.min_chars, dedupe_near=args.near_dedupe,
        allowed_languages=args.language or None, remove_urls=args.remove_urls,
        redact_pii=not args.keep_pii, val_ratio=args.val_ratio, test_ratio=args.test_ratio,
        seed=args.seed, shuffle=not args.no_shuffle, max_documents=args.max_documents,
    )
    report = prepare_dataset(args.input, args.output, cfg)
    print(f"documents : {report['documents']}")
    for split, n in report["counts"].items():
        print(f"{split:<10}: {n}")
    print(f"characters: {report['characters']:,}")
    print(f"languages : {report['languages']}")
    print(f"cleaning  : {report['cleaning']}")
    print(f"output    : {args.output}")
    return 0


def cmd_dataset_tokenize(args) -> int:
    from .datasets.pipeline import tokenize_dataset

    model_dir = Path(args.model) if args.model else None
    if model_dir and not model_dir.exists():
        model_dir = _resolve_model_dir(args.model)
    tok = _find_tokenizer(model_dir, args.tokenizer)
    if tok is None:
        print("error: no tokenizer.json found. Run 'aether tokenizer train' first.", file=sys.stderr)
        return 2
    meta = tokenize_dataset(args.dataset, tok, args.output, args.seq_len)
    for split, info in meta["splits"].items():
        print(f"{split:<6}: {info['tokens']:,} tokens, {info['documents']} docs, {human_bytes(info['bytes'])}")
    return 0


def cmd_dataset_stats(args) -> int:
    from .datasets.pipeline import dataset_statistics, read_processed
    from .datasets.clean import detect_language

    d = Path(args.dataset)
    if (d / "tokens" / "meta.json").exists() or (d / "meta.json").exists():
        try:
            stats = dataset_statistics(d / "tokens" if (d / "tokens" / "meta.json").exists() else d)
            print(json.dumps(stats, indent=2))
            return 0
        except Exception as exc:
            print(f"token statistics unavailable: {exc}")
    docs = list(read_processed(d))
    langs: dict[str, int] = {}
    for doc in docs[:5000]:
        lang = detect_language(doc.text)
        langs[lang] = langs.get(lang, 0) + 1
    print(f"documents: {len(docs)}")
    print(f"characters: {sum(len(x.text) for x in docs):,}")
    print(f"languages: {langs}")
    return 0


def cmd_dataset_mix(args) -> int:
    from .datasets.pipeline import mix_datasets

    if len(args.input) != len(args.weights):
        print("error: give one weight per input", file=sys.stderr)
        return 2
    report = mix_datasets(list(zip(args.input, args.weights)), args.output, seed=args.seed)
    print(json.dumps(report, indent=2))
    return 0


# ---------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------

def cmd_tokenizer_train(args) -> int:
    from .datasets.pipeline import read_processed
    from .tokenizer.trainer import BPETrainer

    dataset = Path(args.dataset)
    out = Path(args.output) if args.output else dataset / "tokenizer.json"
    trainer = BPETrainer(vocab_size=args.vocab_size, min_frequency=args.min_frequency,
                         verbose=not args.quiet)
    if dataset.is_dir() and (dataset / "train.jsonl").exists():
        jsonl = [dataset / "train.jsonl"]
    else:
        jsonl = sorted(dataset.glob("*.jsonl")) if dataset.is_dir() else []
    if jsonl:
        # Tokenizer training uses the train split only (no validation leakage).
        docs = read_processed(dataset)
        start = time.perf_counter()
        tokenizer = trainer.train((d.text for d in docs))
        report = dict(trainer.report)
        report["seconds"] = round(time.perf_counter() - start, 2)
    else:
        tokenizer = trainer.train_from_files([dataset])
        report = dict(trainer.report)
    tokenizer.save(out)
    vocab_export = out.with_name("vocab.json")
    tokenizer.export_vocabulary(vocab_export)
    report["path"] = str(out)
    report["vocab_export"] = str(vocab_export)
    (out.parent / "tokenizer_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"tokenizer : {out}")
    print(f"vocab size: {tokenizer.vocab_size} ({tokenizer.num_merges} merges)")
    print(f"merges    : {report['merges']}   pretokens: {report['unique_pretokens']}")
    print(f"seconds   : {report['seconds']}")
    return 0


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def cmd_model_create(args) -> int:
    from .export.safetensors_io import save_model
    from .model.transformer import create_model
    from .tokenizer.bpe import BPETokenizer

    if args.preset not in PRESETS and args.preset != "custom":
        print(f"error: unknown preset '{args.preset}'. choices: {', '.join(PRESETS)}, custom",
              file=sys.stderr)
        return 2
    overrides = {}
    for flag, key in (("vocab_size", "vocab_size"), ("layers", "num_layers"),
                      ("hidden", "hidden_size"), ("heads", "num_heads"),
                      ("kv_heads", "num_kv_heads"), ("intermediate", "intermediate_size"),
                      ("context", "max_seq_len"), ("dropout", "dropout")):
        val = getattr(args, flag)
        if val is not None:
            overrides[key] = val
    if args.no_tie:
        overrides["tie_word_embeddings"] = False
    overrides["name"] = args.name
    if args.dtype:
        overrides["dtype"] = args.dtype

    out = Path(args.output_dir or DEFAULT_DIRS["models"]) / args.name
    tok_path = _find_tokenizer(None, args.tokenizer)
    tok = BPETokenizer.load(tok_path) if tok_path else None
    if tok is not None and "vocab_size" not in overrides:
        overrides["vocab_size"] = tok.vocab_size
    try:
        cfg = get_preset(args.preset, **overrides)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if tok is not None and tok.vocab_size != cfg.vocab_size:
        print(
            f"error: tokenizer vocab size ({tok.vocab_size}) does not match the model "
            f"({cfg.vocab_size}). Pass --vocab-size {tok.vocab_size} or retrain the tokenizer.",
            file=sys.stderr,
        )
        return 2
    if args.seed is not None:
        set_seed(args.seed)
    print(cfg.summary())
    _print_resources(cfg, args.batch_size, min(args.context or cfg.max_seq_len, cfg.max_seq_len))
    model = create_model(cfg, seed=args.seed)
    actual = model.num_parameters()
    expected = cfg.num_parameters()
    if actual != expected:
        raise RuntimeError(f"parameter count mismatch: model {actual}, config {expected}")
    manifest = save_model(model, cfg, out, tok, extra_manifest={"initialization": "random",
                                                                "seed": args.seed})
    print(f"model saved : {out}")
    print(f"weights     : {human_bytes(manifest['weights_bytes'])} (sha256 {manifest['weights_sha256'][:12]}…)")
    return 0


def cmd_model_inspect(args) -> int:
    from .export.safetensors_io import inspect_model

    d = _resolve_model_dir(args.model)
    info = inspect_model(d)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    cfg = info["config"]
    print(f"model      : {cfg['name']} [{cfg['preset']}]")
    print(f"path       : {d}")
    print(f"parameters : {info['parameters']:,} ({info['parameters'] / 1e6:.2f}M)")
    print(f"architecture: {cfg['num_layers']} layers, hidden {cfg['hidden_size']}, "
          f"{cfg['num_heads']} heads / {cfg['num_kv_heads']} kv, ffn {cfg['intermediate_size']}")
    print(f"context    : {cfg['max_seq_len']}   vocab: {cfg['vocab_size']}   dtype: {cfg['dtype']}")
    if "weights_bytes" in info:
        print(f"weights    : {human_bytes(info['weights_bytes'])}, {info.get('tensors', '?')} tensors")
    if "tokenizer" in info:
        print(f"tokenizer  : vocab {info['tokenizer']['vocab_size']}, {info['tokenizer']['merges']} merges")
    if cfg.get("tie_word_embeddings"):
        print("embeddings : tied")
    return 0


def cmd_presets(args) -> int:
    rows = preset_table()
    print(f"{'preset':<8}{'params':>14}{'hidden':>8}{'layers':>8}{'ctx':>7}{'vocab':>8}")
    for r in rows:
        print(f"{r['preset']:<8}{r['parameters']:>14,}{r['hidden_size']:>8}{r['layers']:>8}"
              f"{r['context']:>7}{r['vocab_size']:>8}")
    return 0


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def cmd_train(args) -> int:
    from .datasets.pipeline import tokenize_dataset
    from .datasets.streaming import PackedTokenDataset
    from .export.safetensors_io import load_model
    from .model.transformer import create_model
    from .training.trainer import Trainer, TrainerConfig

    model_dir = _resolve_model_dir(args.model)
    if args.resume:
        # Resume only needs the config; weights come from the checkpoint.
        config = ModelConfig.load(model_dir / "config.json")
        model = create_model(config, seed=args.seed)
        from .training.checkpoint import resolve_resume

        ckpt = resolve_resume(args.resume, Path(args.run_dir or DEFAULT_DIRS["runs"]))
        if ckpt is None:
            print(f"error: no checkpoint found for '{args.resume}'", file=sys.stderr)
            return 2
        from .training.checkpoint import load_checkpoint

        payload = load_checkpoint(ckpt, model)
        ckpt_cfg = payload.get("config") or {}
        if ckpt_cfg:
            config = ModelConfig.from_dict({**config.to_dict(), **ckpt_cfg})
        print(f"resuming {ckpt} at step {payload.get('step')}")
    else:
        config = ModelConfig.load(model_dir / "config.json")
        from .model.transformer import AetherLM

        model = AetherLM(config)
        from .export.safetensors_io import load_weights, import_state_dict

        import_state_dict(model, load_weights(model_dir / "model.safetensors"))

    tok = _find_tokenizer(model_dir, args.tokenizer)
    if tok is None:
        print("error: no tokenizer.json found; train a tokenizer first", file=sys.stderr)
        return 2
    from .tokenizer.bpe import BPETokenizer

    tokenizer = BPETokenizer.load(tok)
    if tokenizer.vocab_size != config.vocab_size:
        print(f"error: tokenizer vocab {tokenizer.vocab_size} != model vocab {config.vocab_size}",
              file=sys.stderr)
        return 2

    dataset_dir = Path(args.dataset)
    tokens_dir = dataset_dir / "tokens"
    if not (tokens_dir / "train.bin").exists():
        print("tokens missing: tokenizing the dataset first")
        meta = tokenize_dataset(dataset_dir, tok, tokens_dir, args.seq_len)
        print(f"train tokens: {meta['splits']['train']['tokens']:,}")
    meta_path = tokens_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("tokenizer_vocab_size") and meta["tokenizer_vocab_size"] != tokenizer.vocab_size:
        print("error: dataset was tokenized with a different vocabulary; re-tokenize it",
              file=sys.stderr)
        return 2
    seq = args.seq_len or config.max_seq_len
    if seq > config.max_seq_len:
        print(f"error: --seq-len {seq} exceeds the model context {config.max_seq_len}", file=sys.stderr)
        return 2
    train_ds = PackedTokenDataset(tokens_dir / "train.bin", seq, seed=args.seed, name="train")
    val_path = tokens_dir / "val.bin"
    val_ds = PackedTokenDataset(val_path, seq, seed=args.seed + 1, name="val") if val_path.exists() else None

    cfg = TrainerConfig(
        max_steps=args.steps, num_epochs=args.epochs, micro_batch_size=args.batch_size,
        grad_accum=args.grad_accum, lr=args.lr, warmup_steps=args.warmup if args.warmup is not None
        else min(100, max(1, args.steps // 20)), weight_decay=args.weight_decay,
        grad_clip=args.grad_clip, eval_interval=args.eval_interval, checkpoint_interval=args.checkpoint_interval,
        log_interval=args.log_interval, precision=args.precision, device=args.device,
        seed=args.seed, early_stopping_patience=args.early_stopping,
        output_dir=args.run_dir or DEFAULT_DIRS["runs"],
        models_dir=args.models_dir or DEFAULT_DIRS["models"],
        run_name=args.run_name, resume=args.resume, time_limit_s=args.time_limit,
        ddp=args.ddp, save_final_model=not args.no_export,
    )
    if args.dry_run:
        print(config.summary())
        _print_resources(config, args.batch_size * args.grad_accum, seq)
        print(f"train tokens: {train_ds.num_tokens:,}, steps: {args.steps}")
        return 0
    trainer = Trainer(model, train_ds, cfg, val_dataset=val_ds, model_config=config, tokenizer_path=tok)
    summary = trainer.train()
    if summary.get("paused"):
        return 130
    return 0


def cmd_evaluate(args) -> int:
    from .evaluation.evaluate import evaluate_model_dir

    d = _resolve_model_dir(args.model)
    prompts = args.prompts or ["Once upon a time", "Fact: the harbor bell"]
    out = Path(args.output) if args.output else Path("benchmarks/results") / f"eval-{d.name}.json"
    result = evaluate_model_dir(d, args.dataset, split=args.split, seq_len=args.seq_len,
                                batches=args.batches, batch_size=args.batch_size,
                                device=args.device, prompts=prompts,
                                max_new_tokens=args.max_new_tokens, out_path=out)
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    for s in result.get("samples", []):
        print(f"\nprompt: {s['prompt']!r}\nmodel : {s['text']!r}")
    print(f"\nreport: {out}")
    return 0


def cmd_finetune(args) -> int:
    from .finetuning.lora import LoRAConfig
    from .finetuning.sft import run_finetune
    from .training.trainer import TrainerConfig

    d = _resolve_model_dir(args.model)
    cfg = TrainerConfig(max_steps=args.steps, micro_batch_size=args.batch_size,
                        grad_accum=args.grad_accum, lr=args.lr,
                        warmup_steps=min(20, max(1, args.steps // 10)),
                        eval_interval=args.eval_interval, checkpoint_interval=args.checkpoint_interval,
                        log_interval=args.log_interval, precision=args.precision, device=args.device,
                        seed=args.seed, output_dir=args.run_dir or DEFAULT_DIRS["runs"],
                        models_dir=args.output_dir or DEFAULT_DIRS["models"],
                        run_name=args.run_name or "sft", num_epochs=args.epochs)
    lora = None
    if args.lora:
        lora = LoRAConfig(r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout)
    summary = run_finetune(d, args.data, args.output_dir or DEFAULT_DIRS["models"], cfg,
                           lora=lora, qlora=args.qlora, seed=args.seed,
                           max_seq_len=args.seq_len, merge=not args.no_merge)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_generate(args) -> int:
    from .inference.engine import Generator
    from .inference.sampling import SamplingParams

    gen = Generator.from_pretrained(_resolve_model_dir(args.model), device=args.device)
    params = SamplingParams(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                            top_k=args.top_k, top_p=args.top_p,
                            repetition_penalty=args.repetition_penalty,
                            greedy=args.greedy, seed=args.seed, stop=args.stop or [])
    prompt = args.prompt
    if args.system:
        prompt = f"<SYSTEM> {args.system} <USER> {args.prompt}" if args.raw_special else args.prompt
    stream = None
    if not args.no_stream and not args.json:
        def stream(chunk: str) -> None:
            sys.stdout.write(chunk)
            sys.stdout.flush()
        print(prompt, end="" if args.no_newline else "\n")
    result = gen.generate(prompt, params, stream=stream) if not args.system else \
        gen.chat([{"role": "system", "content": args.system}, {"role": "user", "content": args.prompt}],
                 params, stream=stream)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif not args.no_stream:
        print("\n" + "-" * 40)
        print(f"{result.generated_tokens} tokens in {result.elapsed_s:.2f}s "
              f"({result.tokens_per_second:.1f} tok/s, finish={result.finish_reason})")
    else:
        print(result.text)
    return 0


def cmd_chat(args) -> int:
    from .inference.engine import Generator
    from .inference.sampling import SamplingParams

    gen = Generator.from_pretrained(_resolve_model_dir(args.model), device=args.device)
    params = SamplingParams(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                            top_k=args.top_k, top_p=args.top_p,
                            repetition_penalty=args.repetition_penalty, seed=args.seed)
    history: list[dict] = []
    if args.system:
        history.append({"role": "system", "content": args.system})
    print(f"Aether chat ({Path(args.model).name}). /help for commands, /exit to quit.")
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history = [m for m in history if m["role"] == "system"]
            print("history reset")
            continue
        if user == "/help":
            print("/reset  clear history\n/exit   quit\nCtrl+C stop generation")
            continue
        history.append({"role": "user", "content": user})
        print("aether> ", end="", flush=True)
        try:
            result = gen.chat(history, params, stream=lambda c: (sys.stdout.write(c), sys.stdout.flush()))
        except KeyboardInterrupt:
            print("\n[generation stopped]")
            continue
        print(f"\n[{result.generated_tokens} tokens, {result.tokens_per_second:.1f} tok/s]")
        history.append({"role": "assistant", "content": result.text})
        log_dir = Path(args.history_dir or "chat_history")
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / time.strftime("chat-%Y%m%d.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "model": str(args.model), "messages": history}, ensure_ascii=False) + "\n")
    return 0


# ---------------------------------------------------------------------------
# quantize / export / serve / benchmark
# ---------------------------------------------------------------------------

def cmd_quantize(args) -> int:
    d = _resolve_model_dir(args.model)
    exe = _require_rust("aether")
    out = Path(args.output) if args.output else Path(DEFAULT_DIRS["models"]) / f"{d.name}-int{args.bits}"
    cmd = [str(exe), "quantize", "--model", str(d), "--output", str(out),
           "--bits", str(args.bits), "--scheme", args.scheme, "--group-size", str(args.group_size)]
    if args.analyze:
        cmd.append("--analyze")
    print("running:", " ".join(cmd))
    os.execv(str(exe), cmd)  # replace process; exit code and output are the tool's
    return 0


def cmd_export(args) -> int:
    from .export.aether_format import save_aether
    from .export.safetensors_io import convert_dtype, load_model, save_model, export_state_dict

    d = _resolve_model_dir(args.model)
    out = Path(args.output) if args.output else Path(DEFAULT_DIRS["models"]) / f"{d.name}-{args.format}"
    if args.format in ("fp16", "bf16", "fp32"):
        manifest = convert_dtype(d, out, args.format)
        print(f"exported {args.format} weights -> {out}")
        print(json.dumps({k: manifest[k] for k in ("parameters", "weights_bytes", "weights_sha256")}, indent=2))
        return 0
    if args.format == "safetensors":
        model, config, tokenizer = load_model(d)
        manifest = save_model(model, config, out, tokenizer)
        print(f"exported safetensors -> {out}")
        print(json.dumps({k: manifest[k] for k in ("weights_bytes", "weights_sha256")}, indent=2))
        return 0
    if args.format == "aether":
        model, config, tokenizer = load_model(d)
        info = save_aether(out / f"{config.name}.aether", export_state_dict(model), config, tokenizer)
        print(json.dumps(info, indent=2))
        return 0
    print(f"error: unknown format {args.format}", file=sys.stderr)
    return 2


def cmd_serve(args) -> int:
    d = _resolve_model_dir(args.model)
    exe = _require_rust("aether-server")
    cmd = [str(exe), "--model", str(d), "--host", args.host, "--port", str(args.port),
           "--context-limit", str(args.context_limit)]
    if args.api_key:
        cmd.extend(["--api-key", args.api_key])
    print("starting local API server:", " ".join(cmd))
    os.execv(str(exe), cmd)
    return 0


def cmd_benchmark(args) -> int:
    from .evaluation.benchmark import full_benchmark

    d = _resolve_model_dir(args.model)
    out = Path(args.output) if args.output else Path(DEFAULT_DIRS["benchmarks"]) / "benchmark.json"
    report = full_benchmark(d, prompt=args.prompt, max_new_tokens=args.max_new_tokens,
                            device=args.device, out_path=out)
    print(json.dumps(report, indent=2))
    print(f"saved: {out}")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aether",
        description="Aether AI: build, train and run your own language models from scratch.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "workflow:\n"
            "  aether init\n"
            "  aether dataset prepare --input datasets/raw --output datasets/processed\n"
            "  aether tokenizer train --dataset datasets/processed --vocab-size 4096\n"
            "  aether model create --preset nano --name my-first-model\n"
            "  aether train --model my-first-model --device auto --steps 1000\n"
            "  aether evaluate --model my-first-model\n"
            "  aether chat --model my-first-model\n"
        ),
    )
    p.add_argument("--version", action="version", version=f"aether {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("doctor", help="check hardware, dependencies and workspace")
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("init", help="create the workspace and a sample dataset")
    sp.add_argument("--directory", default=".", help="workspace root (default: current directory)")
    sp.set_defaults(func=cmd_init)

    sp = sub.add_parser("presets", help="list model presets and their parameter counts")
    sp.set_defaults(func=cmd_presets)

    # dataset
    ds = sub.add_parser("dataset", help="dataset import, preparation and statistics")
    dsub = ds.add_subparsers(dest="dataset_command", required=True)
    sp = dsub.add_parser("import", help="copy local data into datasets/raw with provenance")
    sp.add_argument("--input", nargs="+", required=True)
    sp.add_argument("--output", default=DEFAULT_DIRS["raw"])
    sp.add_argument("--license", default="unknown")
    sp.add_argument("--overwrite", action="store_true")
    sp.set_defaults(func=cmd_dataset_import)

    sp = dsub.add_parser("download", help="download a licensed dataset (explicit opt-in)")
    sp.add_argument("--url", required=True)
    sp.add_argument("--output", default=DEFAULT_DIRS["raw"])
    sp.add_argument("--filename")
    sp.add_argument("--license", default="unknown")
    sp.add_argument("--max-mb", type=int, default=500)
    sp.add_argument("--yes", action="store_true")
    sp.set_defaults(func=cmd_dataset_download)

    sp = dsub.add_parser("prepare", help="clean, deduplicate and split raw data")
    sp.add_argument("--input", default=DEFAULT_DIRS["raw"])
    sp.add_argument("--output", default=DEFAULT_DIRS["processed"])
    sp.add_argument("--license", default="unknown")
    sp.add_argument("--min-chars", type=int, default=40)
    sp.add_argument("--near-dedupe", action="store_true")
    sp.add_argument("--language", nargs="*")
    sp.add_argument("--remove-urls", action="store_true")
    sp.add_argument("--keep-pii", action="store_true", help="do not redact emails/phones")
    sp.add_argument("--val-ratio", type=float, default=0.1)
    sp.add_argument("--test-ratio", type=float, default=0.05)
    sp.add_argument("--seed", type=int, default=1337)
    sp.add_argument("--no-shuffle", action="store_true")
    sp.add_argument("--max-documents", type=int)
    sp.set_defaults(func=cmd_dataset_prepare)

    sp = dsub.add_parser("tokenize", help="tokenize prepared splits into .bin files")
    sp.add_argument("--dataset", default=DEFAULT_DIRS["processed"])
    sp.add_argument("--tokenizer")
    sp.add_argument("--model")
    sp.add_argument("--output")
    sp.add_argument("--seq-len", type=int)
    sp.set_defaults(func=cmd_dataset_tokenize)

    sp = dsub.add_parser("stats", help="document and token statistics")
    sp.add_argument("--dataset", default=DEFAULT_DIRS["processed"])
    sp.set_defaults(func=cmd_dataset_stats)

    sp = dsub.add_parser("mix", help="mix processed datasets by weight")
    sp.add_argument("--input", nargs="+", required=True)
    sp.add_argument("--weights", nargs="+", type=float, required=True)
    sp.add_argument("--output", default="datasets/mixed")
    sp.add_argument("--seed", type=int, default=1337)
    sp.set_defaults(func=cmd_dataset_mix)

    # tokenizer
    tk = sub.add_parser("tokenizer", help="train and inspect the byte-level BPE tokenizer")
    tsub = tk.add_subparsers(dest="tokenizer_command", required=True)
    sp = tsub.add_parser("train", help="train a tokenizer from a prepared dataset")
    sp.add_argument("--dataset", default=DEFAULT_DIRS["processed"])
    sp.add_argument("--vocab-size", type=int, default=4096)
    sp.add_argument("--min-frequency", type=int, default=2)
    sp.add_argument("--output")
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=cmd_tokenizer_train)

    # model
    md = sub.add_parser("model", help="create and inspect models")
    msub = md.add_subparsers(dest="model_command", required=True)
    sp = msub.add_parser("create", help="create a randomly initialized model")
    sp.add_argument("--preset", default="nano")
    sp.add_argument("--name", default="my-first-model")
    sp.add_argument("--vocab-size", type=int)
    sp.add_argument("--layers", type=int)
    sp.add_argument("--hidden", type=int)
    sp.add_argument("--heads", type=int)
    sp.add_argument("--kv-heads", type=int)
    sp.add_argument("--intermediate", type=int)
    sp.add_argument("--context", type=int)
    sp.add_argument("--dropout", type=float)
    sp.add_argument("--no-tie", action="store_true")
    sp.add_argument("--dtype", choices=["fp32", "fp16", "bf16"])
    sp.add_argument("--seed", type=int, default=1337)
    sp.add_argument("--batch-size", type=int, default=8, help="used for memory estimates")
    sp.add_argument("--tokenizer")
    sp.add_argument("--output-dir", default=DEFAULT_DIRS["models"])
    sp.set_defaults(func=cmd_model_create)

    sp = msub.add_parser("inspect", help="show architecture, parameter count and files")
    sp.add_argument("--model", required=True)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_model_inspect)

    # train
    sp = sub.add_parser("train", help="train a model from (random or loaded) weights")
    sp.add_argument("--model", required=True)
    sp.add_argument("--dataset", default=DEFAULT_DIRS["processed"])
    sp.add_argument("--tokenizer")
    sp.add_argument("--steps", type=int, default=1000)
    sp.add_argument("--epochs", type=float)
    sp.add_argument("--batch-size", type=int, default=8)
    sp.add_argument("--grad-accum", type=int, default=1)
    sp.add_argument("--seq-len", type=int)
    sp.add_argument("--lr", type=float, default=3e-4)
    sp.add_argument("--warmup", type=int)
    sp.add_argument("--weight-decay", type=float, default=0.1)
    sp.add_argument("--grad-clip", type=float, default=1.0)
    sp.add_argument("--device", default="auto")
    sp.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    sp.add_argument("--seed", type=int, default=1337)
    sp.add_argument("--eval-interval", type=int, default=100)
    sp.add_argument("--checkpoint-interval", type=int, default=200)
    sp.add_argument("--log-interval", type=int, default=10)
    sp.add_argument("--early-stopping", type=int, default=0)
    sp.add_argument("--time-limit", type=float)
    sp.add_argument("--resume", nargs="?", const="latest")
    sp.add_argument("--run-name")
    sp.add_argument("--run-dir", default=DEFAULT_DIRS["runs"])
    sp.add_argument("--models-dir", default=DEFAULT_DIRS["models"])
    sp.add_argument("--no-export", action="store_true")
    sp.add_argument("--ddp", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("evaluate", help="validation loss, perplexity and sample generations")
    sp.add_argument("--model", required=True)
    sp.add_argument("--dataset", default=DEFAULT_DIRS["processed"])
    sp.add_argument("--split", default="val")
    sp.add_argument("--seq-len", type=int)
    sp.add_argument("--batches", type=int, default=20)
    sp.add_argument("--batch-size", type=int, default=8)
    sp.add_argument("--device", default="auto")
    sp.add_argument("--prompts", nargs="*")
    sp.add_argument("--max-new-tokens", type=int, default=48)
    sp.add_argument("--output")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("finetune", help="supervised / instruction fine-tuning (LoRA optional)")
    sp.add_argument("--model", required=True)
    sp.add_argument("--data", nargs="+", required=True, help="JSONL instruction files or directories")
    sp.add_argument("--steps", type=int, default=200)
    sp.add_argument("--epochs", type=float)
    sp.add_argument("--batch-size", type=int, default=2)
    sp.add_argument("--grad-accum", type=int, default=1)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--seq-len", type=int)
    sp.add_argument("--lora", action="store_true", default=True)
    sp.add_argument("--no-lora", dest="lora", action="store_false")
    sp.add_argument("--lora-r", type=int, default=8)
    sp.add_argument("--lora-alpha", type=float, default=16.0)
    sp.add_argument("--lora-dropout", type=float, default=0.0)
    sp.add_argument("--qlora", action="store_true")
    sp.add_argument("--no-merge", action="store_true")
    sp.add_argument("--device", default="auto")
    sp.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    sp.add_argument("--seed", type=int, default=1337)
    sp.add_argument("--eval-interval", type=int, default=50)
    sp.add_argument("--checkpoint-interval", type=int, default=100)
    sp.add_argument("--log-interval", type=int, default=10)
    sp.add_argument("--run-name")
    sp.add_argument("--run-dir", default=DEFAULT_DIRS["runs"])
    sp.add_argument("--output-dir", default=DEFAULT_DIRS["models"])
    sp.set_defaults(func=cmd_finetune)

    sp = sub.add_parser("generate", help="generate text from a trained model")
    sp.add_argument("--model", required=True)
    sp.add_argument("--prompt", default="Once upon a time")
    sp.add_argument("--max-new-tokens", type=int, default=64)
    sp.add_argument("--temperature", type=float, default=0.8)
    sp.add_argument("--top-k", type=int, default=40)
    sp.add_argument("--top-p", type=float, default=0.9)
    sp.add_argument("--repetition-penalty", type=float, default=1.0)
    sp.add_argument("--greedy", action="store_true")
    sp.add_argument("--seed", type=int, default=1234)
    sp.add_argument("--stop", nargs="*")
    sp.add_argument("--system")
    sp.add_argument("--device", default="auto")
    sp.add_argument("--no-stream", action="store_true")
    sp.add_argument("--no-newline", action="store_true")
    sp.add_argument("--raw-special", action="store_true", help=argparse.SUPPRESS)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("chat", help="interactive chat in the terminal")
    sp.add_argument("--model", required=True)
    sp.add_argument("--system", default="You are a helpful assistant.")
    sp.add_argument("--max-new-tokens", type=int, default=256)
    sp.add_argument("--temperature", type=float, default=0.8)
    sp.add_argument("--top-k", type=int, default=40)
    sp.add_argument("--top-p", type=float, default=0.9)
    sp.add_argument("--repetition-penalty", type=float, default=1.0)
    sp.add_argument("--seed", type=int)
    sp.add_argument("--device", default="auto")
    sp.add_argument("--history-dir", default="chat_history")
    sp.set_defaults(func=cmd_chat)

    sp = sub.add_parser("quantize", help="quantize weights with the Rust engine")
    sp.add_argument("--model", required=True)
    sp.add_argument("--output")
    sp.add_argument("--bits", type=int, default=8, choices=[4, 8])
    sp.add_argument("--scheme", default="group", choices=["per-tensor", "per-channel", "group"])
    sp.add_argument("--group-size", type=int, default=128)
    sp.add_argument("--analyze", action="store_true")
    sp.set_defaults(func=cmd_quantize)

    sp = sub.add_parser("export", help="export weights (safetensors, aether, fp16/bf16)")
    sp.add_argument("--model", required=True)
    sp.add_argument("--format", default="safetensors",
                    choices=["safetensors", "aether", "fp16", "bf16", "fp32"])
    sp.add_argument("--output")
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("serve", help="start the local Rust API server")
    sp.add_argument("--model", required=True)
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8080)
    sp.add_argument("--context-limit", type=int, default=2048)
    sp.add_argument("--api-key")
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("benchmark", help="measure load time, TTFT and tokens per second")
    sp.add_argument("--model", required=True)
    sp.add_argument("--prompt", default="Once upon a time")
    sp.add_argument("--max-new-tokens", type=int, default=32)
    sp.add_argument("--device", default="auto")
    sp.add_argument("--output")
    sp.set_defaults(func=cmd_benchmark)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
