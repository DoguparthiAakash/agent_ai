//! `aether` - native inference, quantization and small-model training.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use aether_inference::{Generator, SamplingParams};
use aether_quantization::{dequantize_model_dir, quantize_model_dir, Scheme};
use aether_tokenizer::BPETokenizer;
use aether_transformer::Model;
use clap::{Parser, Subcommand};
use serde_json::json;

#[derive(Parser)]
#[command(
    name = "aether",
    version,
    about = "Aether native runtime: inference, quantization and small-model training",
    long_about = "Runs models trained by the Python engine without Python installed.\n\
                  Model directories contain config.json, model.safetensors and tokenizer.json."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show CPU, SIMD backend and runtime information
    Info {
        #[arg(long)]
        json: bool,
    },
    /// Inspect a model directory
    Inspect {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Encode text to token ids
    Tokenize {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, conflicts_with = "file")]
        text: Option<String>,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Decode token ids to text
    Detokenize {
        #[arg(long)]
        model: PathBuf,
        /// Comma-separated token ids
        #[arg(long)]
        ids: String,
    },
    /// Generate text from a prompt
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "Once upon a time")]
        prompt: String,
        #[arg(long, default_value_t = 64)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long, default_value_t = 1.0)]
        repetition_penalty: f32,
        #[arg(long)]
        greedy: bool,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        stop: Vec<String>,
        #[arg(long)]
        system: Option<String>,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        no_stream: bool,
    },
    /// Interactive chat in the terminal
    Chat {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "You are a helpful assistant.")]
        system: String,
        #[arg(long, default_value_t = 256)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Measure load time, time to first token and decode speed
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "Once upon a time")]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_new_tokens: usize,
        #[arg(long)]
        json: bool,
    },
    /// Print raw logits for a token sequence (used for parity tests)
    Logits {
        #[arg(long)]
        model: PathBuf,
        /// Comma-separated token ids
        #[arg(long)]
        tokens: String,
        #[arg(long)]
        json: bool,
    },
    /// Quantize model weights to INT8 or INT4
    Quantize {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 8)]
        bits: u8,
        #[arg(long, default_value = "group")]
        scheme: String,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        #[arg(long)]
        analyze: bool,
        #[arg(long)]
        json: bool,
    },
    /// Rebuild a runnable fp32 model from a quantized directory
    Dequantize {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Train a small model with the native autograd engine
    TrainTiny {
        #[arg(long, default_value = "xor")]
        task: String,
        #[arg(long, default_value_t = 500)]
        steps: usize,
        #[arg(long, default_value_t = 16)]
        context: usize,
        #[arg(long, default_value_t = 32)]
        dim: usize,
        #[arg(long, default_value_t = 64)]
        hidden: usize,
        #[arg(long)]
        json: bool,
    },
}

fn main() {
    let cli = Cli::parse();
    let code = match run(cli.command) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    };
    std::process::exit(code);
}

fn run(command: Command) -> Result<(), String> {
    match command {
        Command::Info { json } => info(json),
        Command::Inspect { model, json } => inspect(&model, json),
        Command::Tokenize { model, text, file, json } => {
            let tok = load_tokenizer(&model)?;
            let input = match (text, file) {
                (Some(t), _) => t,
                (None, Some(path)) => std::fs::read_to_string(&path)
                    .map_err(|e| format!("cannot read {}: {e}", path.display()))?,
                (None, None) => return Err("give --text or --file".into()),
            };
            let ids = tok.encode(&input);
            if json {
                println!("{}", json!({"tokens": ids, "count": ids.len()}));
            } else {
                println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
            }
            Ok(())
        }
        Command::Detokenize { model, ids } => {
            let tok = load_tokenizer(&model)?;
            let parsed = parse_ids(&ids)?;
            println!("{}", tok.decode_skip_special(&parsed).map_err(|e| e.to_string())?);
            Ok(())
        }
        Command::Generate {
            model, prompt, max_new_tokens, temperature, top_k, top_p,
            repetition_penalty, greedy, seed, stop, system, json, no_stream,
        } => {
            let gen = Generator::from_model_dir(&model).map_err(|e| e.to_string())?;
            let params = SamplingParams {
                max_new_tokens, temperature, top_k, top_p, repetition_penalty,
                greedy, seed, stop,
            };
            let result = if let Some(system) = system {
                let messages = vec![
                    ("system".to_string(), system),
                    ("user".to_string(), prompt.clone()),
                ];
                gen.chat(&messages, &params).map_err(|e| e.to_string())?
            } else if no_stream || json {
                gen.generate(&prompt, &params).map_err(|e| e.to_string())?
            } else {
                print!("{prompt}");
                let mut out = std::io::stdout();
                let r = gen
                    .generate_streaming(&prompt, &params, |chunk| {
                        print!("{chunk}");
                        let _ = out.flush();
                    })
                    .map_err(|e| e.to_string())?;
                println!();
                r
            };
            if json {
                println!("{}", serde_json::to_string(&result).map_err(|e| e.to_string())?);
            } else if no_stream {
                println!("{}", result.text);
            }
            if !json && !no_stream {
                eprintln!(
                    "[{} tokens, {:.1} tok/s, finish={}]",
                    result.generated_tokens, result.tokens_per_second, result.finish_reason
                );
            }
            Ok(())
        }
        Command::Chat { model, system, max_new_tokens, temperature, top_k, top_p, seed } => {
            let gen = Generator::from_model_dir(&model).map_err(|e| e.to_string())?;
            let params = SamplingParams {
                max_new_tokens, temperature, top_k, top_p, seed, ..Default::default()
            };
            let mut history: Vec<(String, String)> = vec![("system".into(), system)];
            println!("Aether chat (native). /reset clears history, /exit quits.");
            let stdin = std::io::stdin();
            loop {
                print!("\nyou> ");
                std::io::stdout().flush().ok();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                    break;
                }
                let line = line.trim().to_string();
                if line.is_empty() {
                    continue;
                }
                if line == "/exit" || line == "/quit" {
                    break;
                }
                if line == "/reset" {
                    history.truncate(1);
                    println!("history reset");
                    continue;
                }
                history.push(("user".into(), line));
                print!("aether> ");
                std::io::stdout().flush().ok();
                let result = gen
                    .generate_ids(
                        &gen.chat_ids(&history, max_new_tokens).map_err(|e| e.to_string())?,
                        &params,
                        Some(&mut |chunk: &str| {
                            print!("{chunk}");
                            std::io::stdout().flush().ok();
                        }),
                    )
                    .map_err(|e| e.to_string())?;
                println!("\n[{:.1} tok/s]", result.tokens_per_second);
                history.push(("assistant".into(), result.text));
            }
            Ok(())
        }
        Command::Bench { model, prompt, max_new_tokens, json } => {
            let load_start = Instant::now();
            let gen = Generator::from_model_dir(&model).map_err(|e| e.to_string())?;
            let load_s = load_start.elapsed().as_secs_f64();
            let params = SamplingParams {
                max_new_tokens, greedy: true, ..Default::default()
            };
            let result = gen.generate(&prompt, &params).map_err(|e| e.to_string())?;
            let report = json!({
                "backend": "rust-native",
                "simd": aether_tensor::simd::active_backend(),
                "load_time_s": load_s,
                "parameters": gen.model.num_parameters(),
                "prompt_tokens": result.prompt_tokens,
                "generated_tokens": result.generated_tokens,
                "time_to_first_token_s": result.time_to_first_token_s,
                "elapsed_s": result.elapsed_s,
                "tokens_per_second": result.tokens_per_second,
                "threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            });
            if json {
                println!("{report}");
            } else {
                println!("{}", serde_json::to_string_pretty(&report).unwrap());
            }
            Ok(())
        }
        Command::Logits { model, tokens, json } => {
            let gen = Generator::from_model_dir(&model).map_err(|e| e.to_string())?;
            let ids = parse_ids(&tokens)?;
            let logits = gen.logits(&ids).map_err(|e| e.to_string())?;
            if json {
                println!("{}", json!({"tokens": ids, "logits": logits}));
            } else {
                for (i, v) in logits.iter().enumerate() {
                    println!("{i}\t{v}");
                }
            }
            Ok(())
        }
        Command::Quantize { model, output, bits, scheme, group_size, analyze, json } => {
            let scheme = Scheme::parse(&scheme, group_size)?;
            let report = quantize_model_dir(&model, &output, bits, scheme)?;
            if json {
                println!("{}", serde_json::to_string(&report).map_err(|e| e.to_string())?);
            } else {
                println!("quantized {} tensors to INT{bits} ({})", report.tensors.len(), report.scheme);
                println!("original : {} bytes", report.original_bytes);
                println!("quantized: {} bytes ({:.2}x smaller)", report.quantized_bytes, report.compression_ratio);
                println!("mean SNR : {:.2} dB", report.mean_snr_db);
                if let Some(w) = &report.worst_tensor {
                    println!("worst    : {w}");
                }
                if analyze {
                    for t in &report.tensors {
                        println!(
                            "  {:<48} rmse {:.5}  snr {:>6.2} dB  cos {:.5}",
                            t.name, t.error.rmse, t.error.snr_db, t.error.cosine
                        );
                    }
                }
                println!("output   : {}", output.display());
            }
            Ok(())
        }
        Command::Dequantize { model, output } => {
            let n = dequantize_model_dir(&model, &output)?;
            println!("wrote {n} tensors to {}", output.display());
            Ok(())
        }
        Command::TrainTiny { task, steps, context, dim, hidden, json } => {
            let report = match task.as_str() {
                "linear" => aether_training::tasks::linear_regression(steps),
                "xor" => aether_training::tasks::xor(steps),
                "mlp" => aether_training::tasks::mlp(steps),
                "char" | "char-lm" => aether_training::tasks::char_lm(steps, context, hidden),
                "transformer" | "tiny-transformer" => {
                    aether_training::tasks::tiny_transformer(steps, context, dim, hidden)
                }
                other => return Err(format!(
                    "unknown task {other}; choose linear, xor, mlp, char, transformer"
                )),
            }
            .map_err(|e| e.to_string())?;
            if json {
                println!("{}", serde_json::to_string(&report).map_err(|e| e.to_string())?);
            } else {
                println!("task      : {}", report.task);
                println!("steps     : {}", report.steps);
                println!("parameters: {}", report.parameters);
                println!("loss      : {:.4} -> {:.4}", report.initial_loss, report.final_loss);
                println!("seconds   : {:.2}", report.seconds);
                if let Some(sample) = report.extra.get("sample").and_then(|v| v.as_str()) {
                    println!("sample    : {sample}");
                }
                if let Some(acc) = report.extra.get("accuracy").and_then(|v| v.as_f64()) {
                    println!("accuracy  : {:.2}", acc);
                }
            }
            Ok(())
        }
    }
}

fn load_tokenizer(model: &PathBuf) -> Result<BPETokenizer, String> {
    BPETokenizer::from_file(model.join("tokenizer.json")).map_err(|e| e.to_string())
}

fn parse_ids(text: &str) -> Result<Vec<u32>, String> {
    text.split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().map_err(|_| format!("invalid token id {s:?}")))
        .collect()
}

fn info(json_out: bool) -> Result<(), String> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let cpu = if cfg!(windows) {
        std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".into())
    } else if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
        text.lines()
            .find(|l| l.starts_with("model name"))
            .and_then(|l| l.split(':').nth(1))
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| "unknown".into())
    } else {
        "unknown".into()
    };
    let mut features = vec![aether_tensor::simd::active_backend()];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            features.push("avx2");
        }
        if is_x86_feature_detected!("fma") {
            features.push("fma");
        }
        if is_x86_feature_detected!("avx512f") {
            features.push("avx512f");
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            features.push("neon");
        }
    }
    let report = json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cpu": cpu,
        "threads": threads,
        "simd": features,
        "version": env!("CARGO_PKG_VERSION"),
        "gpu": "not implemented in the native runtime (CPU only)",
    });
    if json_out {
        println!("{report}");
    } else {
        println!("Aether native runtime {}", env!("CARGO_PKG_VERSION"));
        println!("OS      : {} ({})", std::env::consts::OS, std::env::consts::ARCH);
        println!("CPU     : {cpu}");
        println!("Threads : {threads}");
        println!("SIMD    : {}", features.join(", "));
        println!("GPU     : not implemented in the native runtime (CPU only)");
    }
    Ok(())
}

fn inspect(model: &PathBuf, json_out: bool) -> Result<(), String> {
    let start = Instant::now();
    let m = Model::load(model).map_err(|e| e.to_string())?;
    let load_s = start.elapsed().as_secs_f64();
    let tok_path = model.join("tokenizer.json");
    let tokenizer = if tok_path.exists() {
        Some(BPETokenizer::from_file(&tok_path).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let report = json!({
        "path": model,
        "name": m.config.name,
        "preset": m.config.preset,
        "parameters": m.num_parameters(),
        "config_parameters": m.config.num_parameters(),
        "layers": m.config.num_layers,
        "hidden_size": m.config.hidden_size,
        "heads": m.config.num_heads,
        "kv_heads": m.config.num_kv_heads,
        "intermediate_size": m.config.intermediate_size,
        "context": m.config.max_seq_len,
        "vocab_size": m.config.vocab_size,
        "tied_embeddings": m.config.tie_word_embeddings,
        "tokenizer_vocab": tokenizer.as_ref().map(|t| t.vocab_size()),
        "load_time_s": load_s,
    });
    if json_out {
        println!("{report}");
    } else {
        println!("model      : {} [{}]", m.config.name, m.config.preset);
        println!("parameters : {} ({:.2}M)", m.num_parameters(), m.num_parameters() as f64 / 1e6);
        println!(
            "architecture: {} layers, hidden {}, {} heads / {} kv, ffn {}",
            m.config.num_layers, m.config.hidden_size, m.config.num_heads,
            m.config.num_kv_heads, m.config.intermediate_size
        );
        println!("context    : {}", m.config.max_seq_len);
        println!("vocab      : {}", m.config.vocab_size);
        println!("tokenizer  : {}", tokenizer.as_ref().map(|t| t.vocab_size().to_string()).unwrap_or_else(|| "missing".into()));
        println!("load time  : {load_s:.3}s");
    }
    Ok(())
}
