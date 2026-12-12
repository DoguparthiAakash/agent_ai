//! Local HTTP API for Aether models.
//!
//! Endpoints (partial OpenAI compatibility):
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/completions
//!   POST /v1/chat/completions
//!   POST /v1/tokenize
//!   POST /v1/detokenize
//!   GET  /v1/system
//!
//! Limitations: no tool calls, no logprobs, no multi-model routing, no
//! batching across requests, and `n` must be 1. Streaming uses SSE.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use aether_inference::{GenerationResult, Generator, SamplingParams};
use axum::extract::{State, rejection::JsonRejection};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;

#[derive(Parser)]
#[command(name = "aether-server", version, about = "Local Aether inference API")]
struct Args {
    #[arg(long)]
    model: std::path::PathBuf,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long, default_value_t = 2048)]
    context_limit: usize,
    #[arg(long)]
    api_key: Option<String>,
    #[arg(long, default_value_t = 2)]
    max_concurrent: usize,
}

struct AppState {
    generator: Arc<Generator>,
    model_id: String,
    api_key: Option<String>,
    context_limit: usize,
    permits: Arc<Semaphore>,
    started: Instant,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self { status: StatusCode::BAD_REQUEST, message: msg.into() }
    }
    fn unauthorized() -> Self {
        Self { status: StatusCode::UNAUTHORIZED, message: "invalid or missing API key".into() }
    }
    fn too_many() -> Self {
        Self { status: StatusCode::TOO_MANY_REQUESTS, message: "too many concurrent requests".into() }
    }
    fn internal(msg: impl Into<String>) -> Self {
        Self { status: StatusCode::INTERNAL_SERVER_ERROR, message: msg.into() }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({"error": {"message": self.message, "type": "invalid_request_error"}})),
        )
            .into_response()
    }
}

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    stop: Option<Vec<String>>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    n: Option<usize>,
}

#[derive(Deserialize, Clone)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: String,
}

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    stop: Option<Vec<String>>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
struct TokenizeRequest {
    text: String,
}

#[derive(Deserialize)]
struct DetokenizeRequest {
    tokens: Vec<u32>,
}

fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(expected) = &state.api_key else { return Ok(()) };
    let header = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let token = header.strip_prefix("Bearer ").unwrap_or(header);
    if token == expected {
        Ok(())
    } else {
        Err(ApiError::unauthorized())
    }
}

fn sampling_from(
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repetition_penalty: Option<f32>,
    stop: Option<Vec<String>>,
    seed: Option<u64>,
    context_limit: usize,
) -> Result<SamplingParams, ApiError> {
    let params = SamplingParams {
        max_new_tokens: max_tokens.unwrap_or(64),
        temperature: temperature.unwrap_or(0.8),
        top_p: top_p.unwrap_or(0.9),
        top_k: top_k.unwrap_or(40),
        repetition_penalty: repetition_penalty.unwrap_or(1.0),
        greedy: temperature == Some(0.0),
        seed,
        stop: stop.unwrap_or_default(),
    };
    params.validate().map_err(ApiError::bad_request)?;
    if params.max_new_tokens > context_limit {
        return Err(ApiError::bad_request(format!(
            "max_tokens {} exceeds the context limit {}",
            params.max_new_tokens, context_limit
        )));
    }
    Ok(params)
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "model": state.model_id,
        "uptime_s": state.started.elapsed().as_secs_f64(),
    }))
}

async fn models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    Ok(Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "owned_by": "aether",
            "context_length": state.generator.context_len(),
            "parameters": state.generator.model.num_parameters(),
        }]
    })))
}

async fn system(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    Ok(Json(json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        "simd": aether_tensor::simd::active_backend(),
        "backend": "rust-native-cpu",
        "model": state.model_id,
        "parameters": state.generator.model.num_parameters(),
        "context_length": state.generator.context_len(),
        "context_limit": state.context_limit,
        "uptime_s": state.started.elapsed().as_secs_f64(),
    })))
}

async fn tokenize(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<TokenizeRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let Json(req) = body.map_err(|e| ApiError::bad_request(e.body_text()))?;
    let ids = state.generator.tokenizer.encode(&req.text);
    Ok(Json(json!({"tokens": ids, "count": ids.len()})))
}

async fn detokenize(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<DetokenizeRequest>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    check_auth(&state, &headers)?;
    let Json(req) = body.map_err(|e| ApiError::bad_request(e.body_text()))?;
    let text = state
        .generator
        .tokenizer
        .decode_skip_special(&req.tokens)
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    Ok(Json(json!({"text": text})))
}

fn completion_payload(model: &str, result: &GenerationResult) -> Value {
    json!({
        "id": format!("cmpl-{}", result.elapsed_s.to_bits()),
        "object": "text_completion",
        "created": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        "model": model,
        "choices": [{
            "text": result.text,
            "index": 0,
            "finish_reason": result.finish_reason,
        }],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.generated_tokens,
            "total_tokens": result.prompt_tokens + result.generated_tokens,
        },
        "aether": {
            "tokens_per_second": result.tokens_per_second,
            "time_to_first_token_s": result.time_to_first_token_s,
        }
    })
}

fn chat_payload(model: &str, result: &GenerationResult) -> Value {
    json!({
        "id": format!("chatcmpl-{}", result.elapsed_s.to_bits()),
        "object": "chat.completion",
        "created": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result.text},
            "finish_reason": result.finish_reason,
        }],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.generated_tokens,
            "total_tokens": result.prompt_tokens + result.generated_tokens,
        },
        "aether": {
            "tokens_per_second": result.tokens_per_second,
            "time_to_first_token_s": result.time_to_first_token_s,
        }
    })
}

enum StreamMsg {
    Chunk(String),
    Done(GenerationResult),
}

fn sse_stream(rx: mpsc::Receiver<StreamMsg>, chat: bool, model: String)
    -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>>
{
    let stream = ReceiverStream::new(rx).map(move |msg| {
        let event = match msg {
            StreamMsg::Chunk(text) => {
                let payload = if chat {
                    json!({"object": "chat.completion.chunk", "model": model,
                           "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]})
                } else {
                    json!({"object": "text_completion", "model": model,
                           "choices": [{"index": 0, "text": text, "finish_reason": null}]})
                };
                Event::default().data(payload.to_string())
            }
            StreamMsg::Done(result) => {
                let payload = if chat {
                    json!({"object": "chat.completion.chunk", "model": model,
                           "choices": [{"index": 0, "delta": {}, "finish_reason": result.finish_reason}],
                           "usage": {"prompt_tokens": result.prompt_tokens,
                                     "completion_tokens": result.generated_tokens,
                                     "total_tokens": result.prompt_tokens + result.generated_tokens}})
                } else {
                    json!({"object": "text_completion", "model": model,
                           "choices": [{"index": 0, "text": "", "finish_reason": result.finish_reason}],
                           "usage": {"prompt_tokens": result.prompt_tokens,
                                     "completion_tokens": result.generated_tokens,
                                     "total_tokens": result.prompt_tokens + result.generated_tokens}})
                };
                Event::default().data(payload.to_string())
            }
        };
        Ok(event)
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<CompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    check_auth(&state, &headers)?;
    let Json(req) = body.map_err(|e| ApiError::bad_request(e.body_text()))?;
    if req.n.unwrap_or(1) != 1 {
        return Err(ApiError::bad_request("only n=1 is supported"));
    }
    if let Some(m) = &req.model {
        if m != &state.model_id && m != "default" {
            return Err(ApiError::bad_request(format!("unknown model {m}")));
        }
    }
    let prompt = req.prompt.unwrap_or_default();
    if prompt.trim().is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }
    let params = sampling_from(
        req.max_tokens, req.temperature, req.top_p, req.top_k,
        req.repetition_penalty, req.stop, req.seed, state.context_limit,
    )?;
    let gen = state.generator.clone();
    let model = state.model_id.clone();
    let permit = state.permits.clone().try_acquire_owned().map_err(|_| ApiError::too_many())?;

    if req.stream {
        let (tx, rx) = mpsc::channel::<StreamMsg>(64);
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let sender = tx.clone();
            let result = gen.generate_streaming(&prompt, &params, |chunk| {
                let _ = sender.blocking_send(StreamMsg::Chunk(chunk.to_string()));
            });
            match result {
                Ok(r) => {
                    let _ = tx.blocking_send(StreamMsg::Done(r));
                }
                Err(e) => {
                    let _ = tx.blocking_send(StreamMsg::Chunk(format!("\n[error: {e}]")));
                }
            }
        });
        Ok(sse_stream(rx, false, model).into_response())
    } else {
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            gen.generate(&prompt, &params)
        })
        .await
        .map_err(|e| ApiError::internal(e.to_string()))?
        .map_err(|e| ApiError::internal(e.to_string()))?;
        Ok(Json(completion_payload(&model, &result)).into_response())
    }
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    check_auth(&state, &headers)?;
    let Json(req) = body.map_err(|e| ApiError::bad_request(e.body_text()))?;
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    let params = sampling_from(
        req.max_tokens, req.temperature, req.top_p, req.top_k,
        req.repetition_penalty, req.stop, req.seed, state.context_limit,
    )?;
    let messages: Vec<(String, String)> = req
        .messages
        .iter()
        .map(|m| (m.role.clone(), m.content.clone()))
        .collect();
    let gen = state.generator.clone();
    let model = state.model_id.clone();
    let ids = gen.chat_ids(&messages, params.max_new_tokens).map_err(|e| ApiError::bad_request(e.to_string()))?;
    let permit = state.permits.clone().try_acquire_owned().map_err(|_| ApiError::too_many())?;

    if req.stream {
        let (tx, rx) = mpsc::channel::<StreamMsg>(64);
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let sender = tx.clone();
            let result = gen.generate_ids(&ids, &params, Some(&mut |chunk: &str| {
                let _ = sender.blocking_send(StreamMsg::Chunk(chunk.to_string()));
            }));
            match result {
                Ok(r) => {
                    let _ = tx.blocking_send(StreamMsg::Done(r));
                }
                Err(e) => {
                    let _ = tx.blocking_send(StreamMsg::Chunk(format!("\n[error: {e}]")));
                }
            }
        });
        Ok(sse_stream(rx, true, model).into_response())
    } else {
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            gen.generate_ids(&ids, &params, None)
        })
        .await
        .map_err(|e| ApiError::internal(e.to_string()))?
        .map_err(|e| ApiError::internal(e.to_string()))?;
        Ok(Json(chat_payload(&model, &result)).into_response())
    }
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let generator = match Generator::from_model_dir(&args.model) {
        Ok(g) => Arc::new(g),
        Err(e) => {
            eprintln!("error: cannot load model {}: {e}", args.model.display());
            std::process::exit(2);
        }
    };
    let model_id = generator.model.config.name.clone();
    let state = Arc::new(AppState {
        generator,
        model_id,
        api_key: args.api_key.clone(),
        context_limit: args.context_limit,
        permits: Arc::new(Semaphore::new(args.max_concurrent.max(1))),
        started: Instant::now(),
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/system", get(system))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/tokenize", post(tokenize))
        .route("/v1/detokenize", post(detokenize))
        .with_state(state);

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .unwrap_or_else(|_| panic!("invalid bind address"));
    println!(
        "aether-server listening on http://{addr} (model: {}, context limit: {})",
        args.model.display(),
        args.context_limit
    );
    if args.api_key.is_some() {
        println!("API key authentication: enabled");
    }
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot bind {addr}: {e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
    {
        eprintln!("server error: {e}");
        std::process::exit(1);
    }
}
