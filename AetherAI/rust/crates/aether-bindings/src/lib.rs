//! Python bindings for the native Aether runtime.
//!
//! The module is optional: Python code checks `aether.native.available()`
//! and falls back to pure Python when the extension is not built.

use std::path::PathBuf;
use std::time::Instant;

use aether_inference::{Generator, SamplingParams};
use aether_quantization::{quantize_model_dir, Scheme};
use aether_tensor::{ops, Tensor};
use aether_tokenizer::BPETokenizer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::json;

fn runtime_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn value_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass]
struct PyTokenizer {
    inner: BPETokenizer,
}

#[pymethods]
impl PyTokenizer {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let inner = BPETokenizer::from_file(path).map_err(value_err)?;
        Ok(Self { inner })
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    fn encode_batch(&self, texts: Vec<String>) -> Vec<Vec<u32>> {
        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        self.inner.encode_batch(&refs)
    }

    fn decode(&self, ids: Vec<u32>) -> PyResult<String> {
        self.inner.decode_skip_special(&ids).map_err(value_err)
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    fn num_merges(&self) -> usize {
        self.inner.vocab.num_merges()
    }

    fn special_id(&self, name: &str) -> PyResult<u32> {
        self.inner
            .special_id(name)
            .ok_or_else(|| value_err(format!("unknown special token {name}")))
    }
}

#[pyfunction]
fn tokenizer_load(path: &str) -> PyResult<PyTokenizer> {
    PyTokenizer::new(path)
}

#[pyfunction]
fn model_logits(model_dir: &str, tokens: Vec<u32>) -> PyResult<Vec<f32>> {
    let generator = Generator::from_model_dir(model_dir).map_err(runtime_err)?;
    generator.logits(&tokens).map_err(runtime_err)
}

#[pyfunction]
#[pyo3(signature = (model_dir, prompt, max_new_tokens=32, temperature=0.8, top_k=40,
                    top_p=0.9, repetition_penalty=1.0, greedy=false, seed=None))]
fn generate(
    model_dir: &str,
    prompt: &str,
    max_new_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    greedy: bool,
    seed: Option<u64>,
) -> PyResult<String> {
    let generator = Generator::from_model_dir(model_dir).map_err(runtime_err)?;
    let params = SamplingParams {
        max_new_tokens,
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        greedy,
        seed,
        stop: Vec::new(),
    };
    let result = generator.generate(prompt, &params).map_err(runtime_err)?;
    serde_json::to_string(&result).map_err(runtime_err)
}

#[pyfunction]
fn benchmark(model_dir: &str, prompt: &str, max_new_tokens: usize) -> PyResult<String> {
    let load_start = Instant::now();
    let generator = Generator::from_model_dir(model_dir).map_err(runtime_err)?;
    let load_s = load_start.elapsed().as_secs_f64();
    let params = SamplingParams { max_new_tokens, greedy: true, ..Default::default() };
    let result = generator.generate(prompt, &params).map_err(runtime_err)?;
    let report = json!({
        "backend": "rust-native",
        "simd": aether_tensor::simd::active_backend(),
        "load_time_s": load_s,
        "parameters": generator.model.num_parameters(),
        "prompt_tokens": result.prompt_tokens,
        "generated_tokens": result.generated_tokens,
        "time_to_first_token_s": result.time_to_first_token_s,
        "elapsed_s": result.elapsed_s,
        "tokens_per_second": result.tokens_per_second,
    });
    Ok(report.to_string())
}

#[pyfunction]
#[pyo3(signature = (model_dir, bits=8, scheme="group", group_size=128))]
fn quantize_analyze(model_dir: &str, bits: u8, scheme: &str, group_size: usize) -> PyResult<String> {
    let scheme = Scheme::parse(scheme, group_size).map_err(value_err)?;
    let out = std::env::temp_dir().join(format!(
        "aether_quant_{}_{}",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    let report = quantize_model_dir(model_dir, &out, bits, scheme).map_err(runtime_err)?;
    std::fs::remove_dir_all(&out).ok();
    serde_json::to_string(&report).map_err(runtime_err)
}

#[pyfunction]
fn tensor_matmul(
    a: Vec<f32>,
    a_shape: Vec<usize>,
    b: Vec<f32>,
    b_shape: Vec<usize>,
) -> PyResult<(Vec<f32>, Vec<usize>)> {
    let ta = Tensor::from_vec(a, a_shape).map_err(value_err)?;
    let tb = Tensor::from_vec(b, b_shape).map_err(value_err)?;
    let out = ops::matmul(&ta, &tb).map_err(value_err)?;
    Ok((out.data, out.shape))
}

#[pyfunction]
fn softmax(values: Vec<f32>) -> PyResult<Vec<f32>> {
    let n = values.len();
    if n == 0 {
        return Err(PyValueError::new_err("softmax needs at least one value"));
    }
    let t = Tensor::from_vec(values, vec![1, n]).map_err(value_err)?;
    Ok(ops::softmax(&t).map_err(value_err)?.data)
}

#[pyfunction]
fn softmax_rows(values: Vec<f32>, rows: usize, cols: usize) -> PyResult<Vec<f32>> {
    let t = Tensor::from_vec(values, vec![rows, cols]).map_err(value_err)?;
    Ok(ops::softmax(&t).map_err(value_err)?.data)
}

#[pyfunction]
fn rmsnorm(x: Vec<f32>, rows: usize, cols: usize, weight: Vec<f32>, eps: f32) -> PyResult<Vec<f32>> {
    let t = Tensor::from_vec(x, vec![rows, cols]).map_err(value_err)?;
    let w = Tensor::from_vec(weight, vec![cols]).map_err(value_err)?;
    Ok(ops::rmsnorm(&t, &w, eps).map_err(value_err)?.data)
}

#[pyfunction]
fn hardware_info() -> String {
    let mut features = vec![aether_tensor::simd::active_backend().to_string()];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            features.push("avx2".into());
        }
        if is_x86_feature_detected!("fma") {
            features.push("fma".into());
        }
        if is_x86_feature_detected!("avx512f") {
            features.push("avx512f".into());
        }
    }
    json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        "simd": features,
        "version": env!("CARGO_PKG_VERSION"),
    })
    .to_string()
}

#[pyfunction]
fn model_dir_exists(path: &str) -> bool {
    PathBuf::from(path).join("config.json").exists()
}

#[pymodule]
fn aether_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTokenizer>()?;
    m.add_function(wrap_pyfunction!(tokenizer_load, m)?)?;
    m.add_function(wrap_pyfunction!(model_logits, m)?)?;
    m.add_function(wrap_pyfunction!(generate, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark, m)?)?;
    m.add_function(wrap_pyfunction!(quantize_analyze, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(softmax, m)?)?;
    m.add_function(wrap_pyfunction!(softmax_rows, m)?)?;
    m.add_function(wrap_pyfunction!(rmsnorm, m)?)?;
    m.add_function(wrap_pyfunction!(hardware_info, m)?)?;
    m.add_function(wrap_pyfunction!(model_dir_exists, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
