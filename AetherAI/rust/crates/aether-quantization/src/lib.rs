//! Weight-only quantization: FP32 -> INT8 / INT4 with per-tensor,
//! per-channel or group-wise scales.
//!
//! Scope: weights are quantized for storage and dequantized before the
//! matrix multiply. This is "weight-only" quantization. No native low-precision
//! GEMM is implemented, so speed gains are limited to memory bandwidth; the
//! error and size numbers reported here are measured, not estimated.

use std::collections::HashMap;
use std::path::Path;

use aether_tensor::{ops, Tensor, TensorError};
use aether_transformer::safetensors::{load_safetensors, save_quantized, save_safetensors};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Scheme {
    PerTensor,
    PerChannel,
    Group(usize),
}

impl Scheme {
    pub fn parse(name: &str, group_size: usize) -> Result<Self, String> {
        match name {
            "per-tensor" => Ok(Scheme::PerTensor),
            "per-channel" => Ok(Scheme::PerChannel),
            "group" => Ok(Scheme::Group(group_size.max(1))),
            other => Err(format!("unknown quantization scheme {other}")),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Scheme::PerTensor => "per-tensor".into(),
            Scheme::PerChannel => "per-channel".into(),
            Scheme::Group(g) => format!("group({g})"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizedTensor {
    pub shape: Vec<usize>,
    pub bits: u8,
    pub scheme: Scheme,
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorStats {
    pub max_abs_error: f32,
    pub rmse: f32,
    pub snr_db: f32,
    pub cosine: f32,
}

pub fn quantize(t: &Tensor, bits: u8, scheme: Scheme) -> Result<QuantizedTensor, String> {
    if bits != 4 && bits != 8 {
        return Err("only 4-bit and 8-bit quantization are supported".into());
    }
    if t.ndim() != 2 {
        return Err("quantization expects 2-D weight matrices".into());
    }
    let (rows, cols) = (t.shape[0], t.shape[1]);
    let qmax = if bits == 8 { 127.0f32 } else { 7.0f32 };
    let mut q = vec![0i8; t.data.len()];
    let mut scales = Vec::new();

    match scheme {
        Scheme::PerTensor => {
            let max_abs = t.data.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-8);
            let scale = max_abs / qmax;
            scales.push(scale);
            for (i, v) in t.data.iter().enumerate() {
                q[i] = (v / scale).round().clamp(-qmax, qmax) as i8;
            }
        }
        Scheme::PerChannel => {
            for r in 0..rows {
                let row = &t.data[r * cols..(r + 1) * cols];
                let max_abs = row.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-8);
                let scale = max_abs / qmax;
                scales.push(scale);
                for c in 0..cols {
                    q[r * cols + c] = (row[c] / scale).round().clamp(-qmax, qmax) as i8;
                }
            }
        }
        Scheme::Group(group) => {
            let group = group.max(1);
            for r in 0..rows {
                let mut start = 0usize;
                while start < cols {
                    let end = (start + group).min(cols);
                    let slice = &t.data[r * cols + start..r * cols + end];
                    let max_abs = slice.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-8);
                    let scale = max_abs / qmax;
                    scales.push(scale);
                    for (offset, v) in slice.iter().enumerate() {
                        q[r * cols + start + offset] = (v / scale).round().clamp(-qmax, qmax) as i8;
                    }
                    start = end;
                }
            }
        }
    }
    Ok(QuantizedTensor { shape: t.shape.clone(), bits, scheme, q, scales })
}

pub fn dequantize(qt: &QuantizedTensor) -> Tensor {
    let (rows, cols) = (qt.shape[0], qt.shape[1]);
    let mut data = vec![0.0f32; rows * cols];
    match qt.scheme {
        Scheme::PerTensor => {
            let scale = qt.scales.first().copied().unwrap_or(1.0);
            for (i, v) in qt.q.iter().enumerate() {
                data[i] = *v as f32 * scale;
            }
        }
        Scheme::PerChannel => {
            for r in 0..rows {
                let scale = qt.scales.get(r).copied().unwrap_or(1.0);
                for c in 0..cols {
                    data[r * cols + c] = qt.q[r * cols + c] as f32 * scale;
                }
            }
        }
        Scheme::Group(group) => {
            let group = group.max(1);
            for r in 0..rows {
                let groups_per_row = cols.div_ceil(group);
                for g in 0..groups_per_row {
                    let scale = qt.scales.get(r * groups_per_row + g).copied().unwrap_or(1.0);
                    let start = g * group;
                    let end = (start + group).min(cols);
                    for c in start..end {
                        data[r * cols + c] = qt.q[r * cols + c] as f32 * scale;
                    }
                }
            }
        }
    }
    Tensor::from_vec(data, qt.shape.clone()).expect("quantized shape is valid")
}

pub fn error_stats(original: &Tensor, reconstructed: &Tensor) -> ErrorStats {
    let n = original.data.len().max(1);
    let mut max_abs = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (a, b) in original.data.iter().zip(reconstructed.data.iter()) {
        let e = (a - b).abs();
        max_abs = max_abs.max(e);
        sq_err += (e as f64) * (e as f64);
        signal += (*a as f64) * (*a as f64);
        noise += (e as f64) * (e as f64);
        dot += (*a as f64) * (*b as f64);
        na += (*a as f64) * (*a as f64);
        nb += (*b as f64) * (*b as f64);
    }
    let rmse = (sq_err / n as f64).sqrt() as f32;
    let snr_db = if noise > 0.0 {
        (10.0 * (signal / noise).log10()) as f32
    } else {
        f32::INFINITY
    };
    let cosine = if na > 0.0 && nb > 0.0 {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    } else {
        1.0
    };
    ErrorStats { max_abs_error: max_abs, rmse, snr_db, cosine }
}

/// Pack two signed 4-bit values per byte (low nibble first).
pub fn pack_int4(values: &[i8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().div_ceil(2));
    for pair in values.chunks(2) {
        let lo = (pair[0] + 8) as u8 & 0x0f;
        let hi = if pair.len() > 1 { ((pair[1] + 8) as u8 & 0x0f) << 4 } else { 0 };
        out.push(lo | hi);
    }
    out
}

pub fn unpack_int4(bytes: &[u8], count: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(count);
    for b in bytes {
        out.push(((b & 0x0f) as i8) - 8);
        if out.len() < count {
            out.push(((b >> 4) as i8) - 8);
        }
    }
    out.truncate(count);
    out
}

/// Weight-only linear layer: dequantize `[out, in]`, then compute `x W^T`.
pub fn quantized_matmul(x: &Tensor, qt: &QuantizedTensor) -> Result<Tensor, TensorError> {
    let w = dequantize(qt);
    ops::matmul(x, &w.transpose2d()?)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorReport {
    pub name: String,
    pub shape: Vec<usize>,
    pub original_bytes: usize,
    pub quantized_bytes: usize,
    pub error: ErrorStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationReport {
    pub bits: u8,
    pub scheme: String,
    pub tensors: Vec<TensorReport>,
    pub original_bytes: usize,
    pub quantized_bytes: usize,
    pub compression_ratio: f32,
    pub mean_snr_db: f32,
    pub worst_tensor: Option<String>,
    pub seconds: f32,
}

fn should_quantize(name: &str, t: &Tensor) -> bool {
    t.ndim() == 2
        && t.numel() >= 1024
        && !name.contains("embed_tokens")
        && !name.contains("lm_head")
}

/// Quantize every eligible weight matrix in a model directory.
pub fn quantize_model_dir(
    model_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    bits: u8,
    scheme: Scheme,
) -> Result<QuantizationReport, String> {
    let start = std::time::Instant::now();
    let model_dir = model_dir.as_ref();
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let weights = load_safetensors(model_dir.join("model.safetensors")).map_err(|e| e.to_string())?;

    let mut reports = Vec::new();
    let mut payload: Vec<(String, Vec<i32>, aether_transformer::safetensors::DType, Vec<usize>)> = Vec::new();
    let mut metadata = serde_json::Map::new();
    let mut original_bytes = 0usize;
    let mut quantized_bytes = 0usize;
    let mut snr_sum = 0.0f32;
    let mut snr_count = 0usize;
    let mut worst: Option<(String, f32)> = None;

    for (name, stored) in &weights {
        let tensor = Tensor::from_vec(stored.values.clone(), stored.shape.clone())
            .map_err(|e| e.to_string())?;
        original_bytes += tensor.numel() * 4;
        if !should_quantize(name, &tensor) {
            continue;
        }
        let qt = quantize(&tensor, bits, scheme)?;
        let deq = dequantize(&qt);
        let err = error_stats(&tensor, &deq);
        let packed = if bits == 4 {
            pack_int4(&qt.q)
        } else {
            qt.q.iter().map(|v| *v as u8).collect()
        };
        let dtype = if bits == 4 {
            aether_transformer::safetensors::DType::U8
        } else {
            aether_transformer::safetensors::DType::I8
        };
        let stored_shape = if bits == 4 { vec![packed.len()] } else { qt.shape.clone() };
        payload.push((name.clone(), packed.iter().map(|v| *v as i32).collect(), dtype, stored_shape));
        quantized_bytes += packed.len();
        snr_sum += err.snr_db.min(200.0);
        snr_count += 1;
        if worst.as_ref().map_or(true, |(_, s)| err.snr_db < *s) {
            worst = Some((name.clone(), err.snr_db));
        }
        metadata.insert(
            name.clone(),
            serde_json::json!({
                "shape": qt.shape,
                "bits": bits,
                "scheme": qt.scheme.label(),
                "scales": qt.scales,
                "packed": bits == 4,
                "quantized_bytes": packed.len(),
            }),
        );
        reports.push(TensorReport {
            name: name.clone(),
            shape: tensor.shape.clone(),
            original_bytes: tensor.numel() * 4,
            quantized_bytes: packed.len(),
            error: err,
        });
    }
    if payload.is_empty() {
        return Err("no weight matrices were eligible for quantization".into());
    }
    // Unquantized tensors are copied through unchanged.
    let mut passthrough: Vec<(String, Tensor)> = Vec::new();
    for (name, stored) in &weights {
        let tensor = Tensor::from_vec(stored.values.clone(), stored.shape.clone())
            .map_err(|e| e.to_string())?;
        if !should_quantize(name, &tensor) {
            passthrough.push((name.clone(), tensor));
        }
    }
    save_quantized(out_dir.join("quantized.safetensors"), &payload).map_err(|e| e.to_string())?;
    save_safetensors(out_dir.join("passthrough.safetensors"), &passthrough, &HashMap::new())
        .map_err(|e| e.to_string())?;
    for file in ["config.json", "tokenizer.json"] {
        let src = model_dir.join(file);
        if src.exists() {
            std::fs::copy(&src, out_dir.join(file)).map_err(|e| e.to_string())?;
        }
    }
    let report = QuantizationReport {
        bits,
        scheme: scheme.label(),
        tensors: reports,
        original_bytes,
        quantized_bytes,
        compression_ratio: original_bytes as f32 / quantized_bytes.max(1) as f32,
        mean_snr_db: if snr_count > 0 { snr_sum / snr_count as f32 } else { 0.0 },
        worst_tensor: worst.map(|(n, _)| n),
        seconds: start.elapsed().as_secs_f32(),
    };
    let meta = serde_json::json!({
        "format": "aether-quantized",
        "version": 1,
        "bits": bits,
        "scheme": scheme.label(),
        "tensors": metadata,
        "report": report,
    });
    std::fs::write(
        out_dir.join("quantization.json"),
        serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(report)
}

/// Rebuild a runnable fp32 model directory from a quantized one.
pub fn dequantize_model_dir(quant_dir: impl AsRef<Path>, out_dir: impl AsRef<Path>) -> Result<usize, String> {
    let quant_dir = quant_dir.as_ref();
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let meta_text = std::fs::read_to_string(quant_dir.join("quantization.json")).map_err(|e| e.to_string())?;
    let meta: serde_json::Value = serde_json::from_str(&meta_text).map_err(|e| e.to_string())?;
    let tensors_meta = meta
        .get("tensors")
        .and_then(|v| v.as_object())
        .ok_or("quantization.json has no tensor metadata")?;
    let quantized = load_safetensors(quant_dir.join("quantized.safetensors")).map_err(|e| e.to_string())?;
    let passthrough = load_safetensors(quant_dir.join("passthrough.safetensors")).map_err(|e| e.to_string())?;

    let mut out: Vec<(String, Tensor)> = Vec::new();
    for (name, stored) in &quantized {
        let m = tensors_meta.get(name).ok_or_else(|| format!("missing metadata for {name}"))?;
        let shape: Vec<usize> = m["shape"]
            .as_array()
            .ok_or("bad shape")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let bits = m["bits"].as_u64().unwrap_or(8) as u8;
        let scales: Vec<f32> = m["scales"]
            .as_array()
            .ok_or("bad scales")?
            .iter()
            .map(|v| v.as_f64().unwrap_or(1.0) as f32)
            .collect();
        let scheme = match m["scheme"].as_str().unwrap_or("per-tensor") {
            "per-channel" => Scheme::PerChannel,
            s if s.starts_with("group(") => {
                let g: usize = s.trim_start_matches("group(").trim_end_matches(')').parse().unwrap_or(128);
                Scheme::Group(g)
            }
            _ => Scheme::PerTensor,
        };
        let count: usize = shape.iter().product();
        let q: Vec<i8> = if bits == 4 {
            unpack_int4(&stored.values.iter().map(|v| *v as u8).collect::<Vec<u8>>(), count)
        } else {
            stored.values.iter().map(|v| *v as i8).collect()
        };
        let qt = QuantizedTensor { shape, bits, scheme, q, scales };
        out.push((name.clone(), dequantize(&qt)));
    }
    for (name, stored) in &passthrough {
        out.push((
            name.clone(),
            Tensor::from_vec(stored.values.clone(), stored.shape.clone()).map_err(|e| e.to_string())?,
        ));
    }
    save_safetensors(out_dir.join("model.safetensors"), &out, &HashMap::new()).map_err(|e| e.to_string())?;
    for file in ["config.json", "tokenizer.json"] {
        let src = quant_dir.join(file);
        if src.exists() {
            std::fs::copy(&src, out_dir.join(file)).map_err(|e| e.to_string())?;
        }
    }
    Ok(out.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skewed() -> Tensor {
        let mut data = Vec::new();
        for r in 0..4 {
            for c in 0..32 {
                data.push((r as f32 + 1.0) * (c as f32 * 0.1).sin());
            }
        }
        Tensor::from_vec(data, vec![4, 32]).unwrap()
    }

    #[test]
    fn int8_per_tensor_is_accurate() {
        let t = skewed();
        let qt = quantize(&t, 8, Scheme::PerTensor).unwrap();
        let deq = dequantize(&qt);
        let err = error_stats(&t, &deq);
        assert!(err.rmse < 0.02, "rmse {}", err.rmse);
        assert!(err.cosine > 0.999);
        assert!(err.snr_db > 30.0);
    }

    #[test]
    fn int4_is_less_accurate_than_int8() {
        let t = skewed();
        let e8 = error_stats(&t, &dequantize(&quantize(&t, 8, Scheme::PerChannel).unwrap()));
        let e4 = error_stats(&t, &dequantize(&quantize(&t, 4, Scheme::PerChannel).unwrap()));
        assert!(e4.rmse > e8.rmse);
        assert!(e4.cosine > 0.98);
    }

    #[test]
    fn per_channel_beats_per_tensor_on_skewed_rows() {
        let t = skewed();
        let a = error_stats(&t, &dequantize(&quantize(&t, 4, Scheme::PerTensor).unwrap()));
        let b = error_stats(&t, &dequantize(&quantize(&t, 4, Scheme::PerChannel).unwrap()));
        assert!(b.rmse <= a.rmse);
    }

    #[test]
    fn group_scheme_roundtrip() {
        let t = skewed();
        let qt = quantize(&t, 4, Scheme::Group(8)).unwrap();
        assert_eq!(qt.scales.len(), 4 * 4);
        let deq = dequantize(&qt);
        assert_eq!(deq.shape, t.shape);
    }

    #[test]
    fn int4_packing_roundtrip() {
        let values: Vec<i8> = vec![-8, 7, 0, -1, 3, 3, -8, -8, 5];
        let packed = pack_int4(&values);
        assert_eq!(packed.len(), 5);
        assert_eq!(unpack_int4(&packed, values.len()), values);
    }

    #[test]
    fn quantized_matmul_matches_dequantized() {
        let w = skewed();
        let qt = quantize(&w, 8, Scheme::PerChannel).unwrap();
        let x = Tensor::from_vec(vec![1.0; 32], vec![1, 32]).unwrap();
        let a = quantized_matmul(&x, &qt).unwrap();
        let b = ops::matmul(&x, &dequantize(&qt).transpose2d().unwrap()).unwrap();
        assert_eq!(a.data, b.data);
        assert_eq!(a.shape, vec![1, 4]);
    }

    #[test]
    fn rejects_bad_bits() {
        let t = skewed();
        assert!(quantize(&t, 16, Scheme::PerTensor).is_err());
    }
}
