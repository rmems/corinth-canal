// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Prompt embeddings used by the calibration runner.

use std::io::Error;
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptEmbeddingProvider {
    Ollama,
    SyntheticFallback,
}

fn resolve_prompt_embedding_provider(value: Option<&str>) -> PromptEmbeddingProvider {
    match value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.to_ascii_lowercase())
        .as_deref()
    {
        None | Some("ollama") => PromptEmbeddingProvider::Ollama,
        _ => PromptEmbeddingProvider::SyntheticFallback,
    }
}

pub fn prompt_embedding_for_validation(prompt_text: &str, target_dim: usize) -> (Vec<f32>, String) {
    let provider = std::env::var("EMBEDDING_PROVIDER").ok();

    if resolve_prompt_embedding_provider(provider.as_deref()) == PromptEmbeddingProvider::Ollama {
        match pooled_prompt_embedding_from_ollama(prompt_text, target_dim) {
            Ok(result) => return result,
            Err(error) => {
                eprintln!(
                    "Ollama prompt embedding unavailable: {}. Falling back to deterministic text hash embedding.",
                    error
                );
            }
        }
    } else {
        eprintln!(
            "Unknown embedding provider '{}'. Falling back to deterministic text hash embedding.",
            provider.as_deref().unwrap_or("<unset>")
        );
    }

    (
        synthetic_text_embedding(prompt_text, target_dim),
        "text_hash_fallback".into(),
    )
}

fn pooled_prompt_embedding_from_ollama(
    prompt_text: &str,
    target_dim: usize,
) -> Result<(Vec<f32>, String), Box<dyn std::error::Error>> {
    let model =
        std::env::var("OLLAMA_EMBED_MODEL").unwrap_or_else(|_| "nomic-embed-text".to_string());
    let url = std::env::var("OLLAMA_EMBED_URL")
        .unwrap_or_else(|_| "http://localhost:11434/api/embed".to_string());
    let prefix =
        std::env::var("OLLAMA_EMBED_PREFIX").unwrap_or_else(|_| "classification: ".to_string());

    let input = format!("{}{}", prefix, prompt_text);
    let payload = serde_json::json!({
        "model": model,
        "input": input,
    });
    let payload_str = serde_json::to_string(&payload)?;

    let output = Command::new("curl")
        .arg("--fail-with-body")
        .arg("--silent")
        .arg("--show-error")
        .arg("--connect-timeout")
        .arg("5")
        .arg("--max-time")
        .arg("30")
        .arg("-X")
        .arg("POST")
        .arg(&url)
        .arg("-H")
        .arg("Content-Type: application/json")
        .arg("-d")
        .arg(&payload_str)
        .output()?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = match (stderr.trim(), stdout.trim()) {
            ("", "") => format!("exit status {}", output.status),
            (stderr, "") => stderr.to_owned(),
            ("", stdout) => stdout.to_owned(),
            (stderr, stdout) => format!("{stderr}; response: {stdout}"),
        };
        return Err(Error::other(format!("Ollama curl request failed: {detail}")).into());
    }

    let stdout = String::from_utf8(output.stdout)?;

    #[derive(serde::Deserialize)]
    struct OllamaResponse {
        embeddings: Option<Vec<Vec<f32>>>,
    }

    let response: OllamaResponse = serde_json::from_str(&stdout).map_err(|e| {
        Error::other(format!(
            "Failed to parse Ollama response: {e}\nResponse: {stdout}"
        ))
    })?;

    let mut embedding = response
        .embeddings
        .and_then(|mut embs| embs.pop())
        .ok_or_else(|| Error::other("Ollama response did not contain embeddings"))?;

    if embedding.len() != target_dim {
        embedding = resample_embedding(&embedding, target_dim);
    }
    normalize_embedding(&mut embedding);

    let label = format!("ollama:{}", model);
    Ok((embedding, label))
}

/// Scale factor applied to the prompt embedding before GPU temporal upload.
///
/// L2-normalised 2048-dim embeddings have per-element magnitude ≈ 0.022.
/// The GIF kernel's `GIF_DRIVE_SCALE=0.75` and `GIF_THRESHOLD_BASE=0.65`
/// require effective drive ≥ ~0.87 per tick to fire.  A gain of 32 lifts
/// per-element input from ~0.022 to ~0.7, producing dot-product drives that
/// comfortably cross threshold and yield healthy 5–15 % firing rates.
///
/// Override via `INPUT_DRIVE_GAIN` env var for per-model tuning.
pub fn input_drive_gain_from_env() -> f32 {
    std::env::var("INPUT_DRIVE_GAIN")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite())
        .unwrap_or(32.0)
}

fn resample_embedding(input: &[f32], target_len: usize) -> Vec<f32> {
    if target_len == 0 {
        return Vec::new();
    }
    if input.len() == target_len {
        return input.to_vec();
    }
    if input.is_empty() {
        return vec![0.0; target_len];
    }
    if target_len == 1 {
        return vec![input.iter().sum::<f32>() / input.len() as f32];
    }

    let scale = (input.len() - 1) as f32 / (target_len - 1) as f32;
    let mut out = Vec::with_capacity(target_len);

    for idx in 0..target_len {
        let source = idx as f32 * scale;
        let lo = source.floor() as usize;
        let hi = source.ceil().min((input.len() - 1) as f32) as usize;
        if lo == hi {
            out.push(input[lo]);
        } else {
            let t = source - lo as f32;
            out.push(input[lo] * (1.0 - t) + input[hi] * t);
        }
    }
    out
}

fn normalize_embedding(values: &mut [f32]) {
    let l2_norm = values.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if l2_norm > 1e-8 {
        for value in values {
            *value /= l2_norm;
        }
    }
}

fn synthetic_text_embedding(prompt_text: &str, target_dim: usize) -> Vec<f32> {
    if target_dim == 0 {
        return Vec::new();
    }

    let bytes = prompt_text.as_bytes();
    if bytes.is_empty() {
        return vec![0.0; target_dim];
    }

    let mut embedding = vec![0.0f32; target_dim];
    for (idx, _) in bytes.iter().enumerate() {
        let start = idx.saturating_sub(3);
        let hash = fnv1a64(&bytes[start..=idx]);
        let slot = (hash as usize) % target_dim;
        let sign = if ((hash >> 11) & 1) == 0 { 1.0 } else { -1.0 };
        let magnitude = 1.0 + (bytes[idx] as f32 / 255.0);
        embedding[slot] += sign * magnitude;
    }

    normalize_embedding(&mut embedding);
    embedding
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_embedding_provider_defaults_to_ollama() {
        assert_eq!(
            resolve_prompt_embedding_provider(None),
            PromptEmbeddingProvider::Ollama
        );
    }

    #[test]
    fn prompt_embedding_provider_accepts_ollama_case_insensitively() {
        assert_eq!(
            resolve_prompt_embedding_provider(Some("  OLLAMA  ")),
            PromptEmbeddingProvider::Ollama
        );
    }

    #[test]
    fn prompt_embedding_provider_rejects_legacy_llama_cpp() {
        assert_eq!(
            resolve_prompt_embedding_provider(Some("llama_cpp")),
            PromptEmbeddingProvider::SyntheticFallback
        );
    }

    #[test]
    fn prompt_embedding_provider_maps_hash_and_synthetic_to_fallback() {
        assert_eq!(
            resolve_prompt_embedding_provider(Some("hash")),
            PromptEmbeddingProvider::SyntheticFallback
        );
        assert_eq!(
            resolve_prompt_embedding_provider(Some("synthetic")),
            PromptEmbeddingProvider::SyntheticFallback
        );
    }
}
