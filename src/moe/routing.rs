// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Routing math and embedding resampling for the GGUF and Safetensors router bridge.

use super::CheckpointBackend;
use crate::error::{HybridError, Result};
#[cfg(feature = "saaq-divisive-normalization")]
use crate::normalization::{DivisiveNormalizationConfig, divisive_normalize};
use crate::types::EMBEDDING_DIM;
use cortex_hybrid::stage::{ReferenceStageParams, StageInput, StageSource};
use cortex_hybrid::{AnnExecutor, AnnStage, ReferenceExecutor, StageId, StageKind, Tensor};
use std::borrow::Cow;
use std::sync::LazyLock;

fn gate_error(error: cortex_hybrid::CortexError) -> HybridError {
    HybridError::UnsupportedFormat(format!("routing gate: {error}"))
}

/// Bind the gate once, on the first non-stub forward. Keep only the active
/// columns in [hidden, expert] order so each tick does one row × matrix.
pub(super) fn bind_gate(
    checkpoint: &CheckpointBackend,
    path: &str,
    name: &str,
    hidden: usize,
    experts: usize,
) -> Result<Tensor> {
    let (shape, weights) = match checkpoint {
        CheckpointBackend::Gguf(cp) => {
            let dims = &cp.tensor_info(name, path)?.dims;
            (dims.as_slice(), Cow::Borrowed(cp.f32_tensor(name, path)?))
        }
        CheckpointBackend::Safetensors(cp) => {
            let (_, dims) = cp
                .tensor_info(name)
                .ok_or_else(|| HybridError::MissingTensor {
                    name: name.to_owned(),
                    path: path.to_owned(),
                })?;
            // Unlike GGUF, the Safetensors bridge requires an exact expert count.
            if dims != [hidden, experts] && dims != [experts, hidden] {
                return Err(HybridError::UnsupportedFormat(format!(
                    "unsupported safetensors routing tensor orientation {dims:?} for hidden_size={hidden}"
                )));
            }
            (dims, Cow::Owned(cp.extract_tensor_f32(name, path)?))
        }
    };
    gate_matrix(weights, shape, hidden, experts)
}

fn gate_matrix(
    weights: Cow<'_, [f32]>,
    shape: &[usize],
    hidden: usize,
    experts: usize,
) -> Result<Tensor> {
    if let &[rows, cols] = shape
        && rows.checked_mul(cols) != Some(weights.len())
    {
        return Err(HybridError::UnsupportedFormat(
            "routing gate size mismatch".into(),
        ));
    }
    // The original bridge gives the leading hidden dimension precedence on ties.
    match *shape {
        [rows, cols] if rows == hidden && cols >= experts => {
            let active = if cols == experts {
                weights.into_owned()
            } else {
                let mut active = Vec::with_capacity(rows * experts);
                for row in weights.chunks_exact(cols) {
                    active.extend_from_slice(&row[..experts]);
                }
                active
            };
            Tensor::try_from_vec(active, &[hidden, experts]).map_err(gate_error)
        }
        [rows, cols] if rows >= experts && cols == hidden => {
            let active = if rows == experts {
                weights.into_owned()
            } else {
                weights[..experts * cols].to_vec()
            };
            Tensor::try_from_vec(active, &[experts, hidden])
                .and_then(|t| t.try_transpose())
                .map_err(gate_error)
        }
        _ => Err(HybridError::UnsupportedFormat(format!(
            "unsupported routing tensor orientation {shape:?} for hidden_size={hidden}"
        ))),
    }
}

pub(super) fn gate_scores(gate: &Tensor, embedding: Vec<f32>) -> Result<Vec<f32>> {
    // Cortex 0.2 supports a linear Readout. Expert selection happens downstream.
    static READOUT: LazyLock<AnnStage> = LazyLock::new(|| AnnStage {
        id: StageId::new("router.gate").expect("valid static stage ID"),
        kind: StageKind::Readout,
        inputs: vec![StageSource::External("embedding".into())],
    });

    let width = embedding.len();
    let row = Tensor::try_from_vec(embedding, &[1, width]).map_err(gate_error)?;
    // Only the descriptor is shared. Each call borrows this checkpoint's gate.
    let mut executor = ReferenceExecutor::new().bind(
        READOUT.id.clone(),
        ReferenceStageParams::Readout { lm_head: gate },
    );
    let scores = executor
        .execute(&READOUT, &[StageInput::Tensor(&row)])
        .map_err(gate_error)?;
    Ok(scores.data().to_vec())
}

pub(super) fn synthetic_gate_scores(num_experts: usize, embedding: &[f32]) -> Vec<f32> {
    // Corinth drops the remainder of uneven chunks and wraps single values
    // when there are more experts than inputs. Keep that split for replay.
    if num_experts > embedding.len() {
        return embedding
            .iter()
            .copied()
            .cycle()
            .take(num_experts)
            .collect();
    }
    let used = embedding.len() - embedding.len() % num_experts.max(1);
    hybrid_fusion::synthetic_gate_scores(num_experts, &embedding[..used])
}

pub(super) fn softmax(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }

    let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp_scores: Vec<f32> = scores
        .iter()
        .map(|&score| (score - max_score).exp())
        .collect();
    let sum_exp: f32 = exp_scores.iter().sum();
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return vec![1.0 / scores.len() as f32; scores.len()];
    }
    exp_scores
        .into_iter()
        .map(|value| value / sum_exp)
        .collect()
}

pub(super) fn resample_embedding(input: &[f32], target_len: usize) -> Vec<f32> {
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
            continue;
        }
        let t = source - lo as f32;
        out.push(input[lo] * (1.0 - t) + input[hi] * t);
    }
    out
}

#[cfg(not(feature = "saaq-divisive-normalization"))]
pub(super) fn normalize_l2(values: &mut [f32]) {
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for value in values {
            *value /= norm;
        }
    }
}

pub(super) fn normalize_voltage(values: &mut [f32]) {
    #[cfg(feature = "saaq-divisive-normalization")]
    divisive_normalize(values, DivisiveNormalizationConfig::default());
    #[cfg(not(feature = "saaq-divisive-normalization"))]
    normalize_l2(values);
}

pub(super) fn normalize_to_internal_embedding_dim(input: &[f32]) -> Vec<f32> {
    let mut out = resample_embedding(input, EMBEDDING_DIM);
    normalize_voltage(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_keeps_active_experts_in_both_layouts_and_prefers_hidden_first_on_ties() {
        for (shape, weights) in [
            ([2, 3], &[1., 2., 99., 3., 4., 99.][..]),
            ([3, 2], &[1., 3., 2., 4., 99., 99.][..]),
            ([2, 2], &[1., 2., 3., 4.][..]),
        ] {
            let gate = gate_matrix(Cow::Borrowed(weights), &shape, 2, 2).unwrap();
            assert_eq!(gate_scores(&gate, vec![2., -1.]).unwrap(), [-1., 0.]);
        }
        assert!(gate_matrix(Cow::Borrowed(&[1.; 5]), &[2, 3], 2, 2).is_err());
    }

    #[test]
    fn gate_readout_matches_hand_computed_logits() {
        let gate = Tensor::try_from_vec(vec![1., 2., 3., 4., -1., 0.5], &[2, 3]).unwrap();
        // Two times the first row minus the second, before softmax or top-k.
        assert_eq!(gate_scores(&gate, vec![2., -1.]).unwrap(), [-2., 5., 5.5]);
        assert!(matches!(
            gate_scores(&gate, vec![2.]),
            Err(HybridError::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn synthetic_routing_preserves_uneven_chunks_and_wrapping() {
        let input = [1., 2., 3., 4., 5.];
        assert_eq!(synthetic_gate_scores(2, &input), [3., 7.]);
        assert_eq!(synthetic_gate_scores(4, &input[..2]), [1., 2., 1., 2.]);
    }

    #[test]
    fn top_k_breaks_normalized_ties_by_expert_id() {
        for scores in [[-201., -200., 0.], [0., 0., 1.]] {
            assert_eq!(hybrid_fusion::top_k_indices(&softmax(&scores), 2), [2, 0]);
        }
        let uniform = softmax(&[f32::NAN, 1., 2.]);
        assert_eq!(uniform, [1. / 3.; 3]);
        assert_eq!(hybrid_fusion::top_k_indices(&uniform, 2), [0, 1]);
    }

    #[test]
    fn resample_embedding_preserves_target_length() {
        let input = vec![0.0, 1.0, 0.0, -1.0];
        let out = resample_embedding(&input, 8);
        assert_eq!(out.len(), 8);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[7] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn normalize_to_internal_dim_returns_2048() {
        let input = vec![0.5; 3072];
        let out = normalize_to_internal_embedding_dim(&input);
        assert_eq!(out.len(), EMBEDDING_DIM);
    }

    #[cfg(not(feature = "saaq-divisive-normalization"))]
    #[test]
    fn default_voltage_normalization_keeps_l2_behavior() {
        let mut values = [3.0, 4.0];
        normalize_voltage(&mut values);
        assert_eq!(values, [0.6, 0.8]);
    }

    #[cfg(feature = "saaq-divisive-normalization")]
    #[test]
    fn feature_voltage_normalization_uses_divisive_path() {
        let mut values = [3.0, -4.0];
        normalize_voltage(&mut values);
        assert!(values[0] > 0.0);
        assert_eq!(values[1], 0.0);
    }
}
