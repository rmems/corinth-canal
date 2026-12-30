// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Safetensors embedding, gate, and synapse tensor selection.

use super::super::safetensors::{MappedSafetensorsCheckpoint, SafetensorsMetadata};
use super::family::infer_family_safetensors;
use super::{ModelAdapter, SynapseSource};
use crate::error::{HybridError, Result};
use crate::types::ModelFamily;

/// Family-specific Safetensors routing/gate tensor names, in probe order.
///
/// Layouts: GPT-OSS router, DeepSeek dense prefix, MiniMax block_sparse_moe,
/// Gemma4 language_model router, Step moe.gate (after dense prefix), Granite
/// block_sparse_moe.router.layer, Qwen/Cohere language_model gates, generic.
fn safetensors_routing_candidates(family: ModelFamily) -> &'static [&'static str] {
    match family {
        ModelFamily::GptOss => &[
            "model.layers.0.mlp.router.weight",
            "model.layers.0.mlp.gate.weight",
        ],
        // DeepSeek-V3 / Moonlight: first_k_dense_replace often makes layer 0 dense.
        ModelFamily::Moonlight16BA3B | ModelFamily::DeepSeek2 => &[
            "model.layers.1.mlp.gate.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
            "model.layers.1.block_sparse_moe.gate.weight",
            "model.layers.0.block_sparse_moe.gate.weight",
        ],
        // MiniMax-M2/M2.7: block_sparse_moe.gate.weight
        ModelFamily::MiniMax => &[
            "model.layers.0.block_sparse_moe.gate.weight",
            "model.layers.1.block_sparse_moe.gate.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
        ],
        // google/gemma-4-*: language_model.layers.*.router.proj.weight
        ModelFamily::Gemma4 => &[
            "model.language_model.layers.0.router.proj.weight",
            "model.language_model.layers.1.router.proj.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
        ],
        // Qwen3.6 multimodal MoE: language_model.layers.*.mlp.gate.weight
        ModelFamily::Qwen3Moe => &[
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.1.mlp.gate.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
        ],
        // Command A+ / Cohere2Vision: language_model MoE gates
        ModelFamily::Cohere => &[
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.1.mlp.gate.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
        ],
        // Step-3.5-Flash: moe_layers_enum often starts at layer 3 (dense 0..2).
        ModelFamily::Step => &[
            "model.layers.3.moe.gate.weight",
            "model.layers.0.moe.gate.weight",
            "model.layers.1.moe.gate.weight",
            "model.layers.2.moe.gate.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
        ],
        // ibm-granite A800M: block_sparse_moe.router.layer.weight
        ModelFamily::Granite31A800M => &[
            "model.layers.0.block_sparse_moe.router.layer.weight",
            "model.layers.0.block_sparse_moe.gate.weight",
            "model.layers.0.moe.gate.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
        ],
        // microsoft/Phi-tiny-MoE (SlimMoE): block_sparse_moe.gate.weight
        ModelFamily::SlimMoe => &[
            "model.layers.0.block_sparse_moe.gate.weight",
            "model.layers.0.moe.gate.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
        ],
        // LiquidAI LFM2-MoE: feed_forward.gate (not mlp.gate); MoE layers often mid-stack.
        ModelFamily::Lfm2Moe => &[
            "model.layers.0.feed_forward.gate.weight",
            "model.layers.1.feed_forward.gate.weight",
            "model.layers.10.feed_forward.gate.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
        ],
        // microsoft/GRIN-MoE: first block_sparse router is layer 1 (no layer-0 gate).
        ModelFamily::Grin => &[
            "model.layers.1.block_sparse_moe.gate.weight",
            "model.layers.0.block_sparse_moe.gate.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
        ],
        _ => &[
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
            "model.layers.1.mlp.gate.weight",
            "model.layers.0.block_sparse_moe.gate.weight",
            "model.layers.1.block_sparse_moe.gate.weight",
            "model.layers.0.moe.gate.weight",
            "model.language_model.layers.0.mlp.gate.weight",
            "model.layers.0.feed_forward.gate.weight",
        ],
    }
}

/// Pick the first existing routing/gate tensor for a Safetensors MoE pack.
fn resolve_safetensors_routing_tensor(
    family: ModelFamily,
    checkpoint: &MappedSafetensorsCheckpoint,
    path: &str,
) -> Result<String> {
    for name in safetensors_routing_candidates(family) {
        if checkpoint.tensor_info(name).is_some() {
            return Ok((*name).to_owned());
        }
    }
    Err(HybridError::MissingTensor {
        name: format!(
            "routing tensor for {family:?} (tried family-specific gate/router candidates)"
        ),
        path: path.to_owned(),
    })
}

/// Embedding tensor name for Safetensors packs (multimodal uses language_model prefix).
fn resolve_safetensors_token_embedding(
    family: ModelFamily,
    checkpoint: &MappedSafetensorsCheckpoint,
    path: &str,
) -> Result<String> {
    let mut candidates: Vec<&str> = Vec::new();
    match family {
        // Multimodal MoE packs nest the LM under language_model.
        ModelFamily::Gemma4 | ModelFamily::Qwen3Moe | ModelFamily::Cohere => {
            candidates.push("model.language_model.embed_tokens.weight");
            candidates.push("model.embed_tokens.weight");
        }
        _ => {
            candidates.push("model.embed_tokens.weight");
            candidates.push("model.language_model.embed_tokens.weight");
        }
    }
    for name in candidates {
        if checkpoint.tensor_info(name).is_some() {
            return Ok(name.to_owned());
        }
    }
    Err(HybridError::MissingTensor {
        name: "model.embed_tokens.weight".to_owned(),
        path: path.to_owned(),
    })
}

pub(in crate::moe) fn resolve_safetensors_adapter(
    metadata: &SafetensorsMetadata,
    checkpoint: &MappedSafetensorsCheckpoint,
    family_override: Option<ModelFamily>,
    path: &str,
) -> Result<ModelAdapter> {
    let architecture = metadata.architecture.clone();
    let family = infer_family_safetensors(&architecture, family_override, path)?;
    let hidden_size = metadata.hidden_size;
    let num_layers = metadata.num_layers;
    let num_experts = metadata.num_experts;
    let expert_used_count = metadata.expert_used_count;

    let token_embedding_tensor = resolve_safetensors_token_embedding(family, checkpoint, path)?;
    let routing_tensor = resolve_safetensors_routing_tensor(family, checkpoint, path)?;

    // Validate routing tensor is rank-2 and exposes enough experts.
    let routing_info =
        checkpoint
            .tensor_info(&routing_tensor)
            .ok_or_else(|| HybridError::MissingTensor {
                name: routing_tensor.clone(),
                path: path.to_owned(),
            })?;
    if routing_info.1.len() != 2 {
        return Err(HybridError::UnsupportedFormat(format!(
            "routing tensor '{routing_tensor}' must be rank-2 in '{path}', got dims={:?}",
            routing_info.1
        )));
    }
    let routing_experts = routing_info.1[0].min(routing_info.1[1]);
    if routing_experts < num_experts {
        return Err(HybridError::UnsupportedFormat(format!(
            "routing tensor '{routing_tensor}' in '{path}' only exposes {routing_experts} experts, expected at least {num_experts}"
        )));
    }

    // Safetensors path: use the resolved routing tensor as preferred synapse;
    // detect Int4 quantized weights. Note: float dtypes (F16/BF16/F32)
    // remain synthetic fallback because the GPU synapse loader only
    // supports GGUF-registered tensors today.
    let preferred_gpu_synapse_tensor = Some(routing_tensor.clone());
    let synapse_source = if matches!(routing_info.0, "INT4" | "I4" | "U4") {
        SynapseSource::DequantizedInt4
    } else {
        SynapseSource::SyntheticFallback
    };

    Ok(ModelAdapter {
        family,
        architecture,
        hidden_size,
        num_layers,
        num_experts,
        expert_used_count,
        token_embedding_tensor,
        routing_tensor,
        preferred_gpu_synapse_tensor,
        synapse_source,
        quantization: "safetensors".into(),
    })
}

#[cfg(test)]
mod tests {
    use crate::types::ModelFamily;

    #[test]
    fn safetensors_routing_candidates_cover_codex_layouts() {
        use super::safetensors_routing_candidates as c;
        assert!(
            c(ModelFamily::Granite31A800M)
                .contains(&"model.layers.0.block_sparse_moe.router.layer.weight")
        );
        assert!(c(ModelFamily::Step).contains(&"model.layers.3.moe.gate.weight"));
        assert!(
            c(ModelFamily::Qwen3Moe).contains(&"model.language_model.layers.0.mlp.gate.weight")
        );
        assert!(c(ModelFamily::Cohere).contains(&"model.language_model.layers.0.mlp.gate.weight"));
        assert!(c(ModelFamily::Lfm2Moe).contains(&"model.layers.0.feed_forward.gate.weight"));
        assert!(c(ModelFamily::Lfm2Moe).contains(&"model.layers.10.feed_forward.gate.weight"));
        assert!(c(ModelFamily::Grin).contains(&"model.layers.1.block_sparse_moe.gate.weight"));
        assert!(c(ModelFamily::SlimMoe).contains(&"model.layers.0.block_sparse_moe.gate.weight"));
    }
}
