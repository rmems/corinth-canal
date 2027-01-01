// SPDX-License-Identifier: Apache-2.0 OR MIT
//! GGUF topology, embedding, gate, and GPU synapse tensor selection.

use super::super::gguf::{GgufMetadata, GgufTensorInfo, MappedGgufCheckpoint};
use super::super::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ3_M_BLOCK, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
};
use super::family::infer_family;
use super::{ModelAdapter, SynapseSource};
use crate::error::{HybridError, Result};
use crate::types::ModelFamily;

fn is_token_embedding_supported(info: &GgufTensorInfo, hidden_size: usize) -> bool {
    info.dims.len() == 2
        && info.dims[0] == hidden_size
        && info.dims[1] > 0
        && match info.ggml_type {
            GGML_TYPE_F32 | GGML_TYPE_F16 => true,
            GGML_TYPE_Q8_0 => info.dims[0].is_multiple_of(32),
            GGML_TYPE_Q5_K | GGML_TYPE_Q6_K => info.dims[0].is_multiple_of(256),
            _ => false,
        }
}

fn resolve_token_embedding_tensor(
    checkpoint: &MappedGgufCheckpoint,
    hidden_size: usize,
    path: &str,
) -> Result<String> {
    for name in ["token_embd.weight", "tok_embeddings.weight"] {
        if !checkpoint.has_tensor(name) {
            continue;
        }
        let info = checkpoint.tensor_info(name, path)?;
        if is_token_embedding_supported(info, hidden_size) {
            return Ok(name.to_owned());
        }
        return Err(HybridError::UnsupportedFormat(format!(
            "token embedding tensor '{name}' in '{path}' has unsupported shape/type: ggml_type={} dims={:?} (expected [hidden_size={hidden_size}, vocab_size>0])",
            info.ggml_type, info.dims
        )));
    }
    Err(HybridError::MissingTensor {
        name: "token_embd.weight".into(),
        path: path.to_owned(),
    })
}

/// Resolve the GGUF gate tensor name and reject shapes the runtime cannot index.
///
/// Gate binding (`routing::bind_gate`) requires one dimension to equal
/// `hidden_size` (metadata `embedding_length`, matching the resampled embedding
/// length in `Router::compute_gate_scores`) and the other to be ≥ `num_experts`.
/// Do **not** relax this to `min(d0, d1) >= num_experts`: that previously
/// accepted tensors that then failed on the first gate-score pass.
fn resolve_routing_tensor(
    checkpoint: &MappedGgufCheckpoint,
    hidden_size: usize,
    num_experts: usize,
    path: &str,
) -> Result<String> {
    let routing_tensor = checkpoint
        .find_first_tensor_with_suffix("ffn_gate_inp.weight")
        .or_else(|| checkpoint.find_first_tensor_with_suffix("ffn_gate.weight"))
        .ok_or_else(|| HybridError::MissingTensor {
            name: "ffn_gate_inp.weight".into(),
            path: path.to_owned(),
        })?
        .to_owned();
    let routing_info = checkpoint.tensor_info(&routing_tensor, path)?;
    if routing_info.ggml_type != GGML_TYPE_F32 || routing_info.dims.len() != 2 {
        return Err(HybridError::UnsupportedFormat(format!(
            "routing tensor '{routing_tensor}' must be rank-2 F32 in '{path}', got dims={:?} ggml_type={}",
            routing_info.dims, routing_info.ggml_type
        )));
    }
    let (d0, d1) = (routing_info.dims[0], routing_info.dims[1]);
    // The gate accepts both orientations, preferring the leading hidden dimension.
    let has_hidden_size_dim = d0 == hidden_size || d1 == hidden_size;
    if !has_hidden_size_dim {
        return Err(HybridError::UnsupportedFormat(format!(
            "routing tensor '{routing_tensor}' in '{path}' has unsupported orientation dims={d0}x{d1}; expected one dimension to equal hidden_size={hidden_size} and the other to be at least {num_experts}"
        )));
    }
    let routing_experts = if d0 == hidden_size { d1 } else { d0 };
    if routing_experts < num_experts {
        return Err(HybridError::UnsupportedFormat(format!(
            "routing tensor '{routing_tensor}' in '{path}' only exposes {routing_experts} experts, expected at least {num_experts}"
        )));
    }
    Ok(routing_tensor)
}

struct GgufTopology {
    hidden_size: usize,
    num_layers: usize,
    num_experts: usize,
    expert_used_count: usize,
}

fn resolve_gguf_topology(
    metadata: &GgufMetadata,
    architecture: &str,
    path: &str,
) -> Result<GgufTopology> {
    let hidden_size = metadata
        .numeric(&format!("{architecture}.embedding_length"))
        .ok_or_else(|| {
            HybridError::UnsupportedFormat(format!(
                "missing '{architecture}.embedding_length' in '{path}'"
            ))
        })?;
    let num_layers = metadata
        .numeric(&format!("{architecture}.block_count"))
        .ok_or_else(|| {
            HybridError::UnsupportedFormat(format!(
                "missing '{architecture}.block_count' in '{path}'"
            ))
        })?;
    let num_experts = metadata
        .numeric(&format!("{architecture}.expert_count"))
        .ok_or_else(|| {
            HybridError::UnsupportedFormat(format!(
                "missing '{architecture}.expert_count' in '{path}'"
            ))
        })?;
    let expert_used_count = metadata
        .numeric(&format!("{architecture}.expert_used_count"))
        .unwrap_or(1);
    Ok(GgufTopology {
        hidden_size,
        num_layers,
        num_experts,
        expert_used_count,
    })
}

pub(in crate::moe) fn resolve_adapter(
    metadata: &GgufMetadata,
    checkpoint: &MappedGgufCheckpoint,
    family_override: Option<ModelFamily>,
    path: &str,
) -> Result<ModelAdapter> {
    let architecture = metadata.architecture().to_owned();
    let family = infer_family(&architecture, family_override, path)?;
    let topology = resolve_gguf_topology(metadata, &architecture, path)?;
    let token_embedding_tensor =
        resolve_token_embedding_tensor(checkpoint, topology.hidden_size, path)?;

    let routing_tensor =
        resolve_routing_tensor(checkpoint, topology.hidden_size, topology.num_experts, path)?;

    let preferred_gpu_synapse_tensor = checkpoint
        .has_tensor("blk.0.attn_q.weight")
        .then(|| "blk.0.attn_q.weight".to_owned());
    let synapse_source = preferred_gpu_synapse_tensor
        .as_deref()
        .and_then(|name| checkpoint.tensor_info(name, path).ok())
        .and_then(|info| preferred_source(info, topology.hidden_size))
        .unwrap_or(SynapseSource::RoutingF32);

    Ok(ModelAdapter {
        family,
        architecture,
        hidden_size: topology.hidden_size,
        num_layers: topology.num_layers,
        num_experts: topology.num_experts,
        expert_used_count: topology.expert_used_count,
        token_embedding_tensor,
        routing_tensor,
        preferred_gpu_synapse_tensor,
        synapse_source,
        quantization: metadata.quantization().to_owned(),
    })
}

fn preferred_source(info: &GgufTensorInfo, hidden_size: usize) -> Option<SynapseSource> {
    let &[width, rows] = info.dims.as_slice() else {
        return None;
    };
    if info.ggml_type == GGML_TYPE_F16 && width == hidden_size && rows == hidden_size {
        return Some(SynapseSource::Real);
    }
    // The decoder owns block alignment. Wire type 31 is not an IQ3_M block.
    engram_parser::packed_row_size(info.ggml_type, width).ok()?;
    match info.ggml_type {
        GGML_TYPE_Q8_0 => Some(SynapseSource::DequantizedQ8_0),
        GGML_TYPE_Q5_K => Some(SynapseSource::DequantizedQ5K),
        GGML_TYPE_Q6_K => Some(SynapseSource::DequantizedQ6K),
        GGML_TYPE_IQ3_M_BLOCK => Some(SynapseSource::DequantizedIQ3M),
        _ => None,
    }
}
