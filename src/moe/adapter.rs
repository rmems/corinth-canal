// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Model-family adapter resolution for the GGUF and Safetensors router host.

mod family;
mod gguf;
mod safetensors;

pub(super) use gguf::resolve_adapter;
pub(super) use safetensors::resolve_safetensors_adapter;

use crate::types::ModelFamily;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SynapseSource {
    Real,
    DequantizedQ8_0,
    DequantizedQ5K,
    DequantizedQ6K,
    DequantizedIQ3M,
    RoutingF32,
    DequantizedInt4,
    SyntheticFallback,
}

#[derive(Debug, Clone)]
pub(super) struct ModelAdapter {
    pub(super) family: ModelFamily,
    pub(super) architecture: String,
    pub(super) hidden_size: usize,
    pub(super) num_layers: usize,
    pub(super) num_experts: usize,
    pub(super) expert_used_count: usize,
    pub(super) token_embedding_tensor: String,
    pub(super) routing_tensor: String,
    pub(super) preferred_gpu_synapse_tensor: Option<String>,
    pub(super) synapse_source: SynapseSource,
    pub(super) quantization: String,
}

/// The `synapse_source` string used when no checkpoint synapse tensor is in
/// play. Defined once here because it is a value `run_manifest.json` persists
/// and CLAUDE.md pins; it was previously spelled out separately in
/// `RouterMetadata::synthetic` and again in the temporal fallback.
pub(crate) const SYNTHETIC_FALLBACK_SOURCE: &str = "synthetic-fallback";

impl ModelAdapter {
    pub(super) fn synapse_source_label(&self) -> &'static str {
        match self.synapse_source {
            SynapseSource::Real => "real",
            SynapseSource::DequantizedQ8_0 => "dequantized-q8_0",
            SynapseSource::DequantizedQ5K => "dequantized-q5_k",
            SynapseSource::DequantizedQ6K => "dequantized-q6_k",
            SynapseSource::DequantizedIQ3M => "dequantized-iq3_m",
            SynapseSource::RoutingF32 => "routing-f32",
            SynapseSource::DequantizedInt4 => "dequantized-int4",
            SynapseSource::SyntheticFallback => SYNTHETIC_FALLBACK_SOURCE,
        }
    }

    pub(super) fn active_synapse_tensor_name(&self) -> Option<&str> {
        match self.synapse_source {
            SynapseSource::RoutingF32 => Some(&self.routing_tensor),
            SynapseSource::SyntheticFallback => None,
            _ => self.preferred_gpu_synapse_tensor.as_deref(),
        }
    }

    pub(super) fn tensor_for(&self, source: SynapseSource) -> Option<&str> {
        self.active_synapse_tensor_name()
            .filter(|_| self.synapse_source == source)
    }
}
