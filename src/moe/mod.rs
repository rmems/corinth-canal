// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Public MoE router API backed by a family-aware GGUF and Safetensors bridge.
//!
//! Private helpers live in:
//! - `moe/gguf/` for GGUF parsing + mapped tensor access
//! - `moe/adapter.rs` for model-family detection and tensor selection
//! - `moe/routing.rs` for routing math and embedding resampling
//! - `moe/safetensors/` for Safetensors header inspection, manifests, and tensor loading

mod adapter;
pub(crate) use adapter::SYNTHETIC_FALLBACK_SOURCE;
mod ggml;
mod gguf;
mod routing;
pub mod safetensors;

use self::adapter::{ModelAdapter, SynapseSource, resolve_adapter, resolve_safetensors_adapter};
use self::gguf::{MappedGgufCheckpoint, probe_and_map_checkpoint};
// Constants used by adapter/routing helpers in this module tree.
use self::ggml::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ3_M_BLOCK, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
};
#[cfg(test)]
use self::ggml::{GGML_TYPE_IQ3_S, GGML_TYPE_Q4_0_4_4, GGUF_MAGIC, GGUF_VERSION};
pub use self::ggml::{ggml_type_label, synapse_dequant_path_supported};
use self::routing::{
    bind_gate, gate_scores, normalize_to_internal_embedding_dim, normalize_voltage,
    resample_embedding, softmax, synthetic_gate_scores,
};
use self::safetensors::MappedSafetensorsCheckpoint;
use crate::error::{HybridError, Result};
pub use crate::types::RoutingMode;
use crate::types::{EMBEDDING_DIM, ModelFamily};
#[cfg(test)]
use engram_parser::{GGUF_VALUE_TYPE_STRING, GGUF_VALUE_TYPE_UINT32};
use hybrid_fusion::top_k_indices;

/// Diagnostic snapshot of the GGUF tensor that the adapter wants to use as
/// the GPU synapse weight source for this router. Returned by
/// [`Router::preferred_gpu_synapse_tensor_descriptor`]; only consumed
/// by `examples/synapse_diagnostic.rs` today, but exposed publicly so
/// future runner / manifest stamping can reuse it without re-mapping the
/// checkpoint. Carries no live tensor data.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GpuSynapseTensorDescriptor {
    pub name: String,
    pub ggml_type_id: u32,
    pub ggml_type_label: &'static str,
    pub dims: Vec<usize>,
    /// `true` iff the runtime currently has a code path that can consume
    /// this `ggml_type` as GPU synapse weights. `F16` uses the registered
    /// direct-load path; supported quantized tensors use dequantized F32
    /// paths, while unsupported tensors can still use a checkpoint-backed
    /// routing-gate fallback.
    pub has_dequant_path: bool,
}

impl RouterMetadata {
    fn synthetic(family: ModelFamily, num_experts: usize, top_k: usize) -> Self {
        Self {
            family,
            architecture: "stub".into(),
            hidden_size: EMBEDDING_DIM,
            num_layers: 0,
            num_experts: num_experts.max(1),
            expert_used_count: top_k.max(1),
            quantization: "stub".into(),
            routing_tensor_name: "synthetic".into(),
            preferred_gpu_synapse_tensor_name: None,
            synapse_source: SYNTHETIC_FALLBACK_SOURCE.into(),
            real_gpu_synapse_tensor_name: None,
        }
    }

    fn from_adapter(adapter: &ModelAdapter) -> Self {
        Self {
            family: adapter.family,
            architecture: adapter.architecture.clone(),
            hidden_size: adapter.hidden_size,
            num_layers: adapter.num_layers,
            num_experts: adapter.num_experts,
            expert_used_count: adapter.expert_used_count,
            quantization: adapter.quantization.clone(),
            routing_tensor_name: adapter.routing_tensor.clone(),
            preferred_gpu_synapse_tensor_name: adapter.preferred_gpu_synapse_tensor.clone(),
            synapse_source: adapter.synapse_source_label().into(),
            real_gpu_synapse_tensor_name: adapter
                .tensor_for(SynapseSource::Real)
                .map(str::to_owned),
        }
    }
}

enum CheckpointBackend {
    Gguf(MappedGgufCheckpoint),
    Safetensors(MappedSafetensorsCheckpoint),
}

struct LoadedCheckpoint {
    backend: CheckpointBackend,
    adapter: ModelAdapter,
    gate: Option<cortex_hybrid::Tensor>,
}

impl LoadedCheckpoint {
    fn open(path: &str, family_override: Option<ModelFamily>) -> Result<Self> {
        let file = std::path::Path::new(path);
        let (backend, adapter) = if !file.is_dir()
            && file
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            let cp = probe_and_map_checkpoint(path)?;
            let adapter = resolve_adapter(cp.metadata(), &cp, family_override, path)?;
            (CheckpointBackend::Gguf(cp), adapter)
        } else {
            let cp = MappedSafetensorsCheckpoint::from_directory(path)?;
            let adapter = resolve_safetensors_adapter(&cp.metadata, &cp, family_override, path)?;
            (CheckpointBackend::Safetensors(cp), adapter)
        };
        Ok(Self {
            backend,
            adapter,
            gate: None,
        })
    }
}

pub struct Router {
    metadata: RouterMetadata,
    model_path: String,
    num_experts: usize,
    top_k: usize,
    routing_mode: RoutingMode,
    expert_membranes: Vec<f32>,
    hidden_membranes: Vec<f32>,
    threshold: f32,
    decay: f32,
    checkpoint: Option<LoadedCheckpoint>,
}

#[derive(Debug, Clone, Default)]
pub struct RouterMetadata {
    pub family: ModelFamily,
    pub architecture: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub expert_used_count: usize,
    pub quantization: String,
    pub routing_tensor_name: String,
    pub preferred_gpu_synapse_tensor_name: Option<String>,
    pub synapse_source: String,
    pub real_gpu_synapse_tensor_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct RouterOutput {
    pub expert_weights: Vec<f32>,
    pub selected_experts: Vec<usize>,
    pub hidden: Vec<f32>,
}

impl Router {
    pub fn load(model_path: &str, num_experts: usize, top_k: usize) -> Result<Self> {
        Self::load_with_family_and_mode(
            model_path,
            num_experts,
            top_k,
            None,
            RoutingMode::StubUniform,
        )
    }

    pub fn load_with_mode(
        model_path: &str,
        num_experts: usize,
        top_k: usize,
        routing_mode: RoutingMode,
    ) -> Result<Self> {
        Self::load_with_family_and_mode(model_path, num_experts, top_k, None, routing_mode)
    }

    pub fn load_with_family_and_mode(
        model_path: &str,
        num_experts: usize,
        top_k: usize,
        family_override: Option<ModelFamily>,
        routing_mode: RoutingMode,
    ) -> Result<Self> {
        let (metadata, checkpoint) = if model_path.is_empty() {
            let experts = num_experts.max(1);
            let metadata = RouterMetadata::synthetic(
                family_override.unwrap_or(ModelFamily::Olmoe),
                experts,
                top_k.clamp(1, experts),
            );
            (metadata, None)
        } else {
            let checkpoint = LoadedCheckpoint::open(model_path, family_override)?;
            (
                RouterMetadata::from_adapter(&checkpoint.adapter),
                Some(checkpoint),
            )
        };
        let num_experts = if num_experts == 0 {
            metadata.num_experts
        } else {
            num_experts
        };
        if num_experts > metadata.num_experts {
            return Err(HybridError::InvalidConfig(format!(
                "num_experts ({num_experts}) exceeds checkpoint expert_count ({})",
                metadata.num_experts
            )));
        }
        let top_k = if top_k == 0 {
            metadata.expert_used_count
        } else {
            top_k
        };

        Ok(Self {
            model_path: model_path.to_owned(),
            num_experts,
            top_k: top_k.max(1).min(num_experts),
            metadata,
            routing_mode,
            expert_membranes: vec![0.0; num_experts],
            hidden_membranes: vec![0.0; EMBEDDING_DIM],
            threshold: 0.75,
            decay: 0.91,
            checkpoint,
        })
    }

    pub fn probe_model(path: &str, family_override: Option<ModelFamily>) -> Result<RouterMetadata> {
        let checkpoint = LoadedCheckpoint::open(path, family_override)?;
        Ok(RouterMetadata::from_adapter(&checkpoint.adapter))
    }

    fn checkpoint(&self) -> Result<&LoadedCheckpoint> {
        self.checkpoint
            .as_ref()
            .ok_or_else(|| HybridError::ModelLoad {
                path: self.model_path.clone(),
                reason: "checkpoint not loaded".into(),
            })
    }

    pub fn forward(&mut self, embedding: &[f32]) -> Result<RouterOutput> {
        if embedding.len() != EMBEDDING_DIM {
            return Err(HybridError::InputLengthMismatch {
                expected: EMBEDDING_DIM,
                got: embedding.len(),
            });
        }

        match self.routing_mode {
            RoutingMode::StubUniform => Ok(self.stub_output()),
            RoutingMode::DenseSim => self.simulate_moe_routing(embedding),
            RoutingMode::SpikingSim => self.spiking_moe_routing(embedding),
        }
    }

    pub fn extract_token_embedding(&mut self, token_id: usize) -> Result<Vec<f32>> {
        let checkpoint = self.checkpoint()?;
        let name = &checkpoint.adapter.token_embedding_tensor;
        let embedding = match &checkpoint.backend {
            CheckpointBackend::Gguf(cp) => {
                cp.extract_token_embedding(name, &self.model_path, token_id)?
            }
            CheckpointBackend::Safetensors(cp) => {
                cp.extract_token_embedding(name, &self.model_path, token_id)?
            }
        };
        Ok(normalize_to_internal_embedding_dim(&embedding))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn registered_gpu_synapse_weights(&mut self, tensor_name: &str) -> Result<&[u16]> {
        let checkpoint = self
            .checkpoint
            .as_mut()
            .ok_or_else(|| HybridError::ModelLoad {
                path: self.model_path.clone(),
                reason: "checkpoint not loaded".into(),
            })?;
        match &mut checkpoint.backend {
            CheckpointBackend::Gguf(cp) => cp.registered_f16_tensor(tensor_name, &self.model_path),
            CheckpointBackend::Safetensors(_) => Err(HybridError::UnsupportedFormat(
                "Safetensors checkpoint does not support GPU synapse registration".into(),
            )),
        }
    }

    pub fn dequantized_q8_0_synapse_tensor_name(&self) -> Option<&str> {
        self.checkpoint
            .as_ref()?
            .adapter
            .tensor_for(SynapseSource::DequantizedQ8_0)
    }

    pub fn dequantized_q5_k_synapse_tensor_name(&self) -> Option<&str> {
        self.checkpoint
            .as_ref()?
            .adapter
            .tensor_for(SynapseSource::DequantizedQ5K)
    }

    /// The single tensor to upload as f32, after any unpacking.
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn upload_tensor_name(&self) -> Option<&str> {
        let adapter = &self.checkpoint.as_ref()?.adapter;
        match adapter.synapse_source {
            SynapseSource::Real | SynapseSource::SyntheticFallback => None,
            _ => adapter.active_synapse_tensor_name(),
        }
    }

    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn synapse_weights_f32(&self) -> Result<Vec<f32>> {
        let checkpoint = self.checkpoint()?;
        let name = self.upload_tensor_name().ok_or_else(|| {
            HybridError::UnsupportedFormat("no f32 synapse upload for this source".into())
        })?;
        let path = &self.model_path;
        match &checkpoint.backend {
            CheckpointBackend::Safetensors(cp) => cp.extract_tensor_f32(name, path),
            CheckpointBackend::Gguf(cp) => {
                let kind = match checkpoint.adapter.synapse_source {
                    SynapseSource::RoutingF32 => return Ok(cp.f32_tensor(name, path)?.to_vec()),
                    SynapseSource::DequantizedQ8_0 => GGML_TYPE_Q8_0,
                    SynapseSource::DequantizedQ5K => GGML_TYPE_Q5_K,
                    SynapseSource::DequantizedQ6K => GGML_TYPE_Q6_K,
                    SynapseSource::DequantizedIQ3M => GGML_TYPE_IQ3_M_BLOCK,
                    _ => {
                        return Err(HybridError::UnsupportedFormat(
                            "invalid GGUF synapse source".into(),
                        ));
                    }
                };
                cp.dequantize_tensor(name, path, kind)
            }
        }
    }

    /// `(src_rows, src_cols)` for GPU synapse resample.
    ///
    /// - **GGUF:** llama.cpp layout — `dims[0]` = contiguous columns per row,
    ///   `dims[1]` = row count (or one row if 1-D). Matches dequant helpers.
    /// - **Safetensors/HF:** C-order — `shape[0]` = rows, `shape[1]` = row
    ///   length (same as [`MappedSafetensorsCheckpoint::extract_token_embedding`]).
    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn synapse_tensor_row_major_shape(
        &self,
        tensor_name: &str,
    ) -> Result<(usize, usize)> {
        match &self.checkpoint()?.backend {
            CheckpointBackend::Gguf(cp) => {
                let info = cp.tensor_info(tensor_name, &self.model_path)?;
                let dims = &info.dims;
                if dims.is_empty() {
                    return Err(HybridError::UnsupportedFormat(format!(
                        "tensor '{tensor_name}' has no dimensions"
                    )));
                }
                let src_cols = dims[0];
                let src_rows = dims.get(1).copied().unwrap_or(1);
                Ok((src_rows, src_cols))
            }
            CheckpointBackend::Safetensors(cp) => {
                let info =
                    cp.tensor_info(tensor_name)
                        .ok_or_else(|| HybridError::MissingTensor {
                            name: tensor_name.to_owned(),
                            path: self.model_path.clone(),
                        })?;
                let dims = info.1;
                if dims.is_empty() {
                    return Err(HybridError::UnsupportedFormat(format!(
                        "tensor '{tensor_name}' has no dimensions"
                    )));
                }
                let src_rows = dims[0];
                let src_cols = dims.get(1).copied().unwrap_or(1);
                Ok((src_rows, src_cols))
            }
        }
    }

    fn simulate_moe_routing(&mut self, embedding: &[f32]) -> Result<RouterOutput> {
        let gate_scores = self.compute_gate_scores(embedding)?;
        let expert_weights = softmax(&gate_scores);
        let selected_experts = top_k_indices(&expert_weights, self.top_k);
        let selected_mass: f32 = selected_experts
            .iter()
            .map(|&idx| expert_weights[idx])
            .sum();
        let hidden: Vec<f32> = embedding.iter().map(|&v| v * selected_mass).collect();

        Ok(RouterOutput {
            expert_weights,
            selected_experts,
            hidden,
        })
    }

    fn spiking_moe_routing(&mut self, embedding: &[f32]) -> Result<RouterOutput> {
        let gate_scores = self.compute_gate_scores(embedding)?;
        let n = self.num_experts;
        let mut membrane_scores = Vec::with_capacity(n);
        let mut expert_spikes = vec![0.0f32; n];

        for expert_id in 0..n {
            self.expert_membranes[expert_id] =
                self.expert_membranes[expert_id] * self.decay + gate_scores[expert_id] * 0.18;

            let spike = if self.expert_membranes[expert_id] > self.threshold {
                self.expert_membranes[expert_id] -= self.threshold;
                1.0
            } else if self.expert_membranes[expert_id] < -self.threshold {
                self.expert_membranes[expert_id] += self.threshold;
                -1.0
            } else {
                0.0
            };

            expert_spikes[expert_id] = spike;
            membrane_scores.push(self.expert_membranes[expert_id] + spike * self.threshold);
        }

        let expert_weights = softmax(&membrane_scores);
        let selected_experts = top_k_indices(&expert_weights, self.top_k);
        let active_mass: f32 = selected_experts
            .iter()
            .map(|&expert_id| expert_spikes[expert_id] * expert_weights[expert_id])
            .sum();

        let mut hidden = vec![0.0f32; EMBEDDING_DIM];
        for (idx, value) in hidden.iter_mut().enumerate() {
            let input = embedding[idx] * active_mass;
            self.hidden_membranes[idx] = self.hidden_membranes[idx] * self.decay + input;
            let spike = if self.hidden_membranes[idx] > self.threshold {
                self.hidden_membranes[idx] -= self.threshold;
                1.0
            } else if self.hidden_membranes[idx] < -self.threshold {
                self.hidden_membranes[idx] += self.threshold;
                -1.0
            } else {
                0.0
            };
            *value = spike * 0.3;
        }

        Ok(RouterOutput {
            expert_weights,
            selected_experts,
            hidden,
        })
    }

    fn compute_gate_scores(&mut self, embedding: &[f32]) -> Result<Vec<f32>> {
        let Some(checkpoint) = &mut self.checkpoint else {
            return Ok(synthetic_gate_scores(self.num_experts, embedding));
        };
        let width = self.metadata.hidden_size;
        let gate = match &checkpoint.gate {
            Some(gate) => gate,
            None => checkpoint.gate.insert(bind_gate(
                &checkpoint.backend,
                &self.model_path,
                &self.metadata.routing_tensor_name,
                width,
                self.num_experts,
            )?),
        };
        let mut input = resample_embedding(embedding, width);
        normalize_voltage(&mut input);
        gate_scores(gate, input)
    }

    fn stub_output(&self) -> RouterOutput {
        let n = self.num_experts.max(1);
        RouterOutput {
            expert_weights: vec![1.0 / n as f32; n],
            selected_experts: (0..self.top_k.min(n)).collect(),
            hidden: vec![0.0; EMBEDDING_DIM],
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.checkpoint.is_some()
    }

    pub fn reset_state(&mut self) {
        self.expert_membranes.fill(0.0);
        self.hidden_membranes.fill(0.0);
    }

    pub fn model_path(&self) -> &str {
        &self.model_path
    }

    pub fn family(&self) -> ModelFamily {
        self.metadata.family
    }

    pub fn architecture(&self) -> &str {
        &self.metadata.architecture
    }

    pub fn quantization(&self) -> &str {
        &self.metadata.quantization
    }

    pub fn hidden_size(&self) -> usize {
        self.metadata.hidden_size
    }

    pub fn num_layers(&self) -> usize {
        self.metadata.num_layers
    }

    pub fn checkpoint_num_experts(&self) -> usize {
        self.metadata.num_experts
    }

    pub fn checkpoint_expert_used_count(&self) -> usize {
        self.metadata.expert_used_count
    }

    pub fn routing_tensor_name(&self) -> &str {
        &self.metadata.routing_tensor_name
    }

    pub fn preferred_gpu_synapse_tensor_name(&self) -> Option<&str> {
        self.metadata.preferred_gpu_synapse_tensor_name.as_deref()
    }

    pub fn real_gpu_synapse_tensor_name(&self) -> Option<&str> {
        self.metadata.real_gpu_synapse_tensor_name.as_deref()
    }

    pub fn synapse_source(&self) -> &str {
        &self.metadata.synapse_source
    }

    /// Diagnostic descriptor for the preferred GPU synapse tensor.
    ///
    /// Returns `None` when the router has no checkpoint mapped (synthetic
    /// stub), when the adapter found no candidate tensor, or when the
    /// candidate tensor cannot be located in the mapped checkpoint. Used by
    /// `examples/synapse_diagnostic.rs` to surface the fallback reason for
    /// quantized GGUF models without dereferencing tensor payload bytes.
    pub fn preferred_gpu_synapse_tensor_descriptor(&self) -> Option<GpuSynapseTensorDescriptor> {
        let name = self.metadata.preferred_gpu_synapse_tensor_name.as_deref()?;
        match &self.checkpoint.as_ref()?.backend {
            CheckpointBackend::Gguf(cp) => {
                let info = cp.tensor_info(name, &self.model_path).ok()?;
                Some(GpuSynapseTensorDescriptor {
                    name: name.to_owned(),
                    ggml_type_id: info.ggml_type,
                    ggml_type_label: ggml_type_label(info.ggml_type),
                    dims: info.dims.clone(),
                    has_dequant_path: synapse_dequant_path_supported(info.ggml_type),
                })
            }
            CheckpointBackend::Safetensors(_) => None,
        }
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn routing_mode(&self) -> RoutingMode {
        self.routing_mode
    }

    #[cfg(test)]
    pub(crate) fn has_state_activity(&self) -> bool {
        self.expert_membranes.iter().any(|&value| value != 0.0)
            || self.hidden_membranes.iter().any(|&value| value != 0.0)
    }
}

#[cfg(test)]
mod tests;

/// Write a temporary Olmoe GGUF with a Q8_0 `blk.0.attn_q.weight` synapse.
/// Used by GPU temporal tests that need a mapped checkpoint (GH#191).
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn write_test_q8_0_olmoe_checkpoint(label: &str) -> std::path::PathBuf {
    let gate_payload = vec![0u8; EMBEDDING_DIM * 64 * std::mem::size_of::<f32>()];
    tests::write_temp_file(&tests::build_q8_0_synapse_checkpoint(gate_payload), label)
}
