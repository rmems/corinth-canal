// SPDX-License-Identifier: Apache-2.0 OR MIT
use engram_parser::safetensors as upstream;

pub(super) use upstream::classify_tensor;

#[derive(Debug, Clone, serde::Serialize)]
pub struct SafetensorsCandidateSummary {
    pub detected_layout_family: Option<&'static str>,
    pub router_tensors: Vec<String>,
    pub expert_tensors: Vec<String>,
    pub router_candidates: Vec<SafetensorsRouterCandidate>,
    pub expert_groups: Vec<SafetensorsExpertGroup>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SafetensorsRouterCandidate {
    pub name: String,
    pub layer_hint: Option<usize>,
    pub source_shard: String,
    pub shape: Vec<usize>,
    pub score: u32,
    pub reasons: Vec<&'static str>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct SafetensorsExpertGroup {
    pub group_key: String,
    pub layer_hint: Option<usize>,
    pub expert_indices: Vec<usize>,
    pub tensor_names: Vec<String>,
    pub source_shards: Vec<String>,
    pub weight_kinds: Vec<&'static str>,
}

// Keep Corinth's serializable manifest types at the public boundary.
pub(super) fn discover_candidates(
    tensors: &[upstream::SafetensorsTensorRecord],
) -> SafetensorsCandidateSummary {
    let summary = upstream::discover_candidates(tensors);
    SafetensorsCandidateSummary {
        detected_layout_family: summary.detected_layout_family,
        router_tensors: summary.router_tensors,
        expert_tensors: summary.expert_tensors,
        router_candidates: summary
            .router_candidates
            .into_iter()
            .map(|candidate| SafetensorsRouterCandidate {
                name: candidate.name,
                layer_hint: candidate.layer_hint,
                source_shard: candidate.source_shard,
                shape: candidate.shape,
                score: candidate.score,
                reasons: candidate.reasons,
            })
            .collect(),
        expert_groups: summary
            .expert_groups
            .into_iter()
            .map(|group| SafetensorsExpertGroup {
                group_key: group.group_key,
                layer_hint: group.layer_hint,
                expert_indices: group.expert_indices,
                tensor_names: group.tensor_names,
                source_shards: group.source_shards,
                weight_kinds: group.weight_kinds,
            })
            .collect(),
    }
}
