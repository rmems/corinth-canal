// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::{temp_dir, write_safetensors};
use crate::moe::safetensors::discovery::{classify_tensor, discover_candidates};
use crate::moe::safetensors::inspect_safetensors_checkpoint;
use crate::moe::safetensors::manifest::build_manifest;
use engram_parser::safetensors::{SafetensorsTensorRecord as ParserTensorRecord, dtype_size_bytes};
use std::collections::BTreeMap;
use std::fs;

#[test]
fn generic_dense_ffn_names_are_not_moe_expert_candidates() {
    let labels = classify_tensor("model.layers.0.mlp.gate_proj.weight", &[4096, 2048]);
    assert!(!labels.contains(&"moe_expert_candidate"));

    let labels = classify_tensor("model.layers.0.block_sparse_moe.gate.weight", &[8, 2048]);
    assert!(labels.contains(&"moe_router_candidate"));
    assert!(!labels.contains(&"moe_expert_candidate"));
}

#[test]
fn detects_deepseek_v3_family_block_sparse_moe_layout() {
    let dir = temp_dir("deepseek-v3-family");
    let path = dir.join("model.safetensors");
    write_safetensors(
        &path,
        r#"{
                "model.layers.0.block_sparse_moe.gate.weight": {"dtype": "F32", "shape": [8, 2048], "data_offsets": [0, 65536]},
                "model.layers.0.block_sparse_moe.experts.0.w1.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [65536, 65544]},
                "model.layers.0.block_sparse_moe.experts.0.w2.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [65544, 65552]},
                "model.layers.0.block_sparse_moe.experts.0.w3.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [65552, 65560]}
            }"#,
        65_560,
    );

    let manifest = inspect_safetensors_checkpoint(&path).unwrap();
    assert_eq!(
        manifest.candidates.detected_layout_family,
        Some("deepseek_v3_family")
    );
    assert_eq!(
        manifest.candidates.router_tensors,
        vec!["model.layers.0.block_sparse_moe.gate.weight"]
    );
    assert_eq!(manifest.candidates.expert_groups.len(), 1);
    let group = &manifest.candidates.expert_groups[0];
    assert_eq!(group.group_key, "model.layers.0.block_sparse_moe");
    assert_eq!(group.layer_hint, Some(0));
    assert_eq!(group.expert_indices, vec![0]);
    assert_eq!(group.weight_kinds, vec!["w1", "w2", "w3"]);
    assert_eq!(group.source_shards, vec!["model.safetensors"]);
}

fn discovery_tensor(name: &str, shard: &str, dtype: &str, shape: [usize; 2]) -> ParserTensorRecord {
    let byte_size = shape.iter().product::<usize>() * dtype_size_bytes(dtype).unwrap();
    ParserTensorRecord {
        name: name.into(),
        dtype: dtype.into(),
        shape: shape.to_vec(),
        byte_size,
        source_shard: shard.into(),
        data_offsets: [0, byte_size],
        labels: classify_tensor(name, &shape),
    }
}

#[test]
fn detects_requested_named_moe_families() {
    for (family, router_name, expert_name) in [
        (
            "phimoe",
            "phimoe.model.layers.0.moe.gate.weight",
            "phimoe.model.layers.0.moe.experts.1.fc1.weight",
        ),
        (
            "granitemoe",
            "granitemoe.model.layers.0.moe.gate.weight",
            "granitemoe.model.layers.0.moe.experts.1.gate_proj.weight",
        ),
        (
            "afmoe",
            "afmoe.model.layers.0.moe.gating.weight",
            "afmoe.model.layers.0.moe.experts.1.linear_1.weight",
        ),
        (
            "lfm2_moe",
            "lfm2_moe.model.layers.0.feed_forward.gate.weight",
            "lfm2_moe.model.layers.0.feed_forward.experts.1.ffn_up.weight",
        ),
    ] {
        let candidates = discover_candidates(&[
            discovery_tensor(router_name, "router.safetensors", "F32", [16, 2048]),
            discovery_tensor(expert_name, "experts.safetensors", "F16", [2, 2]),
        ]);
        assert_eq!(candidates.detected_layout_family, Some(family));
        assert_eq!(candidates.router_tensors, vec![router_name]);
        assert_eq!(candidates.expert_tensors, vec![expert_name]);
        assert_eq!(candidates.expert_groups.len(), 1);
        assert_eq!(candidates.expert_groups[0].expert_indices, vec![1]);
    }
}

#[test]
fn shape_guard_prevents_ambiguous_dense_gate_router_candidate() {
    let labels = classify_tensor("model.layers.0.mlp.gate.weight", &[4096, 2048]);
    assert!(!labels.contains(&"moe_router_candidate"));

    let labels = classify_tensor("model.layers.0.mlp.gate.weight", &[8, 2048]);
    assert!(labels.contains(&"moe_router_candidate"));

    let labels = classify_tensor("model.layers.0.gating.weight", &[4096, 2048]);
    assert!(!labels.contains(&"moe_router_candidate"));
}

#[test]
fn discovery_does_not_double_list_experts_as_routers() {
    let expert_name = "model.router.moe.experts.0.down_proj.weight";
    let tensor = discovery_tensor(expert_name, "experts.safetensors", "F16", [2, 2]);
    let manifest = build_manifest("single_file", None, 1, BTreeMap::new(), vec![tensor]);
    assert_eq!(manifest.candidates.router_tensors, Vec::<String>::new());
    assert_eq!(manifest.candidates.expert_tensors, vec![expert_name]);
    assert_eq!(manifest.tensors[0].labels, vec!["moe_expert_candidate"]);
}

#[test]
fn named_family_requires_router_and_expert_evidence() {
    let tensor = discovery_tensor(
        "granitemoe.adapter.weight",
        "model.safetensors",
        "F16",
        [2, 2],
    );
    let manifest = build_manifest("single_file", None, 1, BTreeMap::new(), vec![tensor]);
    assert_eq!(manifest.candidates.detected_layout_family, None);
    assert!(manifest.candidates.router_tensors.is_empty());
    assert!(manifest.candidates.expert_tensors.is_empty());
}

#[test]
fn unknown_expert_weight_kind_is_retained() {
    let router_name = "model.layers.0.moe.gate.weight";
    let expert_name = "model.layers.0.moe.experts.0.adapter.weight";
    let router = discovery_tensor(router_name, "router.safetensors", "F32", [4, 2048]);
    let expert = discovery_tensor(expert_name, "experts.safetensors", "F16", [2, 2]);
    let manifest = build_manifest("directory", None, 2, BTreeMap::new(), vec![router, expert]);
    assert_eq!(
        manifest.candidates.detected_layout_family,
        Some("generic_moe")
    );
    assert_eq!(manifest.candidates.expert_tensors, vec![expert_name]);
    assert_eq!(
        manifest.candidates.expert_groups[0].weight_kinds,
        vec!["unknown"]
    );
}

#[test]
fn expert_groups_keep_parallel_layer_stacks_separate() {
    let encoder = "encoder.layers.0.moe.experts.0.w1.weight";
    let decoder = "decoder.layers.0.moe.experts.0.w1.weight";
    let tensors = [encoder, decoder]
        .into_iter()
        .map(|name| discovery_tensor(name, "experts.safetensors", "F16", [2, 2]))
        .collect::<Vec<_>>();

    let manifest = build_manifest("single_file", None, 1, BTreeMap::new(), tensors);
    let group_keys = manifest
        .candidates
        .expert_groups
        .iter()
        .map(|group| group.group_key.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        group_keys,
        vec!["decoder.layers.0.moe", "encoder.layers.0.moe"]
    );
}

#[test]
fn groups_experts_across_hugging_face_index_shards() {
    let dir = temp_dir("hf-expert-groups");
    let router_shard = dir.join("model-00001-of-00002.safetensors");
    let expert_shard = dir.join("model-00002-of-00002.safetensors");
    write_safetensors(
        &router_shard,
        r#"{"model.layers.2.block_sparse_moe.gate.weight": {"dtype": "F32", "shape": [8, 2048], "data_offsets": [0, 65536]}}"#,
        65_536,
    );
    write_safetensors(
        &expert_shard,
        r#"{
                "model.layers.2.block_sparse_moe.experts.0.w1.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 8]},
                "model.layers.2.block_sparse_moe.experts.1.w1.weight": {"dtype": "F16", "shape": [2, 2], "data_offsets": [8, 16]}
            }"#,
        16,
    );
    fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{
                "weight_map": {
                    "model.layers.2.block_sparse_moe.gate.weight": "model-00001-of-00002.safetensors",
                    "model.layers.2.block_sparse_moe.experts.0.w1.weight": "model-00002-of-00002.safetensors",
                    "model.layers.2.block_sparse_moe.experts.1.w1.weight": "model-00002-of-00002.safetensors"
                }
            }"#,
        )
        .unwrap();

    let manifest = inspect_safetensors_checkpoint(&dir).unwrap();
    assert_eq!(manifest.checkpoint.input_kind, "hf_index");
    assert_eq!(manifest.candidates.expert_groups.len(), 1);
    let group = &manifest.candidates.expert_groups[0];
    assert_eq!(group.group_key, "model.layers.2.block_sparse_moe");
    assert_eq!(group.expert_indices, vec![0, 1]);
    assert_eq!(
        group.source_shards,
        vec!["model-00002-of-00002.safetensors"]
    );
    assert!(
        manifest
            .tensors
            .iter()
            .all(|tensor| tensor.source_shard.ends_with(".safetensors"))
    );
}
