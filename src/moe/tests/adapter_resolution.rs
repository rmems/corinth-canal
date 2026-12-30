// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::{
    build_q8_0_payload, build_test_gguf, iq3_s_attention, tokens, write_temp_file, zero_gate,
};
use crate::error::HybridError;
use crate::moe::adapter::{SynapseSource, resolve_adapter};
use crate::moe::ggml::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ3_M_BLOCK, GGML_TYPE_IQ3_S, GGML_TYPE_Q4_0_4_4,
    GGML_TYPE_Q8_0,
};
use crate::moe::gguf::probe_and_map_checkpoint;
use crate::types::EMBEDDING_DIM;

#[test]
fn test_adapter_resolve_iq3_m_block_gguf() {
    // Internal IQ3_M_BLOCK id (synthetic fixtures) still selects DequantizedIQ3M.
    let mut block = vec![0u8; 111];
    block[0] = 0x00;
    block[1] = 0x3C;
    let payload = block;

    let checkpoint = build_test_gguf(vec![
        zero_gate(),
        (
            "blk.0.attn_q.weight",
            vec![256, 1],
            GGML_TYPE_IQ3_M_BLOCK,
            payload,
        ),
        tokens(),
    ]);

    let path = write_temp_file(&checkpoint, "iq3_m_adapter");
    let mut mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    mapped.set_quantization_for_test("IQ3_M".into());

    let adapter =
        resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap()).unwrap();
    assert_eq!(adapter.synapse_source, SynapseSource::DequantizedIQ3M);
    assert_eq!(
        adapter.tensor_for(SynapseSource::DequantizedIQ3M),
        Some("blk.0.attn_q.weight")
    );
    assert!(adapter.tensor_for(SynapseSource::RoutingF32).is_none());
    assert_eq!(adapter.quantization, "IQ3_M");
}

#[test]
fn test_adapter_resolve_tok_embeddings_fallback() {
    // token_embd.weight is absent; tok_embeddings.weight should be used instead.

    let checkpoint = build_test_gguf(vec![
        zero_gate(),
        iq3_s_attention(),
        (
            "tok_embeddings.weight",
            vec![EMBEDDING_DIM, 32],
            GGML_TYPE_F16,
            vec![0u8; EMBEDDING_DIM * 32 * 2],
        ),
    ]);

    let path = write_temp_file(&checkpoint, "tok-embeddings-fallback");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let adapter =
        resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap()).unwrap();

    assert_eq!(adapter.token_embedding_tensor, "tok_embeddings.weight");
    // blk.0.attn_q.weight is IQ3_S (wire type 21), not the internal
    // GGML_TYPE_IQ3_M_BLOCK sentinel, so it must NOT be claimed by the IQ3_M
    // block-dequant path — doing so would decode IQ3_S bytes with the wrong
    // block layout. Selection falls through to the RoutingF32 fallback.
    assert_eq!(adapter.synapse_source, SynapseSource::RoutingF32);
    assert!(adapter.tensor_for(SynapseSource::DequantizedIQ3M).is_none());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_tok_embeddings_unsupported_type() {
    // token_embd.weight is absent and tok_embeddings.weight has an unsupported
    // quantization, so adapter resolution should fail early.

    let checkpoint = build_test_gguf(vec![
        zero_gate(),
        iq3_s_attention(),
        (
            "tok_embeddings.weight",
            vec![EMBEDDING_DIM, 32],
            GGML_TYPE_IQ3_S,
            vec![0u8; 16],
        ),
    ]);

    let path = write_temp_file(&checkpoint, "tok-embeddings-unsupported");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::UnsupportedFormat(msg)) if msg.contains("tok_embeddings.weight")
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_token_embedding_invalid_rank() {
    let checkpoint = build_test_gguf(vec![
        zero_gate(),
        iq3_s_attention(),
        (
            "token_embd.weight",
            vec![EMBEDDING_DIM],
            GGML_TYPE_F16,
            vec![0u8; EMBEDDING_DIM * 2],
        ),
    ]);

    let path = write_temp_file(&checkpoint, "token-embedding-invalid-rank");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::UnsupportedFormat(msg)) if msg.contains("token_embd.weight")
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_token_embedding_mismatched_width() {
    let checkpoint = build_test_gguf(vec![
        zero_gate(),
        iq3_s_attention(),
        (
            "token_embd.weight",
            vec![EMBEDDING_DIM / 2, 32],
            GGML_TYPE_F16,
            vec![0u8; EMBEDDING_DIM / 2 * 32 * 2],
        ),
    ]);

    let path = write_temp_file(&checkpoint, "token-embedding-mismatched-width");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::UnsupportedFormat(msg)) if msg.contains("token_embd.weight")
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_token_embedding_zero_vocab() {
    let checkpoint = build_test_gguf(vec![
        zero_gate(),
        iq3_s_attention(),
        (
            "token_embd.weight",
            vec![EMBEDDING_DIM, 0],
            GGML_TYPE_F16,
            vec![0u8; 0],
        ),
    ]);

    let path = write_temp_file(&checkpoint, "token-embedding-zero-vocab");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::UnsupportedFormat(msg)) if msg.contains("token_embd.weight")
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_token_embedding_q8_0_misaligned_width() {
    // A Q8_0 token embedding whose row width is not divisible by the 32-element
    // block size should fail adapter resolution early.
    let hidden_size = 2064usize;
    let vocab_size = 32usize;

    let checkpoint = build_test_gguf(vec![
        zero_gate(),
        iq3_s_attention(),
        (
            "token_embd.weight",
            vec![hidden_size, vocab_size],
            GGML_TYPE_Q8_0,
            vec![0u8; hidden_size * vocab_size],
        ),
    ]);

    let path = write_temp_file(&checkpoint, "token-embedding-q8-misaligned");
    let mut mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    mapped.set_numeric_for_test("olmoe.embedding_length", Some(hidden_size as u64));
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::UnsupportedFormat(msg)) if msg.contains("token_embd.weight")
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_does_not_treat_wire_type_31_as_iq3_m() {
    // GGUF wire type 31 is Q4_0_4_4 — must fall through (usually routing-f32),
    // never DequantizedIQ3M (Codex).
    let checkpoint = build_test_gguf(vec![
        zero_gate(),
        (
            "blk.0.attn_q.weight",
            vec![256, 1],
            GGML_TYPE_Q4_0_4_4,
            vec![0u8; 256],
        ),
        tokens(),
    ]);

    let path = write_temp_file(&checkpoint, "type31_not_iq3m");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let adapter =
        resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap()).unwrap();
    assert_ne!(adapter.synapse_source, SynapseSource::DequantizedIQ3M);
    assert!(adapter.tensor_for(SynapseSource::DequantizedIQ3M).is_none());
    assert_eq!(adapter.synapse_source, SynapseSource::RoutingF32);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_token_embedding_missing() {
    let checkpoint = build_test_gguf(vec![zero_gate(), iq3_s_attention()]);

    let path = write_temp_file(&checkpoint, "token-embedding-missing");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::MissingTensor { name, .. }) if name == "token_embd.weight"
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_routing_missing() {
    let checkpoint = build_test_gguf(vec![iq3_s_attention(), tokens()]);

    let path = write_temp_file(&checkpoint, "routing-missing");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::MissingTensor { name, .. }) if name == "ffn_gate_inp.weight"
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_routing_wrong_type() {
    let gate_payload = build_q8_0_payload(EMBEDDING_DIM, 64);

    let checkpoint = build_test_gguf(vec![
        (
            "blk.0.ffn_gate_inp.weight",
            vec![EMBEDDING_DIM, 64],
            GGML_TYPE_Q8_0,
            gate_payload,
        ),
        iq3_s_attention(),
        tokens(),
    ]);

    let path = write_temp_file(&checkpoint, "routing-wrong-type");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::UnsupportedFormat(msg)) if msg.contains("must be rank-2 F32")
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_routing_insufficient_experts() {
    let gate_payload = vec![0u8; EMBEDDING_DIM * size_of::<f32>()];

    let checkpoint = build_test_gguf(vec![
        (
            "blk.0.ffn_gate_inp.weight",
            vec![EMBEDDING_DIM, 1],
            GGML_TYPE_F32,
            gate_payload,
        ),
        iq3_s_attention(),
        tokens(),
    ]);

    let path = write_temp_file(&checkpoint, "routing-insufficient-experts");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::UnsupportedFormat(msg)) if msg.contains("only exposes 1 experts")
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_routing_invalid_orientation() {
    // Routing tensor has enough experts but neither dimension equals hidden_size.
    let gate_payload = vec![0u8; 64 * 128 * size_of::<f32>()];

    let checkpoint = build_test_gguf(vec![
        (
            "blk.0.ffn_gate_inp.weight",
            vec![64, 128],
            GGML_TYPE_F32,
            gate_payload,
        ),
        iq3_s_attention(),
        tokens(),
    ]);

    let path = write_temp_file(&checkpoint, "routing-invalid-orientation");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::UnsupportedFormat(msg)) if msg.contains("unsupported orientation")
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_quantized_synapse_rank_not_two() {
    // attn_q is rank-1, so select_quantized_synapse should return None early.
    let attn_q_payload = build_q8_0_payload(EMBEDDING_DIM, 1);

    let checkpoint = build_test_gguf(vec![
        zero_gate(),
        (
            "blk.0.attn_q.weight",
            vec![EMBEDDING_DIM],
            GGML_TYPE_Q8_0,
            attn_q_payload,
        ),
        tokens(),
    ]);

    let path = write_temp_file(&checkpoint, "quantized-rank-not-two");
    let mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    let adapter =
        resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap()).unwrap();

    assert_eq!(adapter.synapse_source, SynapseSource::RoutingF32);
    assert_eq!(
        adapter.tensor_for(SynapseSource::RoutingF32),
        Some("blk.0.ffn_gate_inp.weight")
    );
    let _ = std::fs::remove_file(&path);
}

fn assert_topology_key_required(key: &str, fixture_name: &str, expected_fragment: &str) {
    let checkpoint = build_test_gguf(vec![zero_gate(), iq3_s_attention(), tokens()]);
    let path = write_temp_file(&checkpoint, fixture_name);
    let mut mapped = probe_and_map_checkpoint(path.to_str().unwrap()).unwrap();
    mapped.set_numeric_for_test(key, None);

    let result = resolve_adapter(mapped.metadata(), &mapped, None, path.to_str().unwrap());

    assert!(matches!(
        result,
        Err(HybridError::UnsupportedFormat(msg)) if msg.contains(expected_fragment)
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_adapter_resolve_gguf_topology_missing_embedding_length() {
    assert_topology_key_required(
        "olmoe.embedding_length",
        "topology-missing-embedding-length",
        "embedding_length",
    );
}

#[test]
fn test_adapter_resolve_gguf_topology_missing_block_count() {
    assert_topology_key_required(
        "olmoe.block_count",
        "topology-missing-block-count",
        "block_count",
    );
}

#[test]
fn test_adapter_resolve_gguf_topology_missing_expert_count() {
    assert_topology_key_required(
        "olmoe.expert_count",
        "topology-missing-expert-count",
        "expert_count",
    );
}
