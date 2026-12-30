// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Hugging Face `config.json` parsing for Safetensors MoE adapter resolution.

use serde::de::Deserializer;
use serde::de::{self, SeqAccess, Visitor};

/// Nested language-model config used by multimodal HF packages (Gemma4,
/// Cohere2Vision, Llama4, …) where MoE fields live under `text_config`.
#[derive(Debug, serde::Deserialize)]
struct HfTextConfig {
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    /// Skywork stores this as a single-element array (`[16]`); accept either form.
    #[serde(
        default,
        deserialize_with = "deserialize_optional_usize_scalar_or_singleton_array"
    )]
    num_experts: Option<usize>,
    #[serde(default)]
    num_local_experts: Option<usize>,
    #[serde(default)]
    n_routed_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    /// Gemma4 multimodal packages use `top_k_experts` instead of `num_experts_per_tok`.
    #[serde(default)]
    top_k_experts: Option<usize>,
    /// Step-3.5-Flash-style packs (also accepted under nested configs).
    #[serde(default)]
    moe_num_experts: Option<usize>,
    #[serde(default)]
    moe_top_k: Option<usize>,
    #[serde(default)]
    vocab_size: Option<usize>,
}

#[derive(Debug, serde::Deserialize)]
pub(super) struct HfConfig {
    pub(super) architectures: Vec<String>,
    /// Top-level fields are optional so multimodal configs that only nest
    /// them under `text_config` still parse.
    #[serde(default)]
    hidden_size: Option<usize>,
    #[serde(default)]
    num_hidden_layers: Option<usize>,
    /// Skywork stores this as a single-element array (`[16]`); accept either form.
    #[serde(
        default,
        deserialize_with = "deserialize_optional_usize_scalar_or_singleton_array"
    )]
    num_experts: Option<usize>,
    /// Granite MoE and Llama4 Scout use this instead of `num_experts`.
    #[serde(default)]
    num_local_experts: Option<usize>,
    /// DeepSeek-V3 / Moonlight use this instead of `num_experts`.
    #[serde(default)]
    n_routed_experts: Option<usize>,
    #[serde(default)]
    num_experts_per_tok: Option<usize>,
    /// Gemma4 and some MoE packs use this alias for expert fan-out (top-k).
    #[serde(default)]
    top_k_experts: Option<usize>,
    /// Step-3.5-Flash: `moe_num_experts` / `moe_top_k` instead of num_experts*.
    #[serde(default)]
    moe_num_experts: Option<usize>,
    #[serde(default)]
    moe_top_k: Option<usize>,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    text_config: Option<HfTextConfig>,
}

impl HfConfig {
    pub(super) fn resolved_hidden_size(&self) -> Option<usize> {
        self.hidden_size
            .or_else(|| self.text_config.as_ref().and_then(|t| t.hidden_size))
    }

    pub(super) fn resolved_num_layers(&self) -> Option<usize> {
        self.num_hidden_layers
            .or_else(|| self.text_config.as_ref().and_then(|t| t.num_hidden_layers))
    }

    pub(super) fn resolved_num_experts(&self) -> usize {
        self.num_experts
            .or(self.num_local_experts)
            .or(self.n_routed_experts)
            .or(self.moe_num_experts)
            .or_else(|| self.text_config.as_ref().and_then(|t| t.num_experts))
            .or_else(|| self.text_config.as_ref().and_then(|t| t.num_local_experts))
            .or_else(|| self.text_config.as_ref().and_then(|t| t.n_routed_experts))
            .or_else(|| self.text_config.as_ref().and_then(|t| t.moe_num_experts))
            .unwrap_or(1)
    }

    pub(super) fn resolved_expert_used_count(&self) -> usize {
        self.num_experts_per_tok
            .or(self.top_k_experts)
            .or(self.moe_top_k)
            .or_else(|| {
                self.text_config
                    .as_ref()
                    .and_then(|t| t.num_experts_per_tok)
            })
            .or_else(|| self.text_config.as_ref().and_then(|t| t.top_k_experts))
            .or_else(|| self.text_config.as_ref().and_then(|t| t.moe_top_k))
            .unwrap_or(1)
    }

    pub(super) fn resolved_vocab_size(&self) -> Option<usize> {
        self.vocab_size
            .or_else(|| self.text_config.as_ref().and_then(|t| t.vocab_size))
    }
}

/// Accept `num_experts` as a scalar (`16`) or single-element array (`[16]`).
///
/// Skywork-MoE HF configs ship the latter; multi-element arrays are rejected so
/// heterogeneous layer expert counts stay explicit failures.
fn deserialize_optional_usize_scalar_or_singleton_array<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<usize>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OptUsizeVisitor;

    impl<'de> Visitor<'de> for OptUsizeVisitor {
        type Value = Option<usize>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a non-negative integer or a single-element integer array")
        }

        fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_none<E>(self) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_some<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            deserializer.deserialize_any(OptUsizeVisitor)
        }

        fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            usize::try_from(value)
                .map(Some)
                .map_err(|_| E::custom(format!("num_experts {value} does not fit usize")))
        }

        fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            if value < 0 {
                return Err(E::custom(format!(
                    "num_experts must be non-negative, got {value}"
                )));
            }
            usize::try_from(value)
                .map(Some)
                .map_err(|_| E::custom(format!("num_experts {value} does not fit usize")))
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let first: Option<u64> = seq.next_element()?;
            let second: Option<u64> = seq.next_element()?;
            match (first, second) {
                (None, _) => Ok(None),
                (Some(v), None) => usize::try_from(v)
                    .map(Some)
                    .map_err(|_| de::Error::custom(format!("num_experts {v} does not fit usize"))),
                (Some(_), Some(_)) => Err(de::Error::custom(
                    "num_experts array must contain exactly one element (got more)",
                )),
            }
        }
    }

    deserializer.deserialize_any(OptUsizeVisitor)
}

#[cfg(test)]
mod tests {
    use super::HfConfig;

    #[test]
    fn hf_config_accepts_skywork_singleton_num_experts_array() {
        // Skywork/Skywork-MoE-Base-FP8 ships num_experts as [16], not a scalar.
        let cfg: HfConfig = serde_json::from_str(
            r#"{
                "architectures": ["SkyworkForCausalLM"],
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "vocab_size": 32000,
                "num_experts": [16],
                "num_experts_per_tok": 2
            }"#,
        )
        .expect("Skywork-style config should parse");
        assert_eq!(cfg.resolved_num_experts(), 16);
        assert_eq!(cfg.resolved_expert_used_count(), 2);
    }

    #[test]
    fn hf_config_accepts_scalar_num_experts() {
        let cfg: HfConfig = serde_json::from_str(
            r#"{
                "architectures": ["OlmoeForCausalLM"],
                "hidden_size": 2048,
                "num_hidden_layers": 16,
                "vocab_size": 100278,
                "num_experts": 64,
                "num_experts_per_tok": 8
            }"#,
        )
        .expect("scalar num_experts should parse");
        assert_eq!(cfg.resolved_num_experts(), 64);
        assert_eq!(cfg.resolved_expert_used_count(), 8);
    }

    #[test]
    fn hf_config_rejects_multi_element_num_experts_array() {
        let err = serde_json::from_str::<HfConfig>(
            r#"{
                "architectures": ["SkyworkForCausalLM"],
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "vocab_size": 32000,
                "num_experts": [8, 16]
            }"#,
        )
        .expect_err("multi-element num_experts array must fail");
        assert!(
            err.to_string().contains("exactly one element"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn hf_config_reads_gemma4_top_k_experts_from_text_config() {
        // google/gemma-4-26B-A4B-it: MoE fields under text_config, fan-out as top_k_experts.
        let cfg: HfConfig = serde_json::from_str(
            r#"{
                "architectures": ["Gemma4ForConditionalGeneration"],
                "text_config": {
                    "hidden_size": 3840,
                    "num_hidden_layers": 30,
                    "vocab_size": 262144,
                    "num_experts": 128,
                    "top_k_experts": 8
                }
            }"#,
        )
        .expect("Gemma4 multimodal config should parse");
        assert_eq!(cfg.resolved_num_experts(), 128);
        assert_eq!(cfg.resolved_expert_used_count(), 8);
        assert_eq!(cfg.resolved_hidden_size(), Some(3840));
    }

    #[test]
    fn hf_config_reads_step_moe_num_experts_and_top_k() {
        // stepfun-ai/Step-3.5-Flash: moe_num_experts / moe_top_k (not num_experts*).
        let cfg: HfConfig = serde_json::from_str(
            r#"{
                "architectures": ["Step3p5ForCausalLM"],
                "hidden_size": 2560,
                "num_hidden_layers": 45,
                "vocab_size": 128815,
                "moe_num_experts": 288,
                "moe_top_k": 8
            }"#,
        )
        .expect("Step-3.5-Flash config should parse");
        assert_eq!(cfg.resolved_num_experts(), 288);
        assert_eq!(cfg.resolved_expert_used_count(), 8);
    }
}
