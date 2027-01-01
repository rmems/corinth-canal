// SPDX-License-Identifier: Apache-2.0 OR MIT
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{HybridError, Result};

// ---------------------------------------------------------------------------
// SAAQ -> gif_threshold control mapping (`saaq-tau-map` export)
//
// `saaq_delta_q_target` is currently telemetry-only. The pieces below close the
// loop: they interpret the SAAQ target as a *desired sparsity fraction* and map
// it to a `gif_threshold` multiplier via the empirical τ->sparsity anchors
// measured on Grok-1 embedding weights
// (`grok-ozempic/reports/grok-1-tau-sweep/results.md`; for near-Gaussian
// tensors `zeros(τ) ~= erf(τ/sqrt(2))`):
//
//   sparsity:   0.25   0.50   0.75   0.90   0.95
//   gif_threshold: 0.31 0.65  1.12   1.63   1.97
//
// The mapping is piecewise-linear through those anchors, monotone in its
// input, and clamped into `SAAQ_TAU_RANGE` so a pathological target can never
// ask the quantizer for an invalid or degenerate τ. grok-ozempic consumes the
// emitted JSON as the `corinth-canal/saaq-tau-map` schema (version 1) through
// `precision::resolve_threshold` — this file only ever *proposes* τ values;
// grok-ozempic's manifest precedence still decides what is applied.
// ---------------------------------------------------------------------------

/// Empirical (target sparsity, gif_threshold) anchor pairs used by
/// [`saaq_delta_q_to_gif_threshold`]. Sorted by sparsity.
pub const SAAQ_TAU_ANCHORS: &[(f32, f32)] = &[
    (0.0, 0.05),
    (0.25, 0.31),
    (0.50, 0.65),
    (0.75, 1.12),
    (0.90, 1.63),
    (0.95, 1.97),
];

/// Inclusive `[min, max]` `gif_threshold` range the SAAQ mapping is allowed to
/// emit. Bounds are the anchor extremes: below 0.05 the gate barely fires,
/// above 1.97 sparsity already exceeds 95% on the measured distribution.
pub const SAAQ_TAU_RANGE: (f32, f32) = (0.05, 1.97);

/// Fallback τ used when `saaq_delta_q_target` is non-finite (NaN from a
/// broken telemetry tick, etc.). Chosen as the 50%-sparsity anchor so a
/// degraded signal degrades to mid-range sparsity rather than an extreme.
pub const SAAQ_TAU_FALLBACK: f32 = 0.65;

/// Map a `saaq_delta_q_target` value to a `gif_threshold` multiplier.
///
/// `delta_q` is interpreted as a desired sparsity fraction (0 = keep almost
/// everything, ~0.95 = keep only the top ~5% of weights by magnitude); it is
/// clamped to the anchor domain before interpolating. The result is monotone
/// non-decreasing in `delta_q` and always within [`SAAQ_TAU_RANGE`]; non-finite
/// input yields [`SAAQ_TAU_FALLBACK`].
pub fn saaq_delta_q_to_gif_threshold(delta_q: f32) -> f32 {
    if !delta_q.is_finite() {
        return SAAQ_TAU_FALLBACK;
    }
    let (s_min, s_max) = (
        SAAQ_TAU_ANCHORS[0].0,
        SAAQ_TAU_ANCHORS[SAAQ_TAU_ANCHORS.len() - 1].0,
    );
    let s = delta_q.clamp(s_min, s_max);
    // Locate the anchor interval containing s. The table is tiny, so a linear
    // scan is the clearest correct implementation.
    let hi = SAAQ_TAU_ANCHORS
        .iter()
        .position(|(anchor_s, _)| s <= *anchor_s)
        .unwrap_or(SAAQ_TAU_ANCHORS.len() - 1)
        .max(1);
    let (s0, t0) = SAAQ_TAU_ANCHORS[hi - 1];
    let (s1, t1) = SAAQ_TAU_ANCHORS[hi];
    let frac = if s1 > s0 { (s - s0) / (s1 - s0) } else { 0.0 };
    (t0 + frac * (t1 - t0)).clamp(SAAQ_TAU_RANGE.0, SAAQ_TAU_RANGE.1)
}

/// One `entries[]` element of a `saaq-tau-map` JSON file.
///
/// `pattern` uses grok-ozempic's segment-anchored glob vocabulary (the same
/// one as manifest `ternary_candidates[].name`); first match wins there.
/// `tier` / `saaq_delta_q_target` are provenance only — only `pattern` and
/// `gif_threshold` are load-bearing on the consumer side.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SaaqTauMapEntry {
    pub pattern: String,
    pub gif_threshold: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saaq_delta_q_target: Option<f32>,
}

/// A `corinth-canal/saaq-tau-map` (version 1) document: the per-tensor/tier τ
/// source grok-ozempic loads via `--saaq-tau-map`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SaaqTauMap {
    pub schema: String,
    pub version: u32,
    pub entries: Vec<SaaqTauMapEntry>,
}

impl SaaqTauMap {
    /// Build a map with the canonical schema tag and version.
    pub fn new(entries: Vec<SaaqTauMapEntry>) -> Self {
        Self {
            schema: "corinth-canal/saaq-tau-map".to_string(),
            version: 1,
            entries,
        }
    }
}

/// Build a single τ-map entry from a SAAQ target, applying
/// [`saaq_delta_q_to_gif_threshold`] for the τ value.
pub fn saaq_tau_entry(
    pattern: impl Into<String>,
    tier: Option<String>,
    saaq_delta_q_target: f32,
) -> SaaqTauMapEntry {
    SaaqTauMapEntry {
        pattern: pattern.into(),
        gif_threshold: saaq_delta_q_to_gif_threshold(saaq_delta_q_target),
        tier,
        saaq_delta_q_target: Some(saaq_delta_q_target),
    }
}

/// Serialize a [`SaaqTauMap`] to `path` as pretty JSON.
pub fn write_saaq_tau_map<P: AsRef<Path>>(path: P, map: &SaaqTauMap) -> Result<()> {
    let file = File::create(path)?;
    serde_json::to_writer_pretty(BufWriter::new(file), map)
        .map_err(|e| HybridError::InvalidConfig(format!("saaq-tau-map serialize failed: {e}")))?;
    Ok(())
}
