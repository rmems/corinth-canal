// SPDX-License-Identifier: Apache-2.0 OR MIT
use serde::{Deserialize, Serialize};

use crate::error::{HybridError, Result};
use crate::funnel::{FUNNEL_HIDDEN_NEURONS, FunnelActivity};
use crate::types::{ModelOutput, TelemetrySnapshot};

mod csv;
mod tau_map;

pub use csv::SnnLatentCsvExporter;
pub use tau_map::{
    SAAQ_TAU_ANCHORS, SAAQ_TAU_FALLBACK, SAAQ_TAU_RANGE, SaaqTauMap, SaaqTauMapEntry,
    saaq_delta_q_to_gif_threshold, saaq_tau_entry, write_saaq_tau_map,
};

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum SaaqUpdateRule {
    #[default]
    LegacyV1_0,
    SaaqV1_5SqrtRate,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SnnLatentSnapshot {
    pub timestamp_ms: u64,
    /// Hidden spikes summed across all observed steps, divided by population
    /// size and the timestamp-derived interval in seconds. In the calibration
    /// examples the interval is a nominal 1 ms from consecutive tick indices.
    pub avg_pop_firing_rate_hz: f32,
    pub membrane_dv_dt: f32,
    pub routing_entropy: f32,
    /// Legacy SAAQ column carrying whichever rule is designated primary.
    /// Preserved so existing SR.jl scripts that reference this name keep
    /// working after dual-rule emission was added.
    pub saaq_delta_q_prev: f32,
    /// Legacy SAAQ column carrying whichever rule is designated primary.
    pub saaq_delta_q_target: f32,
    pub gpu_temp_c: f32,
    pub gpu_power_w: f32,
    pub cpu_tctl_c: f32,
    pub cpu_package_power_w: f32,
    /// SAAQ 1.0 (`LegacyV1_0`) previous target at this tick. Emitted by
    /// [`SnnDualLatentCalibrator`] so SR.jl can fit candidate laws against
    /// either rule without rerunning the whole sweep.
    pub saaq_delta_q_legacy_prev: f32,
    pub saaq_delta_q_legacy_target: f32,
    /// SAAQ 1.5 (`SaaqV1_5SqrtRate`) previous target at this tick.
    pub saaq_delta_q_v15_prev: f32,
    pub saaq_delta_q_v15_target: f32,
}

#[derive(Debug, Clone, Default)]
pub struct SnnLatentCalibrator {
    prev_timestamp_ms: Option<u64>,
    prev_mean_membrane: Option<f32>,
    prev_delta_q: f32,
    update_rule: SaaqUpdateRule,
}

impl SnnLatentCalibrator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_update_rule(update_rule: SaaqUpdateRule) -> Self {
        Self {
            update_rule,
            ..Self::default()
        }
    }

    pub fn set_update_rule(&mut self, update_rule: SaaqUpdateRule) {
        self.update_rule = update_rule;
    }

    pub fn update_rule(&self) -> SaaqUpdateRule {
        self.update_rule
    }

    pub fn observe(
        &mut self,
        snap: &TelemetrySnapshot,
        activity: &FunnelActivity,
        output: &ModelOutput,
    ) -> Result<SnnLatentSnapshot> {
        let dt_ms = self.window_dt_ms(snap.timestamp_ms);
        let dt_seconds = (dt_ms as f32 / 1000.0).max(1e-3);
        let total_hidden_spikes = activity.spike_train.iter().map(Vec::len).sum::<usize>() as f32;
        let avg_pop_firing_rate_hz =
            total_hidden_spikes / FUNNEL_HIDDEN_NEURONS as f32 / dt_seconds;

        let mean_membrane = mean(&activity.potentials);
        let previous_mean_membrane = self.prev_mean_membrane.unwrap_or(mean_membrane);
        let membrane_dv_dt = (mean_membrane - previous_mean_membrane) / dt_seconds;

        let expert_weights = output.expert_weights.as_deref().ok_or_else(|| {
            HybridError::RouterForward("missing expert_weights in ModelOutput".into())
        })?;
        let routing_entropy = normalized_entropy(expert_weights);

        let saaq_delta_q_prev = self.prev_delta_q;
        let saaq_delta_q_target = match self.update_rule {
            SaaqUpdateRule::LegacyV1_0 => {
                let activity_pressure = (avg_pop_firing_rate_hz / 24.0).clamp(0.0, 1.0);
                let membrane_pressure = (membrane_dv_dt / 12.0).clamp(-1.0, 1.0);
                0.52 * saaq_delta_q_prev
                    + 0.28 * activity_pressure
                    + 0.12 * membrane_pressure
                    + 0.20 * routing_entropy
                    - 0.18
            }
            SaaqUpdateRule::SaaqV1_5SqrtRate => {
                0.0573 * avg_pop_firing_rate_hz.max(0.0).sqrt() + 0.496 * saaq_delta_q_prev
            }
        };

        self.prev_timestamp_ms = Some(snap.timestamp_ms);
        self.prev_mean_membrane = Some(mean_membrane);
        self.prev_delta_q = saaq_delta_q_target;

        // Solo calibrators only populate the legacy `saaq_delta_q_*` columns.
        // The dual-rule fields are left at their defaults (0.0) and filled in
        // by `SnnDualLatentCalibrator::observe` when both rules are run
        // together.
        Ok(SnnLatentSnapshot {
            timestamp_ms: snap.timestamp_ms,
            avg_pop_firing_rate_hz,
            membrane_dv_dt,
            routing_entropy,
            saaq_delta_q_prev,
            saaq_delta_q_target,
            gpu_temp_c: snap.gpu_temp_c,
            gpu_power_w: snap.gpu_power_w,
            cpu_tctl_c: snap.cpu_tctl_c,
            cpu_package_power_w: snap.cpu_package_power_w,
            ..Default::default()
        })
    }

    fn window_dt_ms(&self, timestamp_ms: u64) -> u64 {
        match self.prev_timestamp_ms {
            Some(prev_timestamp_ms) if timestamp_ms > prev_timestamp_ms => {
                timestamp_ms - prev_timestamp_ms
            }
            _ => 1,
        }
    }
}

/// Dual-rule latent calibrator that runs `LegacyV1_0` (SAAQ 1.0) and
/// `SaaqV1_5SqrtRate` (SAAQ 1.5) in parallel over the same `(snap, activity,
/// output)` stream.
///
/// Emits a single [`SnnLatentSnapshot`] per observation with *both* SAAQ
/// trajectories populated. The `primary_rule` selects which of the two rules
/// fills the legacy `saaq_delta_q_{prev,target}` columns so existing
/// SymbolicRegression.jl scripts (which read those names) remain valid.
///
/// Why dual-emit matters: the feature columns fed to SR.jl
/// (`avg_pop_firing_rate_hz`, `membrane_dv_dt`, `routing_entropy`) are
/// computed from activity/routing only and do **not** depend on which SAAQ
/// rule is being evolved. Running two solo calibrators against identical
/// inputs therefore produces paired `(X, y_legacy)` and `(X, y_v15)` data
/// with no run-to-run noise, at the cost of a few extra arithmetic ops.
#[derive(Debug, Clone)]
pub struct SnnDualLatentCalibrator {
    legacy: SnnLatentCalibrator,
    v15: SnnLatentCalibrator,
    primary_rule: SaaqUpdateRule,
}

impl SnnDualLatentCalibrator {
    pub fn new(primary_rule: SaaqUpdateRule) -> Self {
        Self {
            legacy: SnnLatentCalibrator::with_update_rule(SaaqUpdateRule::LegacyV1_0),
            v15: SnnLatentCalibrator::with_update_rule(SaaqUpdateRule::SaaqV1_5SqrtRate),
            primary_rule,
        }
    }

    pub fn primary_rule(&self) -> SaaqUpdateRule {
        self.primary_rule
    }

    /// Observe one tick against both rules and return a merged snapshot.
    ///
    /// The returned snapshot has:
    /// - `saaq_delta_q_{legacy,v15}_{prev,target}` populated from each rule,
    /// - `saaq_delta_q_{prev,target}` populated from the rule returned by
    ///   [`primary_rule`](Self::primary_rule),
    /// - all other fields taken from the legacy calibrator (identical across
    ///   rules by construction, since they are computed from activity alone).
    pub fn observe(
        &mut self,
        snap: &TelemetrySnapshot,
        activity: &FunnelActivity,
        output: &ModelOutput,
    ) -> Result<SnnLatentSnapshot> {
        let legacy_snapshot = self.legacy.observe(snap, activity, output)?;
        let v15_snapshot = self.v15.observe(snap, activity, output)?;

        let (primary_prev, primary_target) = match self.primary_rule {
            SaaqUpdateRule::LegacyV1_0 => (
                legacy_snapshot.saaq_delta_q_prev,
                legacy_snapshot.saaq_delta_q_target,
            ),
            SaaqUpdateRule::SaaqV1_5SqrtRate => (
                v15_snapshot.saaq_delta_q_prev,
                v15_snapshot.saaq_delta_q_target,
            ),
        };

        Ok(SnnLatentSnapshot {
            timestamp_ms: legacy_snapshot.timestamp_ms,
            avg_pop_firing_rate_hz: legacy_snapshot.avg_pop_firing_rate_hz,
            membrane_dv_dt: legacy_snapshot.membrane_dv_dt,
            routing_entropy: legacy_snapshot.routing_entropy,
            saaq_delta_q_prev: primary_prev,
            saaq_delta_q_target: primary_target,
            gpu_temp_c: legacy_snapshot.gpu_temp_c,
            gpu_power_w: legacy_snapshot.gpu_power_w,
            cpu_tctl_c: legacy_snapshot.cpu_tctl_c,
            cpu_package_power_w: legacy_snapshot.cpu_package_power_w,
            saaq_delta_q_legacy_prev: legacy_snapshot.saaq_delta_q_prev,
            saaq_delta_q_legacy_target: legacy_snapshot.saaq_delta_q_target,
            saaq_delta_q_v15_prev: v15_snapshot.saaq_delta_q_prev,
            saaq_delta_q_v15_target: v15_snapshot.saaq_delta_q_target,
        })
    }
}

fn mean(values: &[f32]) -> f32 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
}

fn normalized_entropy(weights: &[f32]) -> f32 {
    if weights.len() <= 1 {
        return 0.0;
    }

    let entropy = weights
        .iter()
        .copied()
        .filter(|weight| weight.is_finite() && *weight > 0.0)
        .map(|weight| -weight * weight.ln())
        .sum::<f32>();
    let max_entropy = (weights.len() as f32).ln();

    if max_entropy > 0.0 {
        (entropy / max_entropy).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests;
