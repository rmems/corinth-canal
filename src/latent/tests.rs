// SPDX-License-Identifier: Apache-2.0 OR MIT
use super::*;

fn sample_activity(hidden_spike_count: usize, mean_potential: f32) -> FunnelActivity {
    FunnelActivity {
        ternary_events: [1, 0, -1, 1],
        input_spike_train: vec![vec![0, 1]; 4],
        spike_train: vec![vec![0; hidden_spike_count]; 4],
        potentials: vec![mean_potential; FUNNEL_HIDDEN_NEURONS],
        iz_potentials: vec![0.0; 5],
    }
}

fn sample_output(expert_weights: Vec<f32>) -> ModelOutput {
    ModelOutput {
        spike_train: vec![vec![0, 1]; 4],
        firing_rates: vec![0.5; FUNNEL_HIDDEN_NEURONS],
        membrane_potentials: vec![0.25; FUNNEL_HIDDEN_NEURONS],
        embedding: vec![0.0; 2048],
        expert_weights: Some(expert_weights),
        selected_experts: Some(vec![0]),
        reasoning: None,
    }
}

#[test]
fn calibrator_emits_expected_latent_fields() {
    let mut calibrator = SnnLatentCalibrator::new();
    let snap_a = TelemetrySnapshot {
        timestamp_ms: 1_000,
        gpu_temp_c: 60.0,
        gpu_power_w: 250.0,
        cpu_tctl_c: 70.0,
        cpu_package_power_w: 120.0,
    };
    let snap_b = TelemetrySnapshot {
        timestamp_ms: 1_100,
        ..snap_a.clone()
    };
    let output = sample_output(vec![0.7, 0.2, 0.1]);

    let first = calibrator
        .observe(&snap_a, &sample_activity(0, 0.20), &output)
        .unwrap();
    let second = calibrator
        .observe(&snap_b, &sample_activity(8, 0.35), &output)
        .unwrap();

    assert_eq!(first.timestamp_ms, 1_000);
    assert_eq!(first.saaq_delta_q_prev, 0.0);
    assert!(first.routing_entropy > 0.0);
    assert!(second.avg_pop_firing_rate_hz > 0.0);
    assert!(second.membrane_dv_dt > 0.0);
    assert!((second.saaq_delta_q_prev - first.saaq_delta_q_target).abs() < 1e-6);
}

#[test]
fn exporter_writes_expected_header_and_row_count() {
    let path = std::env::temp_dir().join(format!(
        "corinth_canal_latent_{}.csv",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));

    let mut exporter = SnnLatentCsvExporter::create(&path).unwrap();
    exporter
        .write_row(&SnnLatentSnapshot {
            timestamp_ms: 42,
            avg_pop_firing_rate_hz: 1.0,
            membrane_dv_dt: -0.5,
            routing_entropy: 0.7,
            saaq_delta_q_prev: 0.1,
            saaq_delta_q_target: 0.2,
            gpu_temp_c: 60.0,
            gpu_power_w: 250.0,
            cpu_tctl_c: 70.0,
            cpu_package_power_w: 120.0,
            ..Default::default()
        })
        .unwrap();
    exporter.flush().unwrap();

    let contents = std::fs::read_to_string(&path).unwrap();
    let mut lines = contents.lines();
    assert_eq!(
        lines.next().unwrap(),
        "timestamp_ms,avg_pop_firing_rate_hz,membrane_dv_dt,routing_entropy,saaq_delta_q_prev,saaq_delta_q_target,gpu_temp_c,gpu_power_w,cpu_tctl_c,cpu_package_power_w,saaq_delta_q_legacy_prev,saaq_delta_q_legacy_target,saaq_delta_q_v15_prev,saaq_delta_q_v15_target"
    );
    assert!(lines.next().is_some());
    assert!(lines.next().is_none());

    let _ = std::fs::remove_file(path);
}

#[test]
fn saaq_v1_5_uses_sqrt_rate_equation() {
    let mut calibrator = SnnLatentCalibrator::with_update_rule(SaaqUpdateRule::SaaqV1_5SqrtRate);
    let snap_a = TelemetrySnapshot {
        timestamp_ms: 1_000,
        gpu_temp_c: 60.0,
        gpu_power_w: 250.0,
        cpu_tctl_c: 70.0,
        cpu_package_power_w: 120.0,
    };
    let snap_b = TelemetrySnapshot {
        timestamp_ms: 1_100,
        ..snap_a.clone()
    };
    let output = sample_output(vec![0.7, 0.2, 0.1]);

    let first = calibrator
        .observe(&snap_a, &sample_activity(0, 0.20), &output)
        .unwrap();
    let second = calibrator
        .observe(&snap_b, &sample_activity(8, 0.35), &output)
        .unwrap();

    assert_eq!(first.saaq_delta_q_target, 0.0);
    let expected = 0.0573 * second.avg_pop_firing_rate_hz.sqrt() + 0.496 * second.saaq_delta_q_prev;
    assert!((second.saaq_delta_q_target - expected).abs() < 1e-6);
}

#[test]
fn calibrator_update_rule_can_be_changed() {
    let mut calibrator = SnnLatentCalibrator::new();
    assert_eq!(calibrator.update_rule(), SaaqUpdateRule::LegacyV1_0);
    calibrator.set_update_rule(SaaqUpdateRule::SaaqV1_5SqrtRate);
    assert_eq!(calibrator.update_rule(), SaaqUpdateRule::SaaqV1_5SqrtRate);
}

#[test]
fn dual_calibrator_matches_solo_calibrators_bit_for_bit() {
    let mut legacy_solo = SnnLatentCalibrator::with_update_rule(SaaqUpdateRule::LegacyV1_0);
    let mut v15_solo = SnnLatentCalibrator::with_update_rule(SaaqUpdateRule::SaaqV1_5SqrtRate);
    let mut dual = SnnDualLatentCalibrator::new(SaaqUpdateRule::SaaqV1_5SqrtRate);

    let output = sample_output(vec![0.6, 0.3, 0.1]);
    let base = TelemetrySnapshot {
        timestamp_ms: 1_000,
        gpu_temp_c: 62.0,
        gpu_power_w: 245.0,
        cpu_tctl_c: 71.0,
        cpu_package_power_w: 118.0,
    };

    for step in 0..6 {
        let snap = TelemetrySnapshot {
            timestamp_ms: 1_000 + step as u64 * 50,
            ..base.clone()
        };
        let activity = sample_activity((step * 2) as usize, 0.15 + 0.05 * step as f32);

        let legacy = legacy_solo.observe(&snap, &activity, &output).unwrap();
        let v15 = v15_solo.observe(&snap, &activity, &output).unwrap();
        let merged = dual.observe(&snap, &activity, &output).unwrap();

        assert_eq!(merged.saaq_delta_q_legacy_prev, legacy.saaq_delta_q_prev);
        assert_eq!(
            merged.saaq_delta_q_legacy_target,
            legacy.saaq_delta_q_target
        );
        assert_eq!(merged.saaq_delta_q_v15_prev, v15.saaq_delta_q_prev);
        assert_eq!(merged.saaq_delta_q_v15_target, v15.saaq_delta_q_target);
        // Primary rule is v1.5, so legacy compatibility columns should
        // track the v15 trajectory.
        assert_eq!(merged.saaq_delta_q_prev, v15.saaq_delta_q_prev);
        assert_eq!(merged.saaq_delta_q_target, v15.saaq_delta_q_target);
        // Shared feature columns are rule-independent.
        assert_eq!(merged.avg_pop_firing_rate_hz, legacy.avg_pop_firing_rate_hz);
        assert_eq!(merged.avg_pop_firing_rate_hz, v15.avg_pop_firing_rate_hz);
        assert_eq!(merged.routing_entropy, legacy.routing_entropy);
    }
}

#[test]
fn dual_calibrator_primary_rule_legacy_fills_legacy_columns() {
    let mut dual = SnnDualLatentCalibrator::new(SaaqUpdateRule::LegacyV1_0);
    let output = sample_output(vec![0.5, 0.3, 0.2]);
    let snap = TelemetrySnapshot {
        timestamp_ms: 2_000,
        gpu_temp_c: 65.0,
        gpu_power_w: 240.0,
        cpu_tctl_c: 70.0,
        cpu_package_power_w: 120.0,
    };
    let merged = dual
        .observe(&snap, &sample_activity(4, 0.25), &output)
        .unwrap();
    // Legacy primary -> saaq_delta_q_{prev,target} should equal the
    // *_legacy_* fields, not the *_v15_* fields.
    assert_eq!(merged.saaq_delta_q_prev, merged.saaq_delta_q_legacy_prev);
    assert_eq!(
        merged.saaq_delta_q_target,
        merged.saaq_delta_q_legacy_target
    );
}

#[test]
fn saaq_tau_mapping_hits_anchors_and_is_monotone() {
    // Anchor table passes through exactly.
    for &(s, tau) in SAAQ_TAU_ANCHORS {
        assert!(
            (saaq_delta_q_to_gif_threshold(s) - tau).abs() < 1e-6,
            "anchor {s} -> {tau}"
        );
    }
    // Monotone non-decreasing over the domain.
    let mut prev = saaq_delta_q_to_gif_threshold(-0.5);
    for i in 0..=100 {
        let s = -0.5 + i as f32 * 0.02;
        let t = saaq_delta_q_to_gif_threshold(s);
        assert!(t >= prev, "monotone violated at s={s}: {prev} -> {t}");
        assert!((SAAQ_TAU_RANGE.0..=SAAQ_TAU_RANGE.1).contains(&t));
        prev = t;
    }
    // Out-of-domain input clamps to the anchor extremes.
    assert_eq!(saaq_delta_q_to_gif_threshold(-1.0), SAAQ_TAU_RANGE.0);
    assert_eq!(saaq_delta_q_to_gif_threshold(1.5), SAAQ_TAU_RANGE.1);
    // Non-finite input degrades to the mid-range fallback.
    assert_eq!(saaq_delta_q_to_gif_threshold(f32::NAN), SAAQ_TAU_FALLBACK);
    assert_eq!(
        saaq_delta_q_to_gif_threshold(f32::INFINITY),
        SAAQ_TAU_FALLBACK
    );
}

#[test]
fn saaq_tau_map_round_trips_grok_ozempic_schema() {
    let entry = saaq_tau_entry(
        "block_*.slot_00.moe_expert.gate",
        Some("moe_expert".to_string()),
        0.5,
    );
    assert!((entry.gif_threshold - 0.65).abs() < 1e-6);
    let map = SaaqTauMap::new(vec![entry]);
    let json = serde_json::to_string(&map).unwrap();
    let decoded: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded["schema"], "corinth-canal/saaq-tau-map");
    assert_eq!(decoded["version"], 1);
    assert_eq!(
        decoded["entries"][0]["pattern"],
        "block_*.slot_00.moe_expert.gate"
    );
    assert!((decoded["entries"][0]["gif_threshold"].as_f64().unwrap() - 0.65).abs() < 1e-6);

    let path = std::env::temp_dir().join(format!(
        "corinth_canal_saaq_tau_map_{}.json",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    write_saaq_tau_map(&path, &map).unwrap();
    let written: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(written["entries"][0]["tier"], "moe_expert");
    let _ = std::fs::remove_file(path);
}

#[test]
fn exporter_header_includes_dual_saaq_columns() {
    let path = std::env::temp_dir().join(format!(
        "corinth_canal_dual_latent_{}.csv",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut exporter = SnnLatentCsvExporter::create(&path).unwrap();
    exporter.flush().unwrap();
    let contents = std::fs::read_to_string(&path).unwrap();
    let header = contents.lines().next().unwrap();
    for column in [
        "saaq_delta_q_legacy_prev",
        "saaq_delta_q_legacy_target",
        "saaq_delta_q_v15_prev",
        "saaq_delta_q_v15_target",
    ] {
        assert!(header.contains(column), "missing column: {column}");
    }
    let _ = std::fs::remove_file(path);
}
