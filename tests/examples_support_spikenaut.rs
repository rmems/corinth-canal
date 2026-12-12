// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Integration harness for `examples/support/spikenaut/`.
//!
//! Example targets do not run unit-test harnesses, so this `#[path]` include
//! is what makes the ingest/mapping tests execute under
//! `cargo test --no-default-features`.

#[path = "../examples/support/spikenaut/mod.rs"]
mod spikenaut;
#[path = "../examples/support/telemetry_csv.rs"]
mod telemetry_csv;

use std::path::{Path, PathBuf};

use spikenaut::{
    SPIKENAUT_CSV_HEADER, SpikenautDomain, ingest_jsonl, run_dual_saaq_cpu_smoke,
    write_canonical_csv,
};
use telemetry_csv::{TELEMETRY_CSV_HEADER, load_csv_telemetry_rows};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spikenaut")
        .join(name)
}

fn scratch_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("CARGO_TARGET_TMPDIR") {
        return PathBuf::from(dir);
    }
    let dir = PathBuf::from("target").join("tmp-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn unique_scratch(prefix: &str) -> PathBuf {
    scratch_dir().join(format!(
        "{prefix}_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

#[test]
fn ingest_header_matches_canonical_loader() {
    assert_eq!(SPIKENAUT_CSV_HEADER, TELEMETRY_CSV_HEADER);
}

#[test]
fn ingest_gpu_fixture_drops_null_power_and_stamps_row_index() {
    let ingested = ingest_jsonl(&fixture("gpu_sample.jsonl"), None, None).unwrap();
    assert_eq!(ingested.domain, SpikenautDomain::Gpu);
    assert_eq!(ingested.rows.len(), 4, "null power_w row must be dropped");
    assert_eq!(ingested.skipped_unmapped, 1);
    assert_eq!(ingested.skipped_malformed, 0);
    assert_eq!(ingested.rows[0].timestamp_ms, 12159);
    assert_eq!(ingested.rows[3].timestamp_ms, 58270);
    assert!((ingested.rows[2].gpu_temp_c - 44.0).abs() < 1e-4);
}

#[test]
fn ingest_gpu_csv_round_trips_through_canonical_loader() {
    let ingested = ingest_jsonl(&fixture("gpu_sample.jsonl"), None, None).unwrap();
    let csv_path = unique_scratch("spikenaut_gpu").with_extension("csv");
    write_canonical_csv(&csv_path, &ingested.rows).unwrap();
    let header = std::fs::read_to_string(&csv_path)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_owned();
    assert_eq!(header, TELEMETRY_CSV_HEADER);
    let reloaded = load_csv_telemetry_rows(&csv_path).unwrap();
    assert_eq!(reloaded.len(), ingested.rows.len());
    assert_eq!(reloaded[0].timestamp_ms, ingested.rows[0].timestamp_ms);
    assert!((reloaded[2].gpu_power_w - ingested.rows[2].gpu_power_w).abs() < 1e-4);
    let _ = std::fs::remove_file(csv_path);
}

#[test]
fn ingest_mining_hft_qubic_domains() {
    let mining = ingest_jsonl(&fixture("mining_sample.jsonl"), None, None).unwrap();
    assert_eq!(mining.domain, SpikenautDomain::Mining);
    assert_eq!(mining.rows.len(), 4);
    assert_eq!(mining.rows[2].timestamp_ms, 1_773_921_536_380);

    let hft = ingest_jsonl(&fixture("hft_sample.jsonl"), None, None).unwrap();
    assert_eq!(hft.domain, SpikenautDomain::Hft);
    assert_eq!(hft.rows.len(), 4);
    assert!(hft.rows[0].gpu_temp_c > 400.0);

    let qubic = ingest_jsonl(&fixture("qubic_sample.jsonl"), None, None).unwrap();
    assert_eq!(qubic.domain, SpikenautDomain::Qubic);
    assert_eq!(qubic.rows.len(), 4);
    // Independent signals only: first row tick_trace≈0.0076, tick_rate=0.5333.
    // `gpu_temp_c_derived=75` / `power_w_derived=400` must not be copied through.
    assert!((qubic.rows[0].gpu_temp_c - 0.762634).abs() < 1e-3);
    assert!((qubic.rows[0].gpu_power_w - 213.32).abs() < 1e-2);
    assert!((qubic.rows[0].gpu_temp_c - 75.0).abs() > 1.0);
}

#[test]
fn ingest_auto_detects_state_cpu_util_fallback() {
    let path = unique_scratch("spikenaut_state_fallback").with_extension("jsonl");
    std::fs::write(
        &path,
        "{\"ts_utc\":1773921536380999999,\"gpu_temp_c\":45.0,\"power_w\":120.0,\"cpu_temp_c\":72.0,\"cpu_util_pct\":38.0}\n",
    )
    .unwrap();
    let ingested = ingest_jsonl(&path, None, None).unwrap();
    assert_eq!(ingested.domain, SpikenautDomain::State);
    assert_eq!(ingested.rows.len(), 1);
    assert_eq!(ingested.rows[0].timestamp_ms, 1_773_921_536_380);
    assert_eq!(ingested.rows[0].cpu_tctl_c, 72.0);
    assert_eq!(ingested.rows[0].cpu_package_power_w, 38.0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn ingest_state_ts_utc_uses_nanoseconds_even_for_small_values() {
    let path = unique_scratch("spikenaut_state_small_ns").with_extension("jsonl");
    std::fs::write(
        &path,
        "{\"ts_utc\":1000000000,\"gpu_temp_c\":45.0,\"power_w\":120.0,\"cpu_temp_c\":72.0,\"board_power_w\":95.0}\n",
    )
    .unwrap();
    let ingested = ingest_jsonl(&path, None, None).unwrap();
    assert_eq!(ingested.domain, SpikenautDomain::State);
    assert_eq!(ingested.rows[0].timestamp_ms, 1_000);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn ingest_auto_detects_state_vram_fallbacks() {
    let path = unique_scratch("spikenaut_state_vram").with_extension("jsonl");
    std::fs::write(
        &path,
        concat!(
            "{\"ts_utc\":1773921536380999999,\"gpu_temp_c\":45.0,\"power_w\":120.0,\"vram_temp_c\":72.0,\"board_power_w\":95.0}\n",
            "{\"ts_utc\":1773921536381000000,\"gpu_temp_c\":46.0,\"power_w\":121.0,\"vram_temp_c\":73.0,\"cpu_util_pct\":39.0}\n",
        ),
    )
    .unwrap();
    let ingested = ingest_jsonl(&path, None, None).unwrap();
    assert_eq!(ingested.domain, SpikenautDomain::State);
    assert_eq!(ingested.rows.len(), 2);
    assert_eq!(ingested.rows[0].cpu_tctl_c, 72.0);
    assert_eq!(ingested.rows[0].cpu_package_power_w, 95.0);
    assert_eq!(ingested.rows[1].cpu_tctl_c, 73.0);
    assert_eq!(ingested.rows[1].cpu_package_power_w, 39.0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn ingest_auto_detects_gpu_with_utilization_metric() {
    let path = unique_scratch("spikenaut_gpu_util").with_extension("jsonl");
    std::fs::write(
        &path,
        "{\"gpu_temp_c\":45.0,\"power_w\":120.0,\"vram_temp_c\":72.0,\"mem_util_pct\":39.0,\"gpu_util_pct\":85.0}\n",
    )
    .unwrap();
    let ingested = ingest_jsonl(&path, None, None).unwrap();
    assert_eq!(ingested.domain, SpikenautDomain::Gpu);
    assert_eq!(ingested.rows.len(), 1);
    assert_eq!(ingested.rows[0].cpu_tctl_c, 72.0);
    assert_eq!(ingested.rows[0].cpu_package_power_w, 39.0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn ingest_gpu_with_null_state_field_stays_gpu() {
    let path = unique_scratch("spikenaut_gpu_null_state").with_extension("jsonl");
    std::fs::write(
        &path,
        "{\"gpu_temp_c\":45.0,\"power_w\":120.0,\"vram_temp_c\":72.0,\"mem_util_pct\":39.0,\"cpu_util_pct\":null}\n",
    )
    .unwrap();
    let ingested = ingest_jsonl(&path, None, None).unwrap();
    assert_eq!(ingested.domain, SpikenautDomain::Gpu);
    assert_eq!(ingested.rows.len(), 1);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn ingest_auto_detects_qubic_without_unused_tick_identifier() {
    let path = unique_scratch("spikenaut_qubic_no_tick").with_extension("jsonl");
    std::fs::write(
        &path,
        "{\"timestamp\":\"2026-03-19T12:00:00Z\",\"tick_rate\":0.25,\"qubic_tick_trace\":0.5}\n",
    )
    .unwrap();
    let ingested = ingest_jsonl(&path, None, None).unwrap();
    assert_eq!(ingested.domain, SpikenautDomain::Qubic);
    assert_eq!(ingested.rows.len(), 1);
    assert_eq!(ingested.rows[0].gpu_temp_c, 50.0);
    assert_eq!(ingested.rows[0].gpu_power_w, 100.0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn dual_saaq_cpu_smoke_writes_manifest_and_both_rule_columns() {
    let ingested = ingest_jsonl(
        &fixture("gpu_sample.jsonl"),
        Some(SpikenautDomain::Gpu),
        None,
    )
    .unwrap();
    let run_dir = unique_scratch("spikenaut_smoke");
    let csv_path = run_dir.join("spikenaut_gpu.csv");
    std::fs::create_dir_all(&run_dir).unwrap();
    write_canonical_csv(&csv_path, &ingested.rows).unwrap();

    let output_root = scratch_dir();
    let manifest = run_dual_saaq_cpu_smoke(
        &ingested.rows,
        &run_dir,
        ingested.domain,
        Some(&csv_path),
        &output_root,
    )
    .unwrap();
    assert_smoke_manifest(&manifest, &output_root);
    assert_dual_saaq_latent(&run_dir, 4);
    let tick_text = std::fs::read_to_string(run_dir.join("tick_telemetry.txt")).unwrap();
    let ticks: Vec<u64> = tick_text
        .lines()
        .skip(1)
        .map(|line| line.split(',').next().unwrap().parse().unwrap())
        .collect();
    let timestamps: Vec<u64> = tick_text
        .lines()
        .skip(1)
        .map(|line| line.split(',').nth(1).unwrap().parse().unwrap())
        .collect();
    assert_eq!(ticks, [1, 2, 3, 4]);
    assert_eq!(timestamps, [1, 2, 3, 4]);
    let _ = std::fs::remove_dir_all(run_dir);
}

#[test]
fn failed_smoke_replacement_clears_completed_metadata() {
    let ingested = ingest_jsonl(&fixture("gpu_sample.jsonl"), None, None).unwrap();
    let run_dir = unique_scratch("spikenaut_failed_replace");
    std::fs::create_dir_all(run_dir.join("tick_telemetry.txt")).unwrap();
    std::fs::write(
        run_dir.join("run_manifest.json"),
        r#"{"validation_status":"completed"}"#,
    )
    .unwrap();
    std::fs::write(
        run_dir.join("summary.json"),
        r#"{"validation_status":"completed"}"#,
    )
    .unwrap();

    assert!(
        run_dual_saaq_cpu_smoke(
            &ingested.rows,
            &run_dir,
            ingested.domain,
            None,
            &scratch_dir(),
        )
        .is_err()
    );
    assert!(!run_dir.join("run_manifest.json").exists());
    assert!(!run_dir.join("summary.json").exists());
    std::fs::remove_dir_all(run_dir).unwrap();
}

#[cfg(unix)]
#[test]
fn failed_smoke_artifact_preparation_clears_previous_completion() {
    let ingested = ingest_jsonl(&fixture("gpu_sample.jsonl"), None, None).unwrap();
    let run_dir = unique_scratch("spikenaut_failed_preparation");
    std::fs::create_dir_all(&run_dir).unwrap();
    std::fs::write(run_dir.join("latent_telemetry.csv"), b"old latent").unwrap();
    std::os::unix::fs::symlink(
        run_dir.join("missing_tick"),
        run_dir.join("tick_telemetry.txt"),
    )
    .unwrap();
    std::fs::write(
        run_dir.join("run_manifest.json"),
        r#"{"validation_status":"completed"}"#,
    )
    .unwrap();
    std::fs::write(
        run_dir.join("summary.json"),
        r#"{"validation_status":"completed"}"#,
    )
    .unwrap();

    assert!(
        run_dual_saaq_cpu_smoke(
            &ingested.rows,
            &run_dir,
            ingested.domain,
            None,
            &scratch_dir()
        )
        .is_err()
    );
    assert!(!run_dir.join("run_manifest.json").exists());
    assert!(!run_dir.join("summary.json").exists());
    std::fs::remove_dir_all(run_dir).unwrap();
}

#[cfg(unix)]
#[test]
fn smoke_rejects_artifact_symlink_without_overwriting_source() {
    let root = unique_scratch("spikenaut_artifact_symlink");
    let run_dir = root.join("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let source = root.join("source.jsonl");
    let original = std::fs::read(fixture("gpu_sample.jsonl")).unwrap();
    std::fs::write(&source, &original).unwrap();
    let ingested = ingest_jsonl(&source, None, None).unwrap();
    std::os::unix::fs::symlink(
        std::fs::canonicalize(&source).unwrap(),
        run_dir.join("latent_telemetry.csv"),
    )
    .unwrap();

    assert!(
        run_dual_saaq_cpu_smoke(&ingested.rows, &run_dir, ingested.domain, None, &root).is_err()
    );
    assert_eq!(std::fs::read(&source).unwrap(), original);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn smoke_replaces_hardlinked_artifact_without_overwriting_source() {
    let root = unique_scratch("spikenaut_artifact_hardlink");
    let run_dir = root.join("run");
    std::fs::create_dir_all(&run_dir).unwrap();
    let source = root.join("source.jsonl");
    let original = std::fs::read(fixture("gpu_sample.jsonl")).unwrap();
    std::fs::write(&source, &original).unwrap();
    let ingested = ingest_jsonl(&source, None, None).unwrap();
    std::fs::hard_link(&source, run_dir.join("tick_telemetry.txt")).unwrap();

    run_dual_saaq_cpu_smoke(&ingested.rows, &run_dir, ingested.domain, None, &root).unwrap();
    assert_eq!(std::fs::read(&source).unwrap(), original);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn smoke_rejects_symlinked_run_directory_without_touching_target() {
    let root = unique_scratch("spikenaut_run_dir_symlink");
    let target = root.join("target");
    let run_dir = root.join("dual_saaq_smoke");
    std::fs::create_dir_all(&target).unwrap();
    let latent = target.join("latent_telemetry.csv");
    std::fs::write(&latent, b"sentinel").unwrap();
    std::os::unix::fs::symlink(std::fs::canonicalize(&target).unwrap(), &run_dir).unwrap();
    let ingested = ingest_jsonl(&fixture("gpu_sample.jsonl"), None, None).unwrap();

    assert!(
        run_dual_saaq_cpu_smoke(&ingested.rows, &run_dir, ingested.domain, None, &root).is_err()
    );
    assert_eq!(std::fs::read(latent).unwrap(), b"sentinel");
    std::fs::remove_dir_all(root).unwrap();
}

fn assert_smoke_manifest(manifest: &corinth_canal::ExperimentManifest, output_root: &Path) {
    assert!(manifest.saaq_dual_emit);
    assert_eq!(manifest.telemetry_source, "csv_spikenaut_gpu");
    assert_eq!(manifest.run_tag.as_deref(), Some("spikenaut_gpu"));
    assert_eq!(manifest.saaq_rule, "SaaqV1_5SqrtRate");
    assert_eq!(manifest.validation_status, "completed");
    assert_eq!(manifest.ticks, 4);
    assert_eq!(manifest.output_root, output_root.to_string_lossy());
    assert_eq!(
        manifest.generated_files,
        vec![
            "run_manifest.json",
            "summary.json",
            "tick_telemetry.txt",
            "latent_telemetry.csv",
        ]
    );
    assert!(
        manifest.created_at.ends_with('Z') && manifest.created_at.contains('T'),
        "created_at must be RFC3339 UTC, got {}",
        manifest.created_at
    );
    let content =
        std::fs::read_to_string(PathBuf::from(&manifest.run_dir).join("run_manifest.json"))
            .unwrap();
    let parsed: corinth_canal::ExperimentManifest = serde_json::from_str(&content).unwrap();
    assert!(parsed.saaq_dual_emit);
    let json: serde_json::Value = serde_json::from_str(&content).unwrap();
    assert_eq!(
        json["latent_firing_rate"],
        serde_json::json!({
            "time_basis": "synthetic_tick_index",
            "nominal_tick_ms": 1,
            "snn_steps_per_tick": 8,
            "aggregation": "sum_hidden_spikes_over_steps"
        })
    );
}

fn assert_dual_saaq_latent(run_dir: &Path, expected_rows: usize) {
    let latent = std::fs::read_to_string(run_dir.join("latent_telemetry.csv")).unwrap();
    let mut lines = latent.lines();
    assert_eq!(
        lines.next().unwrap(),
        concat!(
            "timestamp_ms,avg_pop_firing_rate_hz,membrane_dv_dt,routing_entropy,",
            "saaq_delta_q_prev,saaq_delta_q_target,gpu_temp_c,gpu_power_w,",
            "cpu_tctl_c,cpu_package_power_w,saaq_delta_q_legacy_prev,",
            "saaq_delta_q_legacy_target,saaq_delta_q_v15_prev,saaq_delta_q_v15_target"
        )
    );
    let data_rows: Vec<&str> = lines.filter(|line| !line.is_empty()).collect();
    assert_eq!(data_rows.len(), expected_rows);
    for (index, row) in data_rows.iter().enumerate() {
        let cols: Vec<&str> = row.split(',').collect();
        assert_eq!(cols.len(), 14);
        assert_eq!(cols[0].parse::<usize>().unwrap(), index + 1);
        assert!(cols[10].parse::<f32>().is_ok());
        assert!(cols[11].parse::<f32>().is_ok());
        assert!(cols[12].parse::<f32>().is_ok());
        assert!(cols[13].parse::<f32>().is_ok());
    }
}
