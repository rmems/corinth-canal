// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::*;
use std::process::Command as ProcessCommand;

const SUBPROCESS_PROBE_ARG: &str = "__observability_probe";

#[test]
fn subprocess_probe() {
    if !std::env::args().any(|arg| arg == SUBPROCESS_PROBE_ARG) {
        return;
    }

    let value = match std::env::var("OBSERVABILITY_PROBE_MODE").ok().as_deref() {
        Some("run_id") => start_command("probe").run_id,
        Some("stable_run_id") => {
            let first = run_id();
            // Let the millisecond fallback advance so regenerating the ID fails.
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert_eq!(run_id(), first);
            first
        }
        Some("git_sha") => git_sha(),
        Some("sentry_enabled") => init_sentry("test_command").is_some().to_string(),
        other => panic!("unknown probe mode: {other:?}"),
    };
    println!("OBSERVABILITY_PROBE_RESULT={value}");
}

/// libtest path of `subprocess_probe`, derived rather than hardcoded.
///
/// This file is `#[path]`-included from several targets, so its module
/// path differs per target (`support::observability::tests` inside an
/// example, `tests` in the standalone Cargo target). A hardcoded filter
/// matched nothing outside the example targets, and the probe then
/// produced no output at all — surfacing as "missing probe result"
/// rather than as a wrong path. `module_path!()` minus the crate segment
/// is exactly what libtest's `--exact` expects.
fn probe_test_path() -> String {
    let module = module_path!();
    let without_crate = module
        .split_once("::")
        .map(|(_, rest)| rest)
        .unwrap_or(module);
    format!("{without_crate}::subprocess_probe")
}

fn run_probe(probe_mode: &str, envs: &[(&str, &str)]) -> String {
    let output = ProcessCommand::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg(probe_test_path())
        .arg("--nocapture")
        .arg("--")
        .arg(SUBPROCESS_PROBE_ARG)
        .env_remove("AGENTOS_RUN_ID")
        .env_remove("AGENTOS_GIT_SHA")
        .env_remove("NR_INSERT_KEY")
        .env_remove("SENTRY_DSN")
        .env_remove("SENTRY_RELEASE")
        .env_remove("SENTRY_ENVIRONMENT")
        .env_remove("OBSERVABILITY_PROBE_MODE")
        .env("OBSERVABILITY_PROBE_MODE", probe_mode)
        .envs(envs.iter().copied())
        .output()
        .unwrap();

    assert!(output.status.success(), "probe failed: {output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    stdout
        .lines()
        .find_map(|line| line.strip_prefix("OBSERVABILITY_PROBE_RESULT="))
        .map(str::to_owned)
        .expect("missing probe result")
}

#[test]
fn run_id_uses_agentos_run_id_when_set() {
    assert_eq!(
        run_probe("run_id", &[("AGENTOS_RUN_ID", "run-123")]),
        "run-123"
    );
}

#[test]
fn run_id_falls_back_to_corinth_canal_millis() {
    let value = run_probe("run_id", &[]);
    assert!(value.starts_with("corinth-canal-"));
    assert!(value["corinth-canal-".len()..].parse::<u128>().is_ok());
}

#[test]
fn run_id_is_stable_within_a_process() {
    assert!(run_probe("stable_run_id", &[]).starts_with("corinth-canal-"));
}

#[test]
fn git_sha_uses_agentos_git_sha_when_set() {
    assert_eq!(
        run_probe("git_sha", &[("AGENTOS_GIT_SHA", "deadbee")]),
        "deadbee"
    );
}

fn test_observer() -> CommandObserver {
    CommandObserver {
        command: "test",
        run_id: "run".to_owned(),
        git_sha: "sha".to_owned(),

        safe_data: RefCell::new(OwnedDiagnosticData::default()),
        span: RefCell::new(None),
    }
}

#[test]
fn finish_preserves_specific_status_annotated_during_the_run() {
    let observer = test_observer();
    observer.annotate(SafeDiagnosticData {
        validation_status: Some("projection_mode_unsupported"),
        ..Default::default()
    });
    let result: Result<(), Box<dyn std::error::Error>> = Err("boom".into());
    observer.finish(&result, SafeDiagnosticData::default());
    let data = observer.safe_data.borrow();
    assert_eq!(
        data.validation_status.as_deref(),
        Some("projection_mode_unsupported")
    );
    assert_eq!(data.error_category.as_deref(), Some("config_error"));
}

#[test]
fn finish_does_not_carry_forward_progress_markers() {
    // synapse_diagnostic annotates "probing" at the start of a run; a
    // failed probe must still report "failed", not the marker.
    let observer = test_observer();
    observer.annotate(SafeDiagnosticData {
        validation_status: Some("probing"),
        ..Default::default()
    });
    let result: Result<(), Box<dyn std::error::Error>> = Err("boom".into());
    observer.finish(&result, SafeDiagnosticData::default());
    assert_eq!(
        observer.safe_data.borrow().validation_status.as_deref(),
        Some("failed")
    );
    assert!(is_terminal_failure_status("tick_failed"));
    assert!(is_terminal_failure_status("projection_mode_unsupported"));
    assert!(!is_terminal_failure_status("probing"));
    assert!(!is_terminal_failure_status("preflight"));
    assert!(!is_terminal_failure_status("completed"));
}

#[test]
fn finish_explicit_status_is_authoritative() {
    let observer = test_observer();
    observer.annotate(SafeDiagnosticData {
        validation_status: Some("tick_failed"),
        ..Default::default()
    });
    let result: Result<(), Box<dyn std::error::Error>> = Err("boom".into());
    observer.finish(
        &result,
        SafeDiagnosticData {
            validation_status: Some("gpu_setup_failed"),
            ..Default::default()
        },
    );
    assert_eq!(
        observer.safe_data.borrow().validation_status.as_deref(),
        Some("gpu_setup_failed")
    );
}

#[test]
fn finish_ok_result_is_completed_and_err_without_status_is_failed() {
    let observer = test_observer();
    let ok: Result<(), Box<dyn std::error::Error>> = Ok(());
    observer.finish(&ok, SafeDiagnosticData::default());
    assert_eq!(
        observer.safe_data.borrow().validation_status.as_deref(),
        Some("completed")
    );

    let observer = test_observer();
    let err: Result<(), Box<dyn std::error::Error>> = Err("boom".into());
    observer.finish(&err, SafeDiagnosticData::default());
    assert_eq!(
        observer.safe_data.borrow().validation_status.as_deref(),
        Some("failed")
    );
}

#[test]
fn error_category_maps_known_statuses() {
    for (status, error, expected) in [
        ("completed", None, "none"),
        ("projection_mode_unsupported", Some("x"), "config_error"),
        ("model_setup_failed", Some("boom"), "config_error"),
        ("router_load_failed", Some("boom"), "config_error"),
        ("gpu_setup_failed", Some("boom"), "gpu_error"),
        ("tick_failed", Some("boom"), "experiment_error"),
    ] {
        assert_eq!(error_category(Some(status), error), expected, "{status}");
    }
}

#[test]
fn error_category_uses_substring_fallbacks() {
    for (message, expected) in [
        ("strict_repeat_check mismatch", "experiment_error"),
        ("GPU device failed", "gpu_error"),
        ("cuda launch failed", "gpu_error"),
        ("checkpoint metadata missing", "config_error"),
        ("config parse failed", "config_error"),
        (
            "invalid configuration: missing telemetry CSV path. Usage: cargo run --example csv_replay <telemetry.csv>; CSV format: timestamp_ms,gpu_temp_c,gpu_power_w,cpu_tctl_c,cpu_package_power_w",
            "config_error",
        ),
        ("cuda config mismatch during device init", "gpu_error"),
        ("mystery failure", "unknown_error"),
    ] {
        assert_eq!(error_category(None, Some(message)), expected, "{message}");
    }
}

#[test]
fn owned_diagnostic_data_preserves_prior_context_when_new_data_is_sparse() {
    let mut data = OwnedDiagnosticData::default();
    data.merge(SafeDiagnosticData {
        model_slug: Some("model_a"),
        telemetry_source: Some("csv"),
        ..Default::default()
    });

    data.merge(SafeDiagnosticData {
        validation_status: Some("tick_failed"),
        error_category: Some("experiment_error"),
        ..Default::default()
    });
    let merged = data.as_safe();

    assert_eq!(merged.model_slug, Some("model_a"));
    assert_eq!(merged.telemetry_source, Some("csv"));
    assert_eq!(merged.validation_status, Some("tick_failed"));
    assert_eq!(merged.error_category, Some("experiment_error"));
}

#[test]
fn unset_sentry_dsn_disables_sentry_cleanly() {
    assert_eq!(run_probe("sentry_enabled", &[]), "false");
}

#[test]
fn empty_sentry_dsn_disables_sentry_cleanly() {
    assert_eq!(
        run_probe("sentry_enabled", &[("SENTRY_DSN", "   ")]),
        "false"
    );
}
