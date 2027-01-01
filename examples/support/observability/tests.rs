// SPDX-License-Identifier: Apache-2.0 OR MIT

use super::*;

#[test]
fn run_id_uses_agentos_run_id_when_set() {
    let cache = OnceLock::new();
    assert_eq!(cached_run_id(&cache, || Some("run-123".into())), "run-123");
}

#[test]
fn run_id_falls_back_to_corinth_canal_millis() {
    for override_id in [None, Some("   ".into())] {
        let cache = OnceLock::new();
        let value = cached_run_id(&cache, || override_id);
        assert!(
            value
                .strip_prefix("corinth-canal-")
                .unwrap()
                .parse::<u128>()
                .is_ok()
        );
    }
}

#[test]
fn run_id_is_stable_after_fallback_initialization() {
    let cache = OnceLock::new();
    let first = cached_run_id(&cache, || None);
    let second = cached_run_id(&cache, || panic!("run ID override was read again"));
    assert_eq!(first, second);
}

#[test]
fn git_sha_uses_agentos_git_sha_when_set() {
    assert_eq!(resolve_git_sha(Some("deadbee".into())), "deadbee");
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
    assert!(sentry_reporting::init_sentry_with_dsn("test_command", None).is_none());
}

#[test]
fn empty_sentry_dsn_disables_sentry_cleanly() {
    assert!(sentry_reporting::init_sentry_with_dsn("test_command", Some("   ")).is_none());
}
