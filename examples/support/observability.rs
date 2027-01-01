// SPDX-License-Identifier: Apache-2.0 OR MIT

use std::cell::RefCell;
use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use opentelemetry_sdk::trace::Span as SdkSpan;

// This file is both an example module and the root of the standalone CPU test.
#[path = "observability/redaction.rs"]
mod redaction;
#[path = "observability/sentry_reporting.rs"]
mod sentry_reporting;
#[path = "observability/tracing_setup.rs"]
mod tracing_setup;

#[cfg(test)]
#[path = "observability/tests.rs"]
mod tests;

pub use sentry_reporting::init_sentry;
use sentry_reporting::{annotate_scope, capture_scoped_error};
use tracing_setup::{
    finish_otel_command_span, flush_opentelemetry, init_tracing, start_otel_command_span,
};

const REPO_NAME: &str = "corinth-canal";

#[derive(Debug, Clone, Copy, Default)]
pub struct SafeDiagnosticData<'a> {
    pub model_slug: Option<&'a str>,
    pub telemetry_source: Option<&'a str>,
    pub validation_status: Option<&'a str>,
    pub error_category: Option<&'a str>,
}

pub struct CommandObserver {
    command: &'static str,
    run_id: String,
    git_sha: String,

    safe_data: RefCell<OwnedDiagnosticData>,
    span: RefCell<Option<SdkSpan>>,
}

pub trait ErrorReport {
    fn as_dyn_error(&self) -> &(dyn std::error::Error + 'static);
}

#[derive(Debug, Clone, Default)]
struct OwnedDiagnosticData {
    model_slug: Option<String>,
    telemetry_source: Option<String>,
    validation_status: Option<String>,
    error_category: Option<String>,
}

impl OwnedDiagnosticData {
    fn merge(&mut self, data: SafeDiagnosticData<'_>) {
        if let Some(model_slug) = data.model_slug {
            self.model_slug = Some(model_slug.to_owned());
        }
        if let Some(telemetry_source) = data.telemetry_source {
            self.telemetry_source = Some(telemetry_source.to_owned());
        }
        if let Some(validation_status) = data.validation_status {
            self.validation_status = Some(validation_status.to_owned());
        }
        if let Some(error_category) = data.error_category {
            self.error_category = Some(error_category.to_owned());
        }
    }

    fn as_safe(&self) -> SafeDiagnosticData<'_> {
        SafeDiagnosticData {
            model_slug: self.model_slug.as_deref(),
            telemetry_source: self.telemetry_source.as_deref(),
            validation_status: self.validation_status.as_deref(),
            error_category: self.error_category.as_deref(),
        }
    }
}

pub fn start_command(command: &'static str) -> CommandObserver {
    init_tracing();
    let run_id = run_id();
    let git_sha = git_sha();
    let span = start_otel_command_span(command, &run_id, &git_sha);
    let observer = CommandObserver {
        command,
        run_id,
        git_sha,

        safe_data: RefCell::new(OwnedDiagnosticData::default()),
        span: RefCell::new(span),
    };
    annotate_scope(
        observer.command,
        &observer.run_id,
        &observer.git_sha,
        SafeDiagnosticData::default(),
    );
    tracing::info!("command_start");
    observer
}

fn run_id() -> String {
    static RUN_ID: OnceLock<String> = OnceLock::new();

    cached_run_id(&RUN_ID, || std::env::var("AGENTOS_RUN_ID").ok())
}

fn cached_run_id(
    cache: &OnceLock<String>,
    read_override: impl FnOnce() -> Option<String>,
) -> String {
    cache
        .get_or_init(|| {
            read_override()
                .filter(|value| !value.trim().is_empty())
                .unwrap_or_else(|| {
                    let millis = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|duration| duration.as_millis())
                        .unwrap_or(0);
                    format!("corinth-canal-{millis}")
                })
        })
        .clone()
}

/// Resolve the git SHA stamped into observability events.
///
/// Precedence:
///   1. `AGENTOS_GIT_SHA` (set by managed CI / AgentOS).
///   2. `CORINTH_CANAL_GIT_SHA` baked in by `build.rs` at compile time — the
///      executable's own build revision.
///   3. `git rev-parse --short HEAD` in the source checkout (RM-1447).
///   4. Literal `"unknown"` when none of the sources resolve.
pub fn git_sha() -> String {
    resolve_git_sha(std::env::var("AGENTOS_GIT_SHA").ok())
}

fn resolve_git_sha(override_sha: Option<String>) -> String {
    if let Some(value) = override_sha.filter(|value| !value.trim().is_empty()) {
        return value;
    }
    // The build-time SHA is this executable's own revision: a stale binary
    // run after the checkout advanced must attribute its results to the
    // code it actually runs, not the checkout's current tip (RM-1447).
    if let Some(value) =
        option_env!("CORINTH_CANAL_GIT_SHA").filter(|value| !value.trim().is_empty())
    {
        return value.to_owned();
    }
    // Fallback when git was unavailable at build time (e.g. vendored source):
    // anchor to this crate's checkout. The examples are always built from
    // it, and resolving against the process cwd would stamp whatever repo
    // the operator happened to launch from (RM-1447).
    if let Ok(output) = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        && output.status.success()
    {
        let sha = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        if !sha.is_empty() {
            return sha;
        }
    }
    "unknown".to_owned()
}

impl CommandObserver {
    pub fn annotate(&self, data: SafeDiagnosticData<'_>) {
        let snapshot = {
            let mut safe_data = self.safe_data.borrow_mut();
            safe_data.merge(data);
            safe_data.clone()
        };
        annotate_scope(
            self.command,
            &self.run_id,
            &self.git_sha,
            snapshot.as_safe(),
        );
    }

    pub fn finish<T, E>(&self, result: &Result<T, E>, data: SafeDiagnosticData<'_>)
    where
        E: ErrorReport + ToString,
    {
        let error_message = result.as_ref().err().map(|error| error.to_string());
        // A status already annotated during the run (e.g.
        // `projection_mode_unsupported` from `emit_validation_finish`) is
        // more specific than the generic "failed"; keep it when the final
        // call passes no explicit status and the result is Err. Explicit
        // statuses stay authoritative. RM-1447.
        let previous_status = self
            .safe_data
            .borrow()
            .validation_status
            .clone()
            .filter(|status| result.is_err() && is_terminal_failure_status(status));
        let resolved_status: &str = match (data.validation_status, previous_status.as_deref()) {
            (Some(explicit), _) => explicit,
            (None, Some(previous)) => previous,
            (None, None) if result.is_ok() => "completed",
            (None, None) => "failed",
        };
        let resolved_category = data.error_category.unwrap_or(error_category(
            Some(resolved_status),
            error_message.as_deref(),
        ));
        let enriched = {
            let mut safe_data = self.safe_data.borrow_mut();
            safe_data.merge(SafeDiagnosticData {
                validation_status: Some(resolved_status),
                error_category: Some(resolved_category),
                ..data
            });
            safe_data.clone()
        };

        annotate_scope(
            self.command,
            &self.run_id,
            &self.git_sha,
            enriched.as_safe(),
        );
        let span = self.span.borrow_mut().take();
        finish_otel_command_span(span, result.is_ok(), resolved_category, resolved_status);
        tracing::info!("command_finish");

        if let Err(error) = result.as_ref() {
            capture_scoped_error(
                self.command,
                &self.run_id,
                enriched.as_safe(),
                error.as_dyn_error(),
            );
        }

        flush_opentelemetry();
    }
}

impl ErrorReport for Box<dyn std::error::Error> {
    fn as_dyn_error(&self) -> &(dyn std::error::Error + 'static) {
        self.as_ref()
    }
}

impl ErrorReport for corinth_canal::HybridError {
    fn as_dyn_error(&self) -> &(dyn std::error::Error + 'static) {
        self
    }
}

/// Statuses that name a terminal failure and may therefore be carried into
/// `CommandObserver::finish` when the final call passes none. Progress
/// markers such as `synapse_diagnostic`'s "probing" are not terminal and
/// fall back to "failed". RM-1447.
fn is_terminal_failure_status(status: &str) -> bool {
    status.ends_with("_failed") || status == "projection_mode_unsupported"
}

pub fn error_category(status: Option<&str>, error: Option<&str>) -> &'static str {
    match status.unwrap_or_default() {
        "completed" => "none",
        // Model::new() and router-load failures both stem from checkpoint
        // / runtime configuration problems (missing GGUF metadata, bad
        // family override, unreachable path). Map them deterministically
        // here so observability dashboards never see them fall through to
        // the substring heuristic below.
        "model_setup_failed" | "router_load_failed" | "projection_mode_unsupported" => {
            "config_error"
        }
        "gpu_setup_failed" => "gpu_error",
        "tick_failed" => "experiment_error",
        _ => {
            let message = error.unwrap_or_default().to_ascii_lowercase();
            if message.contains("strict_repeat_check") {
                "experiment_error"
            } else if message.contains("invalid configuration")
                || message.contains("missing telemetry csv path")
            {
                "config_error"
            } else if message.contains("gpu") || message.contains("cuda") {
                "gpu_error"
            } else if message.contains("checkpoint")
                || message.contains("config")
                || message.contains("no gguf")
            {
                "config_error"
            } else if error.is_some() {
                "unknown_error"
            } else {
                "none"
            }
        }
    }
}
