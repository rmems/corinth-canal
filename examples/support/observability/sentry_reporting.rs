// SPDX-License-Identifier: Apache-2.0 OR MIT

use std::borrow::Cow;

use sentry::ClientInitGuard;
use serde_json::json;

use super::{REPO_NAME, SafeDiagnosticData, git_sha, redaction::redact_event, run_id};

pub fn init_sentry(command: &'static str) -> Option<ClientInitGuard> {
    init_sentry_with_dsn(command, std::env::var("SENTRY_DSN").as_deref().ok())
}

pub(super) fn init_sentry_with_dsn(
    command: &'static str,
    dsn: Option<&str>,
) -> Option<ClientInitGuard> {
    let dsn = dsn.map(str::trim).filter(|value| !value.is_empty())?;
    let git_sha = git_sha();
    let release = resolve_sentry_release(&git_sha);
    let environment = std::env::var("SENTRY_ENVIRONMENT")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "local".to_owned());
    let parsed_dsn = match dsn.parse() {
        Ok(dsn) => dsn,
        Err(error) => {
            eprintln!("Sentry disabled: invalid SENTRY_DSN ({error})");
            return None;
        }
    };

    let mut options = sentry::ClientOptions::default();
    options.dsn = Some(parsed_dsn);
    options.release = Some(Cow::Owned(release));
    options.environment = Some(Cow::Owned(environment));
    options.event_sampling_strategy = sentry::EventSamplingStrategy::FixedRate(1.0);
    options.traces_sampling_strategy = sentry::TracesSamplingStrategy::FixedRate(0.0);
    options.default_integrations = true;
    options.before_send = Some(std::sync::Arc::new(|event| Some(redact_event(event))));

    let guard = sentry::init(options);

    annotate_scope(command, &run_id(), &git_sha, SafeDiagnosticData::default());

    Some(guard)
}

fn resolve_sentry_release(git_sha: &str) -> String {
    if let Some(release) = std::env::var("SENTRY_RELEASE")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
    {
        return release;
    }

    if !git_sha.trim().is_empty() && git_sha != "unknown" {
        return format!("corinth-canal@{git_sha}");
    }

    if let Some(release) = sentry::release_name!() {
        let release = release.into_owned();
        if !release.trim().is_empty() {
            return release;
        }
    }

    "corinth-canal@unknown".to_owned()
}

pub(super) fn annotate_scope(
    command: &'static str,
    run_id: &str,
    git_sha: &str,
    data: SafeDiagnosticData<'_>,
) {
    if sentry::Hub::with_active(|hub| hub.client().is_none()) {
        return;
    }

    sentry::configure_scope(|scope| {
        apply_scope(scope, command, run_id, git_sha, data);
    });
}

pub(super) fn capture_scoped_error(
    command: &'static str,
    run_id: &str,
    data: SafeDiagnosticData<'_>,
    error: &(dyn std::error::Error + 'static),
) {
    if sentry::Hub::with_active(|hub| hub.client().is_none()) {
        return;
    }

    let git_sha = git_sha();
    sentry::with_scope(
        |scope| {
            apply_scope(scope, command, run_id, &git_sha, data);
        },
        || {
            sentry::capture_error(error);
        },
    );
}

fn apply_scope(
    scope: &mut sentry::Scope,
    command: &'static str,
    run_id: &str,
    git_sha: &str,
    data: SafeDiagnosticData<'_>,
) {
    scope.set_tag("repo", REPO_NAME);
    scope.set_tag("command", command);
    scope.set_tag("git_sha", git_sha.to_owned());
    for (key, value) in [
        ("model_slug", data.model_slug),
        ("telemetry_source", data.telemetry_source),
        ("validation_status", data.validation_status),
        ("error_category", data.error_category),
    ] {
        if let Some(value) = value {
            scope.set_tag(key, value);
        } else {
            scope.remove_tag(key);
        }
    }
    // Clear stale tags even when this command has no prompt context.
    scope.remove_tag("prompt_profile");
    scope.remove_tag("saaq_rule");
    scope.set_extra("run_id", json!(run_id));
}
