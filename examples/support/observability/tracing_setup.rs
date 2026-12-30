// SPDX-License-Identifier: Apache-2.0 OR MIT

use std::sync::{Once, OnceLock};

use opentelemetry::trace::{Span as _, Tracer as _, TracerProvider as _};
use opentelemetry_otlp::{WithExportConfig, WithHttpConfig};
use opentelemetry_sdk::trace::{SdkTracerProvider, Span as SdkSpan};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use super::REPO_NAME;

static INIT: Once = Once::new();

/// OpenTelemetry tracer provider guard. Kept alive for the process lifetime
/// so the global tracer is not dropped prematurely.
static OTEL_PROVIDER: OnceLock<SdkTracerProvider> = OnceLock::new();

pub(super) fn init_tracing() {
    INIT.call_once(|| {
        let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
        let json_tracing = std::env::var("AGENTOS_JSON_TRACING").as_deref() == Ok("1");
        init_opentelemetry_provider();

        if json_tracing {
            tracing_subscriber::registry()
                .with(filter)
                .with(tracing_subscriber::fmt::layer().json())
                .init();
        } else {
            tracing_subscriber::registry()
                .with(filter)
                .with(tracing_subscriber::fmt::layer())
                .init();
        }
    });
}

/// Attempt to build an OpenTelemetry provider backed by a New Relic OTLP
/// exporter. Missing or invalid credentials leave tracing local-only.
fn init_opentelemetry_provider() {
    let api_key = std::env::var("NR_INSERT_KEY")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let Some(api_key) = api_key else {
        return;
    };
    let service_name = std::env::var("OTEL_SERVICE_NAME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| REPO_NAME.to_owned());

    let has_generic_endpoint = std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .is_some();
    let has_traces_endpoint = std::env::var("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .is_some();

    let mut exporter_builder = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_headers(std::collections::HashMap::from([(
            "api-key".to_owned(),
            api_key,
        )]));

    if !has_generic_endpoint && !has_traces_endpoint {
        exporter_builder = exporter_builder.with_endpoint("https://otlp.nr-data.net/v1/traces");
    }

    let exporter = match exporter_builder.build() {
        Ok(exporter) => exporter,
        Err(error) => {
            eprintln!("OpenTelemetry disabled: failed to build New Relic OTLP exporter ({error})");
            return;
        }
    };

    let resource = opentelemetry_sdk::Resource::builder()
        .with_attribute(opentelemetry::KeyValue::new("service.name", service_name))
        .with_attribute(opentelemetry::KeyValue::new(
            "service.repository",
            REPO_NAME,
        ))
        .build();

    let provider = SdkTracerProvider::builder()
        .with_simple_exporter(exporter)
        .with_resource(resource)
        .build();

    opentelemetry::global::set_tracer_provider(provider.clone());
    let _ = OTEL_PROVIDER.set(provider);
}

/// Flush any pending OpenTelemetry spans without shutting down the global
/// provider. Safe to call when OTel was never initialized; it becomes a no-op.
pub(super) fn flush_opentelemetry() {
    if let Some(provider) = OTEL_PROVIDER.get() {
        let _ = provider.force_flush();
    }
}

pub(super) fn start_otel_command_span(
    command: &'static str,
    run_id: &str,
    git_sha: &str,
) -> Option<SdkSpan> {
    let provider = OTEL_PROVIDER.get()?;
    let tracer = provider.tracer(REPO_NAME);
    let mut span = tracer.start("command_execution");
    span.set_attribute(opentelemetry::KeyValue::new("repo", REPO_NAME));
    span.set_attribute(opentelemetry::KeyValue::new("command", command));
    span.set_attribute(opentelemetry::KeyValue::new("run_id", run_id.to_owned()));
    span.set_attribute(opentelemetry::KeyValue::new("git_sha", git_sha.to_owned()));
    Some(span)
}

pub(super) fn finish_otel_command_span(
    span: Option<SdkSpan>,
    success: bool,
    error_category: &str,
    validation_status: &str,
) {
    if let Some(mut span) = span {
        span.set_attribute(opentelemetry::KeyValue::new("success", success));
        span.set_attribute(opentelemetry::KeyValue::new(
            "error_category",
            error_category.to_owned(),
        ));
        span.set_attribute(opentelemetry::KeyValue::new(
            "validation_status",
            validation_status.to_owned(),
        ));
        span.end();
    }
}
