// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Spikenaut-SNN-Telemetry JSONL → canonical corinth replay CSV.
//!
//! Maps published Vault / Hub JSONL (`gpu_telemetry`, `mining`, `hft`,
//! `qubic_ticks`, v3 `state_telemetry`) onto [`corinth_canal::TelemetrySnapshot`].
//! Field mapping is documented in `docs/SPIKENAUT_TELEMETRY.md`.
//!
//! Missing stays missing: a null or absent required channel drops the row
//! rather than filling `0.0`. GPU captures have no wall clock — `row_index`
//! is used as an ordinal `timestamp_ms`, never a fabricated ISO datetime.
//!
//! Sibling modules live in this directory. `mod.rs` stays `#[path]`-includable
//! from the CPU example and integration test.

pub mod cli;
mod cli_paths;
mod csv;
pub mod domain;
mod fields;
pub mod ingest;
mod map;
mod smoke;
mod smoke_artifacts;
mod timestamp;

const CPU_SMOKE_SNN_STEPS_PER_TICK: usize = 8;

pub use csv::write_canonical_csv;
pub use ingest::ingest_jsonl;
pub use smoke::run_dual_saaq_cpu_smoke;
