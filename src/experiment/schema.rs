// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Run plans and standardized SAAQ experiment artifacts.
//!
//! The output structures define the JSON consumed by downstream tools such
//! as `Surrogate_Viz.jl`.

mod matrix;
mod output;

pub use matrix::{ModelAdapterConfig, RunEntry, RunMatrix};
pub use output::{
    ExperimentBundle, ExperimentManifest, ExperimentMetrics, ExperimentSummary, ExperimentWarning,
    LatentFiringRateMetadata, WraparoundStats,
};
