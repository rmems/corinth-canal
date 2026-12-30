// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Public data types for `corinth-canal`.

mod checkpoint;
mod lineup;
mod runtime;

pub use self::checkpoint::{CheckpointFormat, ModelFamily, checkpoint_format_for_path};
pub use self::lineup::{CloudModelSpec, ModelArchitectureClass, ModelTarget};
pub use self::runtime::{
    EMBEDDING_DIM, ModelConfig, ModelOutput, ProjectionMode, RoutingMode, TelemetrySnapshot,
};
