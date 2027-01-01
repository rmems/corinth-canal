// SPDX-License-Identifier: Apache-2.0 OR MIT
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use super::SnnLatentSnapshot;
use crate::error::Result;

#[derive(Debug)]
pub struct SnnLatentCsvExporter {
    writer: BufWriter<File>,
}

impl SnnLatentCsvExporter {
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut writer = BufWriter::new(File::create(path)?);
        writeln!(
            writer,
            "timestamp_ms,avg_pop_firing_rate_hz,membrane_dv_dt,routing_entropy,saaq_delta_q_prev,saaq_delta_q_target,gpu_temp_c,gpu_power_w,cpu_tctl_c,cpu_package_power_w,saaq_delta_q_legacy_prev,saaq_delta_q_legacy_target,saaq_delta_q_v15_prev,saaq_delta_q_v15_target"
        )?;
        Ok(Self { writer })
    }

    pub fn write_row(&mut self, snapshot: &SnnLatentSnapshot) -> Result<()> {
        writeln!(
            self.writer,
            "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
            snapshot.timestamp_ms,
            snapshot.avg_pop_firing_rate_hz,
            snapshot.membrane_dv_dt,
            snapshot.routing_entropy,
            snapshot.saaq_delta_q_prev,
            snapshot.saaq_delta_q_target,
            snapshot.gpu_temp_c,
            snapshot.gpu_power_w,
            snapshot.cpu_tctl_c,
            snapshot.cpu_package_power_w,
            snapshot.saaq_delta_q_legacy_prev,
            snapshot.saaq_delta_q_legacy_target,
            snapshot.saaq_delta_q_v15_prev,
            snapshot.saaq_delta_q_v15_target,
        )?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}
