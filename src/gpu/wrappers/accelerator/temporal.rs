// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Resident temporal buffers and the snapshot, LIF, GIF, and SAAQ steps.

use super::{
    GpuAccelerator, GpuBuffer, GpuError, GpuResult, ResidentSynapse, SynapseWeights,
    TEMPORAL_BLOCK_SIZE, TemporalState,
};
use crate::types::TelemetrySnapshot;
use cust::launch;
use cust::stream::Stream;

const TEMPORAL_SHARED_MEM_BYTES: u32 = 0;
const SNAPSHOT_CHANNELS: usize = 4;

impl GpuAccelerator {
    pub fn ensure_temporal_state(&mut self, neuron_count: usize) -> GpuResult<()> {
        if !self.has_context() {
            return Err(GpuError::NoGpu);
        }
        if neuron_count == 0 {
            return Err(GpuError::LaunchFailed(
                "temporal state requires neuron_count > 0".into(),
            ));
        }

        let needs_realloc = self
            .temporal_state
            .as_ref()
            .map(|state| state.neuron_count != neuron_count)
            .unwrap_or(true);

        if needs_realloc {
            self.temporal_state = Some(Self::build_temporal_state(neuron_count)?);
        }

        Ok(())
    }

    pub fn project_snapshot_current(
        &mut self,
        snapshot: &TelemetrySnapshot,
        neuron_count: usize,
    ) -> GpuResult<()> {
        self.ensure_temporal_state(neuron_count)?;

        let modules = self.modules.as_ref().ok_or(GpuError::NoGpu)?;
        let project_snapshot_current = modules.get_function("project_snapshot_current")?;
        let state = self
            .temporal_state
            .as_mut()
            .ok_or_else(|| GpuError::MemoryError("temporal state not initialised".into()))?;

        state.snapshot.upload(&[
            snapshot.gpu_temp_c,
            snapshot.gpu_power_w,
            snapshot.cpu_tctl_c,
            snapshot.cpu_package_power_w,
        ])?;

        let stream = Self::new_stream()?;
        let grid = state.grid;
        unsafe {
            launch!(project_snapshot_current<<<grid, TEMPORAL_BLOCK_SIZE, TEMPORAL_SHARED_MEM_BYTES, stream>>>(
                state.snapshot.as_device_ptr(),
                state.input_current.as_device_ptr(),
                neuron_count as i32
            ))
            .map_err(|e| Self::ptx_launch_error(
                "project_snapshot_current",
                grid,
                TEMPORAL_BLOCK_SIZE,
                TEMPORAL_SHARED_MEM_BYTES,
                Some(neuron_count),
                e,
            ))?;
        }

        stream
            .synchronize()
            .map_err(|e| GpuError::LaunchFailed(format!("project_snapshot_current sync: {e:?}")))
    }

    /// Execute one LIF (Leaky Integrate-and-Fire) tick on the GPU.
    /// Low-level step function; prefer `tick_gpu_temporal` for the full GIF loop.
    pub fn lif_step_tick(&mut self, neuron_count: usize) -> GpuResult<()> {
        self.ensure_temporal_state(neuron_count)?;

        let modules = self.modules.as_ref().ok_or(GpuError::NoGpu)?;
        let lif_step = modules.get_function("lif_step")?;
        let state = self
            .temporal_state
            .as_mut()
            .ok_or_else(|| GpuError::MemoryError("temporal state not initialised".into()))?;
        let stream = Self::new_stream()?;
        let grid = state.grid;

        unsafe {
            launch!(lif_step<<<grid, TEMPORAL_BLOCK_SIZE, TEMPORAL_SHARED_MEM_BYTES, stream>>>(
                state.membrane.as_device_ptr(),
                state.input_current.as_device_ptr(),
                state.refractory.as_device_ptr(),
                state.spikes_out.as_device_ptr(),
                neuron_count as i32
            ))
            .map_err(|e| {
                Self::ptx_launch_error(
                    "lif_step",
                    grid,
                    TEMPORAL_BLOCK_SIZE,
                    TEMPORAL_SHARED_MEM_BYTES,
                    Some(neuron_count),
                    e,
                )
            })?;
        }

        stream
            .synchronize()
            .map_err(|e| GpuError::LaunchFailed(format!("lif_step sync: {e:?}")))
    }

    pub(super) fn resident_state(&self) -> GpuResult<&TemporalState> {
        if !self.has_context() {
            return Err(GpuError::NoGpu);
        }
        self.temporal_state
            .as_ref()
            .ok_or_else(|| GpuError::MemoryError("temporal state not initialised".into()))
    }

    pub fn temporal_spikes_to_vec(&self, neuron_count: usize) -> GpuResult<Vec<u32>> {
        let state = self.resident_state()?;
        Self::expect_len("temporal spikes", state.spikes_out.len(), neuron_count)?;
        state.spikes_out.to_vec()
    }

    pub fn temporal_membrane_to_vec(&self, neuron_count: usize) -> GpuResult<Vec<f32>> {
        let state = self.resident_state()?;
        Self::expect_len("temporal membrane", state.membrane.len(), neuron_count)?;
        state.membrane.to_vec()
    }

    /// Upload a per-neuron temporal input vector into the resident `input_spikes` buffer.
    pub(crate) fn upload_temporal_input_spikes(&mut self, input_spikes: &[f32]) -> GpuResult<()> {
        if !self.has_context() {
            return Err(GpuError::NoGpu);
        }
        let state = self
            .temporal_state
            .as_mut()
            .ok_or_else(|| GpuError::MemoryError("temporal state not initialised".into()))?;
        if input_spikes.len() != state.n_inputs {
            return Err(GpuError::MemoryError(format!(
                "temporal input_spikes length mismatch: expected {}, got {}",
                state.n_inputs,
                input_spikes.len()
            )));
        }
        state
            .input_spikes
            .upload(input_spikes)
            .map_err(|e| GpuError::MemoryError(format!("input_spikes upload failed: {e}")))
    }

    fn synapse_target(&mut self, len: usize) -> GpuResult<&mut Option<ResidentSynapse>> {
        if !self.has_context() {
            return Err(GpuError::NoGpu);
        }
        let state = self
            .temporal_state
            .as_mut()
            .ok_or_else(|| GpuError::MemoryError("temporal state not initialised".into()))?;
        let expected = state.neuron_count * state.n_inputs;
        if len != expected {
            return Err(GpuError::MemoryError(format!(
                "weights length mismatch: expected {expected} ({}x{}), got {len}",
                state.neuron_count, state.n_inputs
            )));
        }
        Ok(&mut state.synapse)
    }

    /// Upload a square f32 matrix once per source signature.
    pub fn load_synapse_weights_named(
        &mut self,
        signature: &str,
        weights: &[f32],
    ) -> GpuResult<()> {
        let slot = self.synapse_target(weights.len())?;
        if let Some(ResidentSynapse {
            signature: key,
            weights: SynapseWeights::F32(buffer),
        }) = slot
        {
            if key != signature {
                buffer.upload(weights)?;
                *key = signature.to_owned();
            }
        } else {
            *slot = Some(ResidentSynapse {
                signature: signature.to_owned(),
                weights: SynapseWeights::F32(GpuBuffer::from_slice(weights)?),
            });
        }
        Ok(())
    }

    /// Load an FP16 matrix directly from a CUDA-registered host slice.
    pub fn load_synapse_weights_f16_registered(
        &mut self,
        signature: &str,
        weights: &[u16],
    ) -> GpuResult<()> {
        let slot = self.synapse_target(weights.len())?;
        if let Some(ResidentSynapse {
            signature: key,
            weights: SynapseWeights::F16(buffer),
        }) = slot
        {
            if key != signature {
                buffer.upload(weights)?;
                *key = signature.to_owned();
            }
        } else {
            *slot = Some(ResidentSynapse {
                signature: signature.to_owned(),
                weights: SynapseWeights::F16(GpuBuffer::from_slice(weights)?),
            });
        }
        Ok(())
    }

    /// Run one GIF-weighted LIF step using adaptation, dynamic threshold, and synaptic weights.
    /// Uses shared memory sized for n_inputs. Synapse weights must be loaded first
    /// (`load_synapse_weights_named` or `load_synapse_weights_f16_registered`).
    /// Fills spikes_out and updates membrane/adaptation/refractory.
    /// Returns the SAAQ best-walker index from on-device reduction (single u32 download).
    pub fn gif_step_weighted_tick(&mut self, neuron_count: usize) -> GpuResult<u32> {
        // Only explicit preparation may resize state and discard the loaded matrix.
        let state = self.resident_state()?;
        if state.neuron_count != neuron_count {
            return Err(GpuError::MemoryError(format!(
                "weighted tick requested {neuron_count} neurons, resident state has {}. Prepare the new size and reload weights first",
                state.neuron_count
            )));
        }
        let synapse = state.synapse.as_ref().ok_or_else(|| {
            GpuError::MemoryError(
                "synapse weights must be loaded before gif_step_weighted_tick".into(),
            )
        })?;
        let (name, weights) = match &synapse.weights {
            SynapseWeights::F32(buffer) => ("gif_step_weighted", buffer.as_device_ptr().as_raw()),
            SynapseWeights::F16(buffer) => {
                ("gif_step_weighted_f16", buffer.as_device_ptr().as_raw())
            }
        };
        let gif_step = self.kernels()?.get_function(name)?;
        let stream = Self::new_stream()?;
        let grid = state.grid;
        let shared_bytes = u32::try_from(state.n_inputs * size_of::<f32>())
            .map_err(|_| GpuError::LaunchFailed("GIF shared memory size exceeds u32".into()))?;
        // SAFETY: both kernels take the same argument layout. The enum pairs
        // each device address with a kernel of the matching weight precision.
        unsafe {
            launch!(gif_step<<<grid, TEMPORAL_BLOCK_SIZE, shared_bytes, stream>>>(
                state.membrane.as_device_ptr(),
                state.adaptation.as_device_ptr(),
                weights,
                state.input_spikes.as_device_ptr(),
                state.refractory.as_device_ptr(),
                state.spikes_out.as_device_ptr(),
                neuron_count as i32,
                state.n_inputs as i32
            ))
            .map_err(|e| {
                Self::ptx_launch_error(
                    name,
                    grid,
                    TEMPORAL_BLOCK_SIZE,
                    shared_bytes,
                    Some(neuron_count),
                    e,
                )
            })?;
        }

        self.saaq_find_best_walker(&stream, state)
    }

    pub fn reset_temporal_state(&mut self) -> GpuResult<()> {
        if !self.has_context() {
            return Err(GpuError::NoGpu);
        }

        let Some(state) = self.temporal_state.as_mut() else {
            return Ok(());
        };
        if let Some(modules) = self.modules.as_ref() {
            let reset_membrane = modules.get_function("reset_membrane")?;
            let stream = Self::new_stream()?;
            let grid = state.grid;

            unsafe {
                launch!(reset_membrane<<<grid, TEMPORAL_BLOCK_SIZE, TEMPORAL_SHARED_MEM_BYTES, stream>>>(
                    state.membrane.as_device_ptr(),
                    state.neuron_count as i32,
                    0.0f32
                ))
                .map_err(|e| Self::ptx_launch_error(
                    "reset_membrane",
                    grid,
                    TEMPORAL_BLOCK_SIZE,
                    TEMPORAL_SHARED_MEM_BYTES,
                    Some(state.neuron_count),
                    e,
                ))?;
            }

            stream
                .synchronize()
                .map_err(|e| GpuError::LaunchFailed(format!("reset_membrane sync: {e:?}")))?;
        } else {
            state
                .membrane
                .upload(&vec![0.0f32; state.neuron_count])
                .map_err(|e| GpuError::MemoryError(format!("reset membrane upload failed: {e}")))?;
        }

        state
            .refractory
            .upload(&vec![0u32; state.neuron_count])
            .map_err(|e| GpuError::MemoryError(format!("reset refractory upload failed: {e}")))?;
        state
            .spikes_out
            .upload(&vec![0u32; state.neuron_count])
            .map_err(|e| GpuError::MemoryError(format!("reset spikes upload failed: {e}")))?;
        state
            .input_current
            .upload(&vec![0.0f32; state.neuron_count])
            .map_err(|e| {
                GpuError::MemoryError(format!("reset input_current upload failed: {e}"))
            })?;
        state
            .input_spikes
            .upload(&vec![0.0f32; state.n_inputs])
            .map_err(|e| GpuError::MemoryError(format!("reset input_spikes upload failed: {e}")))?;
        state
            .adaptation
            .upload(&vec![0.0f32; state.neuron_count])
            .map_err(|e| GpuError::MemoryError(format!("reset adaptation upload failed: {e}")))?;

        // Reset SAAQ best walker. Partial buffers are overwritten on every SAAQ launch.
        state
            .best_walker
            .upload(&[0u32; 1])
            .map_err(|e| GpuError::MemoryError(format!("reset best_walker upload failed: {e}")))?;

        Ok(())
    }

    pub fn synapse_signature(&self) -> Option<&str> {
        self.temporal_state
            .as_ref()
            .and_then(|state| state.synapse.as_ref())
            .map(|s| s.signature.as_str())
    }

    /// On-device SAAQ reduction: pass 1 emits one partial winner per block, then a single
    /// warp-sized pass 2 reduces those partials to one final best walker.
    /// Launches on `stream` after `gif_step_weighted`; synchronizes before the minimal device read.
    pub(super) fn saaq_find_best_walker(
        &self,
        stream: &Stream,
        state: &TemporalState,
    ) -> GpuResult<u32> {
        let neuron_count = state.neuron_count;
        let kernels = self.kernels()?;
        let first = kernels.get_function("saaq_find_best_walker")?;
        let second = kernels.get_function("saaq_reduce_partials_f16")?;
        let grid = state.grid;
        // SAFETY: pass one writes one score and index per block. Pass two
        // consumes those buffers on the same stream before the host read.
        unsafe {
            launch!(first<<<grid, TEMPORAL_BLOCK_SIZE, 0, stream>>>(
                state.membrane.as_device_ptr(),
                state.adaptation.as_device_ptr(),
                state.saaq_partial_scores.as_device_ptr(),
                state.saaq_partial_walkers.as_device_ptr(),
                neuron_count as i32
            ))
            .map_err(|e| {
                Self::ptx_launch_error(
                    "saaq_find_best_walker",
                    grid,
                    TEMPORAL_BLOCK_SIZE,
                    0,
                    Some(neuron_count),
                    e,
                )
            })?;
            launch!(second<<<1u32, 32u32, 0, stream>>>(
                state.saaq_partial_scores.as_device_ptr(),
                state.saaq_partial_walkers.as_device_ptr(),
                state.best_walker.as_device_ptr(),
                grid as i32
            ))
            .map_err(|e| {
                Self::ptx_launch_error("saaq_reduce_partials_f16", 1, 32, 0, Some(neuron_count), e)
            })?;
        }

        stream
            .synchronize()
            .map_err(|e| GpuError::LaunchFailed(format!("saaq_find_best_walker sync: {e:?}")))?;

        let best = state.best_walker.to_vec()?;
        Ok(best[0])
    }

    fn build_temporal_state(neuron_count: usize) -> GpuResult<TemporalState> {
        let n_inputs = neuron_count; // full connectivity for weighted GIF SNN (sparse can be added later)
        // All temporal kernels take a signed count. SAAQ writes one partial per block.
        let count = i32::try_from(neuron_count)
            .map_err(|_| GpuError::LaunchFailed("temporal neuron count exceeds i32".into()))?;
        let grid = (count as u32).div_ceil(TEMPORAL_BLOCK_SIZE);
        let saaq_partials_len = grid as usize;
        Ok(TemporalState {
            neuron_count,
            grid,
            n_inputs,
            membrane: GpuBuffer::<f32>::from_slice(&vec![0.0f32; neuron_count])?,
            refractory: GpuBuffer::<u32>::from_slice(&vec![0u32; neuron_count])?,
            spikes_out: GpuBuffer::<u32>::from_slice(&vec![0u32; neuron_count])?,
            input_current: GpuBuffer::<f32>::from_slice(&vec![0.0f32; neuron_count])?,
            input_spikes: GpuBuffer::<f32>::from_slice(&vec![0.0f32; n_inputs])?,
            adaptation: GpuBuffer::<f32>::from_slice(&vec![0.0f32; neuron_count])?,
            synapse: None,
            snapshot: GpuBuffer::<f32>::from_slice(&[0.0f32; SNAPSHOT_CHANNELS])?,
            best_walker: GpuBuffer::<u32>::from_slice(&[0u32; 1])?,
            saaq_partial_scores: GpuBuffer::<f32>::from_slice(&vec![0.0f32; saaq_partials_len])?,
            saaq_partial_walkers: GpuBuffer::<u32>::from_slice(&vec![0u32; saaq_partials_len])?,
        })
    }
}
