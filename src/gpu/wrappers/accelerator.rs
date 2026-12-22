// SPDX-License-Identifier: Apache-2.0 OR MIT
// ════════════════════════════════════════════════════════════════════
//  gpu/accelerator.rs — High-level GPU accelerator facade
//
//  GpuAccelerator bundles the CUDA context, loaded PTX modules, and
//  convenience launchers for the neuro-spike kernel set.
//
//  When no GPU is present the struct can still be constructed in
//  "stub" mode — all kernel calls return GpuError::NoGpu so the
//  caller can fall back to the CPU engine gracefully.
// ════════════════════════════════════════════════════════════════════

use super::context::GpuContext;
use super::error::{GpuError, GpuResult};
use super::kernel::KernelModule;
use super::memory::GpuBuffer;
use super::sentry_capture::{LaunchContext, LaunchType, capture_launch_failure};
use crate::types::TelemetrySnapshot;
use cust::launch;
use cust::stream::{Stream, StreamFlags};

const SATSOLVER_BLOCK_SIZE: u32 = 256;
const SATSOLVER_SHARED_MEM_BYTES: u32 = 0;
const TEMPORAL_BLOCK_SIZE: u32 = 256;
const TEMPORAL_GRID_SIZE: u32 = 8; // 8 * 256 = 2048 exact for Blackwell alignment (N_NEURONS)
const TEMPORAL_SHARED_MEM_BYTES: u32 = 0;
const SNAPSHOT_CHANNELS: usize = 4;

enum SynapseWeights {
    F32(GpuBuffer<f32>),
    F16(GpuBuffer<u16>),
}

struct ResidentSynapse {
    signature: String,
    weights: SynapseWeights,
}

struct TemporalState {
    neuron_count: usize,
    n_inputs: usize,
    membrane: GpuBuffer<f32>,
    refractory: GpuBuffer<u32>,
    spikes_out: GpuBuffer<u32>,
    input_current: GpuBuffer<f32>,
    input_spikes: GpuBuffer<f32>,
    adaptation: GpuBuffer<f32>,
    synapse: Option<ResidentSynapse>,
    snapshot: GpuBuffer<f32>,
    best_walker: GpuBuffer<u32>, // persistent 1-element for SAAQ on-device reduction
    saaq_partial_scores: GpuBuffer<f32>,
    saaq_partial_walkers: GpuBuffer<u32>,
}

/// Facade that owns a CUDA context and the compiled PTX modules.
pub struct GpuAccelerator {
    temporal_state: Option<TemporalState>,
    /// `None` when PTX modules failed to load.
    modules: Option<KernelModule>,
    /// `None` when running in CPU-only / stub mode. Keep this field last so
    /// device buffers and modules are dropped before the CUDA context.
    _ctx: Option<GpuContext>,
}

impl GpuAccelerator {
    fn ptx_launch_error(
        kernel_name: &str,
        grid: u32,
        block: u32,
        shared_mem: u32,
        neuron_count: Option<usize>,
        error: impl std::fmt::Debug,
    ) -> GpuError {
        let context = LaunchContext {
            kernel_name: kernel_name.to_string(),
            launch_type: LaunchType::PtxFatbin,
            grid: (grid, 1, 1),
            block: (block, 1, 1),
            shared_mem,
            neuron_count,
        };
        let gpu_error = GpuError::LaunchFailed(format!("{kernel_name} launch: {error:?}"));
        capture_launch_failure(context, &gpu_error, None);
        gpu_error
    }

    /// Attempt to initialise GPU.  Returns a stub if no device is available.
    ///
    /// A `gpu_stub` build never keeps a driver context. Empty fatbins cannot
    /// execute, so readiness stays false even when the host has a working driver.
    pub fn new() -> Self {
        if cfg!(gpu_stub) {
            eprintln!("[GPU] gpu-stub build: GPU execution is unavailable");
            return Self {
                temporal_state: None,
                modules: None,
                _ctx: None,
            };
        }
        match GpuContext::init() {
            Ok(ctx) => match KernelModule::load() {
                Ok(modules) => Self {
                    temporal_state: None,
                    modules: Some(modules),
                    _ctx: Some(ctx),
                },
                Err(e) => {
                    eprintln!("[GPU] PTX load failed (CPU fallback): {}", e);
                    Self {
                        temporal_state: None,
                        modules: None,
                        _ctx: Some(ctx),
                    }
                }
            },
            Err(e) => {
                eprintln!("[GPU] No CUDA device (CPU fallback): {}", e);
                Self {
                    temporal_state: None,
                    modules: None,
                    _ctx: None,
                }
            }
        }
    }

    fn has_context(&self) -> bool {
        !cfg!(gpu_stub) && self._ctx.is_some()
    }

    /// Every launch needs both the context and the loaded fatbins.
    pub fn is_ready(&self) -> bool {
        if cfg!(gpu_stub) {
            return false;
        }
        self._ctx.is_some() && self.modules.is_some()
    }

    /// Borrow the loaded kernel module, or return an error.
    pub fn kernels(&self) -> GpuResult<&KernelModule> {
        self.modules.as_ref().ok_or(GpuError::NoGpu)
    }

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
        let grid = Self::ceil_div_u32(neuron_count as u32, TEMPORAL_BLOCK_SIZE);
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
        let grid = Self::ceil_div_u32(neuron_count as u32, TEMPORAL_BLOCK_SIZE);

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

    pub fn temporal_spikes_to_vec(&self, neuron_count: usize) -> GpuResult<Vec<u32>> {
        if !self.has_context() {
            return Err(GpuError::NoGpu);
        }
        let state = self
            .temporal_state
            .as_ref()
            .ok_or_else(|| GpuError::MemoryError("temporal state not initialised".into()))?;
        Self::expect_len("temporal spikes", state.spikes_out.len(), neuron_count)?;
        state.spikes_out.to_vec()
    }

    pub fn temporal_membrane_to_vec(&self, neuron_count: usize) -> GpuResult<Vec<f32>> {
        if !self.has_context() {
            return Err(GpuError::NoGpu);
        }
        let state = self
            .temporal_state
            .as_ref()
            .ok_or_else(|| GpuError::MemoryError("temporal state not initialised".into()))?;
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
        self.ensure_temporal_state(neuron_count)?;

        let state = self
            .temporal_state
            .as_mut()
            .ok_or_else(|| GpuError::MemoryError("temporal state not initialised".into()))?;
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
        let gif_step = self
            .modules
            .as_ref()
            .ok_or(GpuError::NoGpu)?
            .get_function(name)?;
        let stream = Self::new_stream()?;
        let grid = TEMPORAL_GRID_SIZE;
        let shared_bytes = (state.n_inputs * size_of::<f32>()) as u32;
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

        // Immediately launch SAAQ reduction on same stream (no intermediate sync).
        // This kills the Rust for-loop over 2048 values. Only 4-byte result downloaded.
        self.saaq_find_best_walker(&stream, neuron_count)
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
            // Hardcoded Blackwell alignment for 2048 neurons
            let grid = TEMPORAL_GRID_SIZE;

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

    /// Copy the best SAT walker assignment into `output`.
    ///
    /// Blocks until the assignment has been written to `output`.
    pub fn satsolver_extract(
        &self,
        assignment: &GpuBuffer<u8>,
        best_walker: &GpuBuffer<i32>,
        output: &mut GpuBuffer<u8>,
        n_vars: i32,
        n_walkers: i32,
    ) -> GpuResult<()> {
        if n_vars < 0 {
            return Err(GpuError::LaunchFailed(format!(
                "satsolver_extract: n_vars must be >= 0, got {n_vars}"
            )));
        }
        if n_walkers <= 0 {
            return Err(GpuError::LaunchFailed(format!(
                "satsolver_extract: n_walkers must be > 0, got {n_walkers}"
            )));
        }
        if n_vars == 0 {
            return Ok(());
        }

        let n_vars = n_vars as usize;
        let n_walkers_usize = n_walkers as usize;
        Self::expect_len(
            "assignment",
            assignment.len(),
            n_walkers_usize.saturating_mul(n_vars),
        )?;
        Self::expect_len("best_walker", best_walker.len(), 1)?;
        Self::expect_len("output", output.len(), n_vars)?;

        let kernels = self.kernels()?;
        let satsolver_extract = kernels.get_function("satsolver_extract")?;
        let stream = Self::new_stream()?;
        let grid = Self::ceil_div_u32(n_vars as u32, SATSOLVER_BLOCK_SIZE);
        let block = SATSOLVER_BLOCK_SIZE;

        unsafe {
            launch!(satsolver_extract<<<grid, block, SATSOLVER_SHARED_MEM_BYTES, stream>>>(
                assignment.as_device_ptr(),
                best_walker.as_device_ptr(),
                output.as_device_ptr(),
                n_vars as i32,
                n_walkers,
            ))
            .map_err(|e| {
                Self::ptx_launch_error(
                    "satsolver_extract",
                    grid,
                    block,
                    SATSOLVER_SHARED_MEM_BYTES,
                    None,
                    e,
                )
            })?;
        }

        stream
            .synchronize()
            .map_err(|e| GpuError::LaunchFailed(format!("satsolver_extract sync: {e:?}")))?;
        Ok(())
    }

    /// On-device SAAQ reduction: pass 1 emits one partial winner per block, then a single
    /// warp-sized pass 2 reduces those partials to one final best walker.
    /// Launches on `stream` after `gif_step_weighted`; synchronizes before the minimal device read.
    fn saaq_find_best_walker(&mut self, stream: &Stream, neuron_count: usize) -> GpuResult<u32> {
        self.ensure_temporal_state(neuron_count)?;

        let state = self
            .temporal_state
            .as_mut()
            .ok_or_else(|| GpuError::MemoryError("temporal state not initialised".into()))?;

        let adaptation_scale = 0.22f32; // matches GIF_ADAPTATION_SCALE in corinth.cu

        let kernels = self.modules.as_ref().ok_or(GpuError::NoGpu)?;
        let first = kernels.get_function("saaq_find_best_walker")?;
        let second = kernels.get_function("saaq_reduce_partials_f16")?;
        let grid = TEMPORAL_GRID_SIZE;
        // SAFETY: pass one writes one score and index per block. Pass two
        // consumes those buffers on the same stream before the host read.
        unsafe {
            launch!(first<<<grid, TEMPORAL_BLOCK_SIZE, 0, stream>>>(
                state.membrane.as_device_ptr(),
                state.adaptation.as_device_ptr(),
                state.saaq_partial_scores.as_device_ptr(),
                state.saaq_partial_walkers.as_device_ptr(),
                neuron_count as i32,
                adaptation_scale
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

    /// Recompute SAT clause flags and reduce scores to one `(best_score, best_walker)`
    /// pair using the two-pass atomics-free CUDA path.
    ///
    /// `best_score` and `best_walker` must each be length 1. Intermediate per-block
    /// partial buffers are allocated internally using `grid.x = ceil_div(n_walkers, 256)`.
    #[allow(clippy::too_many_arguments)]
    pub fn satsolver_aux_reduce_best(
        &self,
        assignment: &GpuBuffer<u8>,
        sat_flags: &mut GpuBuffer<u8>,
        scores: &GpuBuffer<i32>,
        best_score: &mut GpuBuffer<i32>,
        best_walker: &mut GpuBuffer<i32>,
        clauses: &GpuBuffer<i32>,
        n_walkers: i32,
        n_vars: i32,
        n_clauses: i32,
        clause_len: i32,
    ) -> GpuResult<()> {
        if n_walkers <= 0 {
            return Err(GpuError::LaunchFailed(format!(
                "satsolver_aux_reduce_best: n_walkers must be > 0, got {n_walkers}"
            )));
        }
        if n_vars < 0 {
            return Err(GpuError::LaunchFailed(format!(
                "satsolver_aux_reduce_best: n_vars must be >= 0, got {n_vars}"
            )));
        }
        if n_clauses < 0 {
            return Err(GpuError::LaunchFailed(format!(
                "satsolver_aux_reduce_best: n_clauses must be >= 0, got {n_clauses}"
            )));
        }
        if clause_len < 0 {
            return Err(GpuError::LaunchFailed(format!(
                "satsolver_aux_reduce_best: clause_len must be >= 0, got {clause_len}"
            )));
        }

        let n_walkers_usize = n_walkers as usize;
        let n_vars_usize = n_vars as usize;
        let n_clauses_usize = n_clauses as usize;
        let clause_len_usize = clause_len as usize;

        Self::expect_len(
            "assignment",
            assignment.len(),
            n_walkers_usize.saturating_mul(n_vars_usize),
        )?;
        Self::expect_len(
            "sat_flags",
            sat_flags.len(),
            n_walkers_usize.saturating_mul(n_clauses_usize),
        )?;
        Self::expect_len("scores", scores.len(), n_walkers_usize)?;
        Self::expect_len("best_score", best_score.len(), 1)?;
        Self::expect_len("best_walker", best_walker.len(), 1)?;
        Self::expect_len(
            "clauses",
            clauses.len(),
            n_clauses_usize.saturating_mul(clause_len_usize),
        )?;

        let kernels = self.kernels()?;
        let satsolver_aux_update = kernels.get_function("satsolver_aux_update")?;
        let satsolver_best_reduce_pass2 = kernels.get_function("satsolver_best_reduce_pass2")?;
        let stream = Self::new_stream()?;
        let grid_x = Self::ceil_div_u32(n_walkers as u32, SATSOLVER_BLOCK_SIZE);
        let block = SATSOLVER_BLOCK_SIZE;
        let partial_len = grid_x as usize;
        let partial_scores = GpuBuffer::<i32>::alloc(partial_len)?;
        let partial_walkers = GpuBuffer::<i32>::alloc(partial_len)?;

        unsafe {
            launch!(satsolver_aux_update<<<grid_x, block, SATSOLVER_SHARED_MEM_BYTES, stream>>>(
                assignment.as_device_ptr(),
                sat_flags.as_device_ptr(),
                scores.as_device_ptr(),
                partial_scores.as_device_ptr(),
                partial_walkers.as_device_ptr(),
                clauses.as_device_ptr(),
                n_walkers,
                n_vars,
                n_clauses,
                clause_len,
            ))
            .map_err(|e| {
                Self::ptx_launch_error(
                    "satsolver_aux_update",
                    grid_x,
                    block,
                    SATSOLVER_SHARED_MEM_BYTES,
                    None,
                    e,
                )
            })?;

            launch!(satsolver_best_reduce_pass2<<<1u32, block, SATSOLVER_SHARED_MEM_BYTES, stream>>>(
                partial_scores.as_device_ptr(),
                partial_walkers.as_device_ptr(),
                best_score.as_device_ptr(),
                best_walker.as_device_ptr(),
                partial_len as i32,
            ))
            .map_err(|e| Self::ptx_launch_error(
                "satsolver_best_reduce_pass2",
                1,
                block,
                SATSOLVER_SHARED_MEM_BYTES,
                None,
                e,
            ))?;
        }

        stream.synchronize().map_err(|e| {
            GpuError::LaunchFailed(format!("satsolver_aux_reduce_best sync: {e:?}"))
        })?;
        Ok(())
    }

    fn new_stream() -> GpuResult<Stream> {
        Stream::new(StreamFlags::DEFAULT, None)
            .map_err(|e| GpuError::LaunchFailed(format!("stream creation failed: {e:?}")))
    }

    fn expect_len(name: &str, actual: usize, minimum: usize) -> GpuResult<()> {
        if actual < minimum {
            return Err(GpuError::MemoryError(format!(
                "{name} too small: need at least {minimum} elements, got {actual}"
            )));
        }
        Ok(())
    }

    fn ceil_div_u32(value: u32, divisor: u32) -> u32 {
        value.div_ceil(divisor)
    }

    fn build_temporal_state(neuron_count: usize) -> GpuResult<TemporalState> {
        let n_inputs = neuron_count; // full connectivity for weighted GIF SNN (sparse can be added later)
        let saaq_partials_len = TEMPORAL_GRID_SIZE as usize;
        Ok(TemporalState {
            neuron_count,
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

    #[cfg(test)]
    pub(crate) fn new_stub_for_tests() -> Self {
        Self {
            _ctx: None,
            modules: None,
            temporal_state: None,
        }
    }
}

impl Default for GpuAccelerator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::wrappers::context::GpuContext;

    #[cfg(gpu_stub)]
    #[test]
    fn gpu_stub_is_ready_is_false_even_with_a_driver() {
        let accelerator = GpuAccelerator::new();
        assert!(
            !accelerator.is_ready(),
            "gpu_stub must not report GPU readiness"
        );
        assert!(accelerator.kernels().is_err());
    }

    #[test]
    fn weighted_ticks_preserve_spikes_and_saaq_winners_for_both_precisions() -> GpuResult<()> {
        if !GpuContext::is_available() {
            return Ok(());
        }
        let mut gpu = GpuAccelerator::new();
        assert!(gpu.is_ready(), "driver present but kernels unavailable");
        const N: usize = 512;
        gpu.ensure_temporal_state(N)?;
        let mut weights = vec![0u16; N * N];
        weights[3 * N] = 0x3c00; // 1.0
        weights[401 * N] = 0x3800; // 0.5
        let mut input = vec![0.; N];
        input[0] = 1.;
        for half in [false, true] {
            gpu.reset_temporal_state()?;
            if half {
                gpu.load_synapse_weights_f16_registered("half", &weights)?;
            } else {
                let floats: Vec<_> = weights
                    .iter()
                    .copied()
                    .map(engram_parser::f16_bits_to_f32)
                    .collect();
                gpu.load_synapse_weights_named("float", &floats)?;
            }
            gpu.upload_temporal_input_spikes(&input)?;
            // Recorded on the previous C ABI launch path at 60a671e.
            // Two live rows, in different blocks, plus a zero-drive tie.
            for (winner, spike3, spike401, v3, v401) in [
                (401, 1, 0, 0x3f05c290, 0x3ec00000),
                (401, 0, 1, 0, 0x3efc28f7),
                (0, 0, 0, 0, 0),
                (3, 0, 0, 0x3f355e58, 0),
                (3, 1, 0, 0x3f899e1f, 0x3eaabcaf),
                (401, 0, 0, 0, 0x3f248ba3),
            ] {
                assert_eq!(gpu.gif_step_weighted_tick(N)?, winner);
                let spikes = gpu.temporal_spikes_to_vec(N)?;
                assert_eq!((spikes[3], spikes[401]), (spike3, spike401));
                let v = gpu.temporal_membrane_to_vec(N)?;
                assert!((v[3] - f32::from_bits(v3)).abs() < 1e-6);
                assert!((v[401] - f32::from_bits(v401)).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn myelin_lif_matches_host_across_refractory_ticks() -> GpuResult<()> {
        if !GpuContext::is_available() {
            return Ok(());
        }
        let mut gpu = GpuAccelerator::new();
        let current = [0.25, -0.5, 1.25, 0.75];
        let mut membrane = [0.; 4];
        let mut refractory = [0; 4];
        gpu.ensure_temporal_state(4)?;
        gpu.temporal_state
            .as_mut()
            .unwrap()
            .input_current
            .upload(&current)?;
        for _ in 0..6 {
            let spikes = myelin_accelerator::oracle::lif_step_oracle(
                &mut membrane,
                &current,
                &mut refractory,
            );
            gpu.lif_step_tick(4)?;
            assert_eq!(gpu.temporal_spikes_to_vec(4)?, spikes);
            for (got, expected) in gpu.temporal_membrane_to_vec(4)?.iter().zip(membrane) {
                assert!((got - expected).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn myelin_sat_reduction_and_extraction_match_host() -> GpuResult<()> {
        if !GpuContext::is_available() {
            return Ok(());
        }
        use myelin_accelerator::oracle::{
            satsolver_aux_reduce_best_oracle, satsolver_extract_oracle,
        };
        let gpu = GpuAccelerator::new();
        let mut scores = [10; 257];
        scores[256] = 1;
        let bits = (0..514).map(|i| (i % 3 == 0) as u8).collect::<Vec<_>>();
        let clauses = [0, 2, 1, 3];
        let expected = satsolver_aux_reduce_best_oracle(&bits, &scores, &clauses, 257, 2, 2, 2);
        let assignment = GpuBuffer::from_slice(&bits)?;
        let mut flags = GpuBuffer::<u8>::alloc(514)?;
        let mut best = GpuBuffer::<i32>::alloc(1)?;
        let mut walker = GpuBuffer::<i32>::alloc(1)?;
        gpu.satsolver_aux_reduce_best(
            &assignment,
            &mut flags,
            &GpuBuffer::from_slice(&scores)?,
            &mut best,
            &mut walker,
            &GpuBuffer::from_slice(&clauses)?,
            257,
            2,
            2,
            2,
        )?;
        assert_eq!(flags.to_vec()?, expected.sat_flags);
        assert_eq!(best.to_vec()?, [expected.best_score]);
        assert_eq!(walker.to_vec()?, [expected.best_walker]);
        let mut output = GpuBuffer::<u8>::alloc(2)?;
        gpu.satsolver_extract(&assignment, &walker, &mut output, 2, 257)?;
        assert_eq!(
            output.to_vec()?,
            satsolver_extract_oracle(&bits, expected.best_walker, 2, 257)
        );
        Ok(())
    }

    #[test]
    fn myelin_cosine_matches_host_for_opposite_and_zero_vectors() -> GpuResult<()> {
        if !GpuContext::is_available() {
            return Ok(());
        }
        use myelin_accelerator::oracle::{COSINE_ABS_TOL, cosine_similarity_batched_oracle};
        let gpu = GpuAccelerator::new();
        let kernel = gpu.kernels()?.get_function("cosine_similarity_batched")?;
        let queries = [1., -1., 0.];
        let keys = [1., -1., 0., -1., 1., 0., 0., 0., 0.];
        let expected = cosine_similarity_batched_oracle(&queries, &keys, 1, 3, 3);
        let q = GpuBuffer::from_slice(&queries)?;
        let k = GpuBuffer::from_slice(&keys)?;
        let out = GpuBuffer::<f32>::alloc(3)?;
        let stream = GpuAccelerator::new_stream()?;
        // SAFETY: one full warp per key, three scores, all buffers live through sync.
        unsafe {
            launch!(kernel<<<3u32, 32u32, 0, stream>>>(
                q.as_device_ptr(), k.as_device_ptr(), out.as_device_ptr(), 1i32, 3i32, 3i32
            ))
            .unwrap();
        }
        stream.synchronize().unwrap();
        for (got, want) in out.to_vec()?.iter().zip(expected) {
            assert!((got - want).abs() < COSINE_ABS_TOL);
        }
        Ok(())
    }

    #[test]
    fn test_temporal_state_requires_gpu() {
        let mut accelerator = GpuAccelerator::new_stub_for_tests();
        let err = accelerator.ensure_temporal_state(2048).unwrap_err();
        assert!(matches!(err, GpuError::NoGpu));
    }

    #[test]
    // The gpu module is gated on `cuda` at the crate root, so a
    // `cfg_attr(not(feature = "cuda"), ...)` here could never fire. The
    // runtime `is_available()` check below is the real guard.
    fn test_saaq_two_pass_reduction_selects_global_best_and_tie_breaks() {
        if !GpuContext::is_available() {
            return;
        }

        let mut accelerator = GpuAccelerator::new();
        if !accelerator.is_ready() {
            eprintln!("Skipping SAAQ ignored test because GPU accelerator is not fully ready");
            return;
        }

        let neuron_count = (TEMPORAL_GRID_SIZE * TEMPORAL_BLOCK_SIZE) as usize;
        accelerator
            .ensure_temporal_state(neuron_count)
            .expect("temporal state should allocate");

        let mut membrane = vec![0.0f32; neuron_count];
        let mut adaptation = vec![0.0f32; neuron_count];
        membrane[17] = 2.0;
        membrane[5 * TEMPORAL_BLOCK_SIZE as usize + 9] = 4.5;

        {
            let state = accelerator
                .temporal_state
                .as_mut()
                .expect("temporal state should exist");
            state
                .membrane
                .upload(&membrane)
                .expect("membrane upload should succeed");
            state
                .adaptation
                .upload(&adaptation)
                .expect("adaptation upload should succeed");
        }

        let stream = GpuAccelerator::new_stream().expect("stream should create");
        let best = accelerator
            .saaq_find_best_walker(&stream, neuron_count)
            .expect("SAAQ reduction should succeed");
        assert_eq!(best, 5 * TEMPORAL_BLOCK_SIZE + 9);

        // Synchronize stream to ensure first reduction completes
        stream
            .synchronize()
            .expect("stream synchronization should succeed");

        membrane.fill(0.0);
        adaptation.fill(0.0);
        membrane[11] = 3.0;
        membrane[3 * TEMPORAL_BLOCK_SIZE as usize + 4] = 3.0;

        // Re-upload cleared values to ensure GPU memory is reset
        {
            let state = accelerator
                .temporal_state
                .as_mut()
                .expect("temporal state should exist");
            state
                .membrane
                .upload(&membrane)
                .expect("membrane upload should succeed");
            state
                .adaptation
                .upload(&adaptation)
                .expect("adaptation upload should succeed");
        }

        let stream = GpuAccelerator::new_stream().expect("stream should create");
        let tie_best = accelerator
            .saaq_find_best_walker(&stream, neuron_count)
            .expect("SAAQ reduction should succeed");
        assert_eq!(tie_best, 11);
    }
}
