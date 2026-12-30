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
#[cfg(test)]
use cust::launch;
use cust::stream::{Stream, StreamFlags};

mod sat;
mod temporal;

const TEMPORAL_BLOCK_SIZE: u32 = 256;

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
    grid: u32,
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
            let wrong_size = gpu.gif_step_weighted_tick(N + 1).unwrap_err();
            assert!(wrong_size.to_string().contains("resident state has 512"));
            assert_eq!(
                gpu.synapse_signature(),
                Some(if half { "half" } else { "float" })
            );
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
    fn weighted_tick_and_reset_cover_the_partial_ninth_block() -> GpuResult<()> {
        if !GpuContext::is_available() {
            return Ok(());
        }
        const N: usize = 2049;
        let mut gpu = GpuAccelerator::new();
        gpu.ensure_temporal_state(N)?;
        let mut weights = vec![0.; N * N];
        weights[N * N - 1] = 1.;
        gpu.load_synapse_weights_named("tail", &weights)?;
        let mut input = vec![0.; N];
        input[N - 1] = 1.;
        gpu.upload_temporal_input_spikes(&input)?;

        let winner = gpu.gif_step_weighted_tick(N)?;
        assert_eq!(gpu.temporal_spikes_to_vec(N)?[N - 1], 1);
        assert_eq!(winner as usize, N - 1);
        assert!(gpu.temporal_membrane_to_vec(N)?[N - 1] > 0.);
        gpu.reset_temporal_state()?;
        assert_eq!(gpu.temporal_membrane_to_vec(N)?[N - 1], 0.);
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
    fn test_saaq_two_pass_reduction_selects_global_best_and_tie_breaks() -> GpuResult<()> {
        if !GpuContext::is_available() {
            return Ok(());
        }
        // The final neuron contributes a 33rd partial to a one-warp reduction.
        let tail = 32 * TEMPORAL_BLOCK_SIZE as usize;
        let mut gpu = GpuAccelerator::new();
        gpu.ensure_temporal_state(tail + 1)?;
        let stream = GpuAccelerator::new_stream()?;
        let mut membrane = vec![0.; tail + 1];
        membrane[11] = 3.;
        for (score, expected) in [(4.5, tail), (3., 11)] {
            membrane[tail] = score;
            gpu.temporal_state
                .as_mut()
                .unwrap()
                .membrane
                .upload(&membrane)?;
            let best = gpu.saaq_find_best_walker(&stream, gpu.resident_state()?)?;
            assert_eq!(best as usize, expected);
        }
        Ok(())
    }
}
