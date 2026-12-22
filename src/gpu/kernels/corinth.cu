// SPDX-License-Identifier: Apache-2.0 OR MIT
// Compile Myelin's generic kernels once alongside the Corinth extensions.
#include <cuda_fp16.h>
#include <spiking_network.cu>

// ── GIF model constants (match SparseGifHiddenLayer in funnel.rs) ──
#define GIF_LEAK             0.92f
#define GIF_DRIVE_SCALE      0.75f
#define GIF_THRESHOLD_BASE   0.65f
#define GIF_ADAPTATION_SCALE 0.22f
#define GIF_ADAPTATION_DECAY 0.94f
#define GIF_RESET_RATIO      0.35f
#define GIF_ADAPTATION_TERM  0.05f

// ════════════════════════════════════════════════════════════════════
//  project_snapshot_current
//
//  Lightweight projection kernel that maps a 4-channel telemetry snapshot
//  into per-neuron external current for the LIF step.
//
//  Params
//    snapshot      [4]         — gpu_temp, gpu_power, cpu_temp, cpu_power
//    input_current [n_neurons] — projected per-neuron current (output)
//    n_neurons
// ════════════════════════════════════════════════════════════════════
extern "C" __global__
void project_snapshot_current(
    const float* __restrict__ snapshot,
    float* __restrict__ input_current,
    int n_neurons)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_neurons) return;

    float gpu_temp_c = snapshot[0];
    float gpu_power_w = snapshot[1];
    float cpu_temp_c = snapshot[2];
    float cpu_power_w = snapshot[3];

    float temp_norm = fmaxf(-1.0f, fminf(1.0f, (gpu_temp_c - 60.0f) / 30.0f));
    float gpu_power_norm = fmaxf(-1.0f, fminf(1.0f, (gpu_power_w - 220.0f) / 220.0f));
    float cpu_temp_norm = fmaxf(-1.0f, fminf(1.0f, (cpu_temp_c - 60.0f) / 30.0f));
    float cpu_power_norm = fmaxf(-1.0f, fminf(1.0f, (cpu_power_w - 120.0f) / 120.0f));

    float channel;
    switch (tid & 3) {
        case 0:
            channel = temp_norm;
            break;
        case 1:
            channel = gpu_power_norm;
            break;
        case 2:
            channel = cpu_temp_norm;
            break;
        default:
            channel = cpu_power_norm;
            break;
    }

    unsigned int phase_seed = (unsigned int)tid * 1664525u + 1013904223u;
    float phase = ((phase_seed >> 8) & 1023u) / 1023.0f;
    float jitter = (phase - 0.5f) * 0.25f;

    float drive = 0.9f + channel * 0.45f + jitter;
    input_current[tid] = fmaxf(0.0f, drive);
}

// ════════════════════════════════════════════════════════════════════
//  gif_step_weighted
//
//  GIF (Generalized Integrate-and-Fire) neuron update with synaptic weights,
//  per-neuron adaptation state, and dynamic threshold. Matches the CPU
//  SparseGifHiddenLayer::run() logic from funnel.rs for consistency with
//  the 2048-neuron SNN and OLMoE projector.
//
//  Adaptation decays every step; threshold = base + adaptation*scale;
//  on spike: adaptation += 1.0, soft-reset membrane.
//
//  Uses shared memory for input_spikes tile. Refractory is respected.
//  For full temporal loop, input_spikes can come from previous spikes_out.
//
//  Params
//    membrane     [n_neurons]              — read-write membrane potential
//    adaptation   [n_neurons]              — read-write GIF adaptation
//    weights      [n_neurons × n_inputs]   — row-major weight matrix
//    input_spikes [n_inputs]               — binary spike inputs (0.0/1.0)
//    refract      [n_neurons]              — refractory counter
//    spikes_out   [n_neurons]              — output spike flags
//    n_neurons, n_inputs
// ════════════════════════════════════════════════════════════════════
template<typename Weight>
__device__ __forceinline__ void gif_step(
    float* __restrict__        membrane,
    float* __restrict__        adaptation,
    const Weight* __restrict__ weights,
    const float* __restrict__  input_spikes,
    unsigned int* __restrict__ refract,
    unsigned int* __restrict__ spikes_out,
    int n_neurons,
    int n_inputs)
{
    extern __shared__ float s_inputs[];

    // Each block receives n_inputs * sizeof(float) dynamic shared bytes.
    // All threads must reach the barrier, even on a partial output block.
    for (int i = threadIdx.x; i < n_inputs; i += blockDim.x)
        s_inputs[i] = input_spikes[i];
    __syncthreads();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_neurons) return;

    unsigned int ref = refract[tid];
    float v = membrane[tid];
    float a = adaptation[tid];
    unsigned int spike = 0u;

    if (ref > 0u) {
        v = LIF_RESET;
        refract[tid] = ref - 1u;
        adaptation[tid] = a * GIF_ADAPTATION_DECAY;  // decay even during refractory
    } else {
        a *= GIF_ADAPTATION_DECAY;

        const Weight* w_row = weights + (long)tid * n_inputs;
        float drive = 0.0f;
        for (int j = 0; j < n_inputs; ++j)
            drive = fmaf(static_cast<float>(w_row[j]), s_inputs[j], drive);

        v = v * GIF_LEAK + drive * GIF_DRIVE_SCALE - a * GIF_ADAPTATION_TERM;

        float threshold = GIF_THRESHOLD_BASE + a * GIF_ADAPTATION_SCALE;
        if (v >= threshold) {
            spike = 1u;
            v -= threshold * GIF_RESET_RATIO;
            a += 1.0f;
            refract[tid] = (unsigned int)LIF_REFRACT_TICK;
        }
        adaptation[tid] = a;
    }

    membrane[tid]   = v;
    spikes_out[tid] = spike;
}

extern "C" __global__
void gif_step_weighted(
    float* __restrict__        membrane,
    float* __restrict__        adaptation,
    const float* __restrict__  weights,
    const float* __restrict__  input_spikes,
    unsigned int* __restrict__ refract,
    unsigned int* __restrict__ spikes_out,
    int n_neurons,
    int n_inputs)
{
    gif_step(membrane, adaptation, weights, input_spikes, refract, spikes_out, n_neurons, n_inputs);
}

extern "C" __global__
void gif_step_weighted_f16(
    float* __restrict__        membrane,
    float* __restrict__        adaptation,
    const half* __restrict__   weights,
    const float* __restrict__  input_spikes,
    unsigned int* __restrict__ refract,
    unsigned int* __restrict__ spikes_out,
    int n_neurons,
    int n_inputs)
{
    gif_step(membrane, adaptation, weights, input_spikes, refract, spikes_out, n_neurons, n_inputs);
}

// Retain the legacy single-launch symbol. Myelin's STDP uses two launches.
// ════════════════════════════════════════════════════════════════════
//  stdp_update
//
//  Pairwise STDP weight update:
//    If post spiked:  dw += A+ * exp(-|dt| / tau)  (LTP)
//    If pre  spiked:  dw -= A- * exp(-|dt| / tau)  (LTD)
//
//  Weights are clamped to [W_MIN, W_MAX] after each update.
//
//  Params
//    weights       [n_post × n_pre]  — synaptic weight matrix (row-major)
//    pre_spikes    [n_pre]           — binary pre-synaptic spike flags
//    post_spikes   [n_post]          — binary post-synaptic spike flags
//    pre_traces    [n_pre]           — pre-synaptic eligibility traces
//    post_traces   [n_post]          — post-synaptic eligibility traces
//    n_post, n_pre
//    dt_ms         — time elapsed since last pair event (ms)
// ════════════════════════════════════════════════════════════════════
extern "C" __global__
void stdp_update(
    float* __restrict__       weights,
    const float* __restrict__ pre_spikes,
    const float* __restrict__ post_spikes,
    float* __restrict__       pre_traces,
    float* __restrict__       post_traces,
    int n_post,
    int n_pre,
    float dt_ms)
{
    int post = blockIdx.y * blockDim.y + threadIdx.y;
    int pre  = blockIdx.x * blockDim.x + threadIdx.x;
    if (post >= n_post || pre >= n_pre) return;

    float decay = __expf(-dt_ms / STDP_TAU);

    float pre_tr  = fmaf(decay, pre_traces[pre],  pre_spikes[pre]);
    float post_tr = fmaf(decay, post_traces[post], post_spikes[post]);

    if (threadIdx.y == 0) {
        pre_traces[pre] = pre_tr;
    }
    if (threadIdx.x == 0) {
        post_traces[post] = post_tr;
    }

    long idx = (long)post * n_pre + pre;
    float w = weights[idx];

    float ps = post_spikes[post];
    float prs = pre_spikes[pre];

    w += STDP_A_PLUS  * ps  * pre_tr;
    w -= STDP_A_MINUS * prs * post_tr;

    w = fmaxf(STDP_W_MIN, fminf(STDP_W_MAX, w));
    weights[idx] = w;
}

// ════════════════════════════════════════════════════════════════════
//  saaq_find_best_walker
//
//  On-device SAAQ (Spiking Activity and Adaptive Quantization) pass 1 reduction.
//  Computes per-neuron score = membrane[tid] - (GIF_ADAPTATION_SCALE * adaptation[tid])
//  and finds one winning `(score, walker)` pair per block.
//
//  Launched with one thread per neuron, rounded up to full 256-thread blocks.
//  Uses warp-level max reduction (no atomics, no shared mem beyond warp). The
//  block winner is written to a per-block partial buffer indexed by blockIdx.x.
//
//  The pipeline now stays entirely in VRAM after initial latent DMA.
//  Rust downloads only this 4-byte result per tick for telemetry/CSV.
//
//  Params
//    membrane          [n_neurons] — GIF membrane potentials
//    adaptation        [n_neurons] — GIF adaptation state
//    partial_scores    [gridDim.x] — output: best score per block
//    partial_walkers   [gridDim.x] — output: best walker per block
//    n_neurons
// ════════════════════════════════════════════════════════════════════
extern "C" __global__
__launch_bounds__(256)
void saaq_find_best_walker(
    const float* __restrict__ membrane,
    const float* __restrict__ adaptation,
    float* __restrict__ partial_scores,
    unsigned int* __restrict__ partial_walkers,
    int n_neurons)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float my_score = -1e30f;  // sentinel for max reduction
    int my_walker = 0;

    if (tid < n_neurons) {
        float score = membrane[tid] - (GIF_ADAPTATION_SCALE * adaptation[tid]);
        my_score = score;
        my_walker = tid;
    }

    // Warp-level max reduction (argmax on score, tie-break by lower walker idx)
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other_score = __shfl_down_sync(0xffffffffu, my_score, offset);
        int other_walker = __shfl_down_sync(0xffffffffu, my_walker, offset);
        if (other_score > my_score || (other_score == my_score && other_walker < my_walker)) {
            my_score = other_score;
            my_walker = other_walker;
        }
    }

    // Block-level reduction using shared memory (8 warps max for 256 threads)
    int lane = threadIdx.x & (WARP_SIZE - 1);
    int warp_id = threadIdx.x / WARP_SIZE;
    int n_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;

    __shared__ float s_scores[32];
    __shared__ int s_walkers[32];

    if (lane == 0) {
        s_scores[warp_id] = my_score;
        s_walkers[warp_id] = my_walker;
    }
    __syncthreads();

    if (warp_id == 0) {
        float bscore = (threadIdx.x < n_warps) ? s_scores[lane] : -1e30f;
        int bwalker = (threadIdx.x < n_warps) ? s_walkers[lane] : 0;

        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            float other_score = __shfl_down_sync(0xffffffffu, bscore, offset);
            int other_walker = __shfl_down_sync(0xffffffffu, bwalker, offset);
            if (other_score > bscore || (other_score == bscore && other_walker < bwalker)) {
                bscore = other_score;
                bwalker = other_walker;
            }
        }

        if (threadIdx.x == 0) {
            partial_scores[blockIdx.x] = bscore;
            partial_walkers[blockIdx.x] = (unsigned int)bwalker;
        }
    }
}

// ════════════════════════════════════════════════════════════════════
//  saaq_reduce_partials_f16
//
//  On-device SAAQ pass 2 reduction. Consumes the per-block partial winners
//  emitted by saaq_find_best_walker and writes a single global best walker.
//
//  Launched with <<<1, 32>>>. Each lane reduces its share of the partials
//  before the warp reduction, including grids larger than 32 blocks.
//
//  Params
//    partial_scores    [n_partials] — per-block best score
//    partial_walkers   [n_partials] — per-block best walker
//    best_walker_out   [1]          — output: final best walker index
//    n_partials
// ════════════════════════════════════════════════════════════════════
extern "C" __global__
__launch_bounds__(32)
void saaq_reduce_partials_f16(
    const float* __restrict__ partial_scores,
    const unsigned int* __restrict__ partial_walkers,
    unsigned int* __restrict__ best_walker_out,
    int n_partials)
{
    int lane = threadIdx.x;
    float my_score = -1e30f;
    int my_walker = 0;

    for (int i = lane; i < n_partials; i += WARP_SIZE) {
        // Blocks are ordered by neuron index, so the first equal score wins.
        float score = partial_scores[i];
        if (i == lane || score > my_score) {
            my_score = score;
            my_walker = (int)partial_walkers[i];
        }
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other_score = __shfl_down_sync(0xffffffffu, my_score, offset);
        int other_walker = __shfl_down_sync(0xffffffffu, my_walker, offset);
        if (other_score > my_score || (other_score == my_score && other_walker < my_walker)) {
            my_score = other_score;
            my_walker = other_walker;
        }
    }

    if (lane == 0) {
        best_walker_out[0] = (unsigned int)my_walker;
    }
}
