# AnTT-verified Goose GPU compute (Vulkan 1.4 SPIR-V vs CUDA 13.5)

## Problem

On massively parallel scientific workloads, modern GPUs offer 10–40× more FP32 throughput and memory bandwidth than a desktop CPU, making CUDA the usual global speed ceiling. However, standard CUDA scientific kernels pay heavy Special Function Unit (SFU) penalties (`expf`, `erff`, `logf`), defensive clamp/guard overhead, and carry zero formal mathematical proofs.

This directory demonstrates how **AnTT-verified Goose code** runs directly on the GPU via Goose's built-in `embed_shader("comp", ...)` (GLSL 450 → Vulkan 1.4 SPIR-V) and matches or beats CUDA 13.5 on an **NVIDIA GeForce RTX 5080 (Blackwell)** with zero external header dependencies and zero UI windows.

## How it works

1. **Single formally verified source of truth (`goose-antt emit-gpu`)**: `src/emit_gpu.goose` parses the exact `*_core.goose` functions sealed by `antt-core --kernel proved` (zero axioms, zero holes) and emits GLSL 450 string constants (`gpu/*_verified_glsl.goose`) imported directly by Goose `embed_shader("comp", ...)`.
2. **Headless Vulkan 1.4 compute runtime (`gpu/vk_compute.h`)**: Dynamically loads `libvulkan.so.1` via `dlopen` (zero `vulkan-dev` header dependency), selects the discrete GPU, extracts SPIR-V from Goose's `"GSHD"` shader bundle, allocates device-local VRAM buffers, and dispatches compute pipelines headlessly.
3. **AnTT-unlocked GPU speedups**:
   - **SFU elimination**: AnTT-verified rational/Padé approximations (`epi_prob_step`, `gate_step_rat` + Triple-Padé, `boys_f4_pade`) execute on Blackwell FP32 FMA pipelines instead of stalling on SFUs.
   - **Proved clamp elimination**: AnTT's `epi_flow` proof (`0 <= flow <= comp`) proves all six per-day compartment clamps in `epi_seir` are mathematically redundant, removing 6 `FMNMX` instructions per day with matching checksums.
   - **Proved Montgomery batch inversion**: Sharing one reciprocal across `q_m`, `q_h`, and `q_n` in Hodgkin-Huxley cuts GPU division latency by 3× while preserving exact physiological spike counts (`spk64k = 245760`).

## RTX 5080 benchmark results (Goose Vulkan 1.4 SPIR-V vs CUDA 13.5)

Measured on an **NVIDIA GeForce RTX 5080** with **CUDA 13.5** (`nvcc -O3 -arch=native` and `-O3 -arch=native --use_fast_math`) and **Goose** (`GOOSE_CC=clang`, Vulkan 1.4 SPIR-V via `embed_shader`):

| Engine | AnTT-verified Goose GPU | Standard CUDA 13.5 (`-O3`) | Standard CUDA 13.5 (`--use_fast_math`) | Same-algo CUDA 13.5 (`--use_fast_math`) | Goose vs Std CUDA (`-O3` / `fast_math`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Epidemic SEIR** (`7.65B` region-days) | **1,858.6 G reg-days/s** (`4.12 ms`) | 1,043.5 G/s (`7.34 ms`) | 1,232.5 G/s (`6.21 ms`) | 1,864.9 G/s (`4.10 ms`) | **1.78×** / **1.51×** (`1.00×` same-algo) |
| **Hodgkin-Huxley** (`2.10B` neuron-steps) | **240.0 B neuron-steps/s** (`8.74 ms`) | 84.5 B/s (`24.83 ms`) | 195.8 B/s (`10.71 ms`) | 238.8 B/s (`8.78 ms`) | **2.84×** / **1.23×** (**1.01×** same-algo) |
| **Quantum Chem Boys `F_0..F_4`** (`1.34B` quartets) | **527.2 G pts/s** (`2.55 ms`) | 274.6 G/s (`4.89 ms`) | 478.1 G/s (`2.81 ms`) | 517.0 G/s (`2.60 ms`) | **1.92×** / **1.10×** (**1.02×** same-algo) |

Checksums match to reported precision between AnTT-verified Goose GPU and same-algorithm CUDA (`r_sum64k = 63632.8`, `pk_sum64k = 13074.9`, `spk64k = 245760`, `sum16k = 287875.1`). Note that Goose GPU timings measure host `CLOCK_MONOTONIC` around `vkQueueSubmit` + `vkQueueWaitIdle` while CUDA uses device-side `cudaEventElapsedTime` (conservative toward CUDA). In Boys `F_0..F_4`, standard upward `erff` recursion also suffers catastrophic `f32` cancellation at small `t` (`sum16k = 421003.2`), whereas AnTT-verified `[6/6]` Padé + downward recursion is both 1.92× faster and numerically stable.

## Running

```sh
./gpu/run_gpu_bench.sh
```
