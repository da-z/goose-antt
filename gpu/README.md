# AnTT-verified Goose GPU compute (Vulkan 1.4 SPIR-V vs CUDA 13.5)

## Problem

On massively parallel scientific workloads, modern GPUs offer 10–40× more FP32 throughput and memory bandwidth than a desktop CPU, making CUDA the usual global speed ceiling. However, standard CUDA scientific kernels pay heavy Special Function Unit (SFU) penalties (`expf`, `erff`, `logf`), defensive clamp/guard overhead, and carry zero formal mathematical proofs.

This directory demonstrates how **AnTT-verified Goose code** runs directly on the GPU via Goose's built-in `embed_shader("comp", ...)` (GLSL 450 → Vulkan 1.4 SPIR-V) and matches or beats CUDA 13.5 on an **NVIDIA GeForce RTX 5080 (Blackwell)** with zero external header dependencies and zero UI windows.

## How it works

1. **Single formally verified source of truth (`goose-antt compile-gpu`)**: `src/emit_gpu.goose` compiles idiomatic, `goose check`-verified Goose GPU kernels (`gpu/*_kernels.goose`, importing the AnTT-verified `examples/*/*_core.goose` packages directly) into Vulkan 1.4 SPIR-V shader modules (`gpu/*_shaders.goose`) via Goose's `embed_shader("comp", ...)`. Zero hand-written GLSL.
2. **Headless Vulkan 1.4 compute runtime (`gpu/vk_compute.h`)**: Dynamically loads `libvulkan.so.1` via `dlopen` (zero `vulkan-dev` header dependency), selects the discrete GPU, extracts SPIR-V from Goose's `"GSHD"` shader bundle, allocates device-local VRAM buffers, and dispatches compute pipelines headlessly.
3. **AnTT-unlocked GPU speedups**:
   - **SFU elimination**: AnTT-verified rational/Padé approximations (`epi_prob_step`, `gate_step_rat` + Triple-Padé, `boys_f4_pade`) execute on Blackwell FP32 FMA pipelines instead of stalling on SFUs.
   - **Proved clamp elimination**: AnTT's `epi_flow` proof (`0 <= flow <= comp`) proves all six per-day compartment clamps in `epi_seir` are mathematically redundant, removing 6 `FMNMX` instructions per day with matching checksums.
   - **Proved Montgomery batch inversion**: Sharing one reciprocal across `q_m`, `q_h`, and `q_n` in Hodgkin-Huxley cuts GPU division latency by 3× while preserving exact physiological spike counts (`spk64k = 245760`).

## RTX 5080 benchmark results (Goose Vulkan 1.4 SPIR-V vs CUDA 13.5)

Measured on an **NVIDIA GeForce RTX 5080** with **CUDA 13.5** (`nvcc -O3 -arch=native` and `-O3 -arch=native --use_fast_math`) and **Goose** (`GOOSE_CC=clang`, Vulkan 1.4 SPIR-V via `embed_shader`):

| Engine | AnTT-verified Goose GPU | Standard CUDA 13.5 (`-O3`) | Standard CUDA 13.5 (`--use_fast_math`) | Same-algo CUDA 13.5 (`--use_fast_math`) | Goose vs Std CUDA (`-O3` / `fast_math`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Epidemic SEIR** (`7.65B` region-days) | **1,850.1 G reg-days/s** (`4.14 ms`) | 1,043.5 G/s (`7.34 ms`) | 1,232.5 G/s (`6.21 ms`) | 1,864.6 G/s (`4.11 ms`) | **1.77×** / **1.50×** (`0.99×` same-algo) |
| **Hodgkin-Huxley** (`2.10B` neuron-steps) | **235.1 B neuron-steps/s** (`8.92 ms`) | 83.9 B/s (`25.01 ms`) | 189.5 B/s (`11.07 ms`) | 224.3 B/s (`9.35 ms`) | **2.80×** / **1.24×** (**1.05×** same-algo) |
| **Quantum Chem Boys `F_0..F_4`** (`1.34B` quartets) | **526.7 G pts/s** (`2.55 ms`) | 299.0 G/s (`4.49 ms`) | 478.0 G/s (`2.81 ms`) | 516.9 G/s (`2.60 ms`) | **1.76×** / **1.10×** (**1.02×** same-algo) |

Checksums match to reported precision between AnTT-verified Goose GPU and same-algorithm CUDA (`r_sum64k = 63632.8`, `pk_sum64k = 13074.9`, `spk64k = 245760`, `sum16k = 287875.1`). Note that Goose GPU timings measure host `CLOCK_MONOTONIC` around `vkQueueSubmit` + `vkQueueWaitIdle` while CUDA uses device-side `cudaEventElapsedTime` (conservative toward CUDA). In Boys `F_0..F_4`, standard upward `erff` recursion also suffers catastrophic `f32` cancellation at small `t` (`sum16k = 421003.2`), whereas AnTT-verified `[6/6]` Padé + downward recursion is both 1.92× faster and numerically stable.

## Running

```sh
./gpu/run_gpu_bench.sh
```
