# goose-antt

> [!WARNING]
> **Experimental project:** `goose-antt` is under active development. APIs, file layouts, CLI flags, and behavior may change without notice. It is not intended for production use.

Formal verification bridge and GPU compute shader compiler for [Goose](https://github.com/aardappel/goose) and [AnTT](https://github.com/anthropics/rattle). It proves pure-Goose contracts with zero axioms in `antt-core`, checks GPU safety properties statically, and compiles Goose compute kernels into Vulkan 1.4 SPIR-V or native Apple Silicon Metal MSL without hand-written shaders.

This repository contains the core toolchain, AnTT logic library, static GPU safety checker, and headless compute runtimes so downstream projects (`llama.goose`, `honk`, and `goose-antt-examples`) can import it as a Goose package or git submodule. The 51 verified examples, 442 zero-axiom proofs, CPU/GPU benchmarks, and charts live in [da-z/goose-antt-examples](https://github.com/da-z/goose-antt-examples).

## Quick start

### Import the GPU runtime as a Goose package

To use the headless Vulkan 1.4 and native Apple Silicon Metal runtime without git submodules, import `vk_compute` directly:

```goose
import vk_compute from "da-z/goose-antt@v0.1.10";
```

Goose fetches the package into `~/.goose/pkg/` and splices `gpu/vk_compute.h` via `vk_compute.build` (which dispatches to `gpu/metal_compute.h` on macOS). Using a git submodule (`git submodule add https://github.com/da-z/goose-antt.git upstream/goose-antt`) also works.

### Build the toolchain

Requires `goose` on `PATH` (or set `GOOSE_BIN=/path/to/goose`):

```sh
GOOSE_CC=clang goose build --simd native src/main.goose -o bin/goose-antt.bin
```

### Verify, audit, and fuzz a package

```sh
./bin/goose-antt verify path/to/pkg --no-cache --core
./bin/goose-antt audit path/to/pkg
./bin/goose-antt fuzz path/to/pkg --strict
```

### Compile Goose GPU kernels

Compile a `.goose` kernel file to Vulkan 1.4 SPIR-V (`GSHD` shader bundle) or native Apple Silicon Metal MSL:

```sh
# Vulkan 1.4 SPIR-V (default)
./bin/goose-antt compile-gpu path/to/kernels.goose path/to/shaders.goose path/to/verified_core

# Apple Silicon Metal MSL
./bin/goose-antt compile-gpu --target metal path/to/kernels.goose path/to/shaders.goose path/to/verified_core
```

`compile-gpu` runs `gpu-check` on every kernel before emitting shader code and aborts on any barrier-uniformity, shared-memory budget, static-bounds, or data-race violation.

### Run regression tests

```sh
GOOSE_CC=clang goose build --simd native src/tests.goose -o /tmp/goose_antt_tests
/tmp/goose_antt_tests
```

## Components

| Component | Path | Role |
| --- | --- | --- |
| Goose-to-AnTT verifier | [`src/`](src/) | Parses Goose source (`lexer.goose`, `parser.goose`, `ast.goose`), lowers pure kernels and loop invariants into zero-axiom AnTT models (`emit_model.goose`, `emit_loops.goose`, `emit_types.goose`, `emit_needs.goose`), verifies proofs with `antt-core --kernel`, audits FFI boundaries and spec warnings (`runner.goose`), and runs contract fuzzing (`fuzz.goose`). |
| GPU shader compiler | [`src/emit_gpu.goose`](src/emit_gpu.goose) | Compiles pure-Goose compute kernels to Vulkan SPIR-V (GLSL 450 via `embed_shader` or `glslangValidator` for cooperative-matrix / FP16 kernels) or native Apple Silicon Metal MSL, inlining AnTT-verified pure helpers from the core package. |
| Static GPU safety checker | [`src/gpu_check.goose`](src/gpu_check.goose) | Runs automatically during `compile-gpu` to verify workgroup and subgroup barrier uniformity (two-pass loop fixed point), shared-memory budgets (`<= 48 KB` portable limit), invocation limits, static shared-memory bounds, and barrier-epoch RAW/WAR race freedom. |
| Headless Vulkan 1.4 runtime | [`gpu/vk_compute.h`](gpu/vk_compute.h), [`gpu/vk_compute.goose`](gpu/vk_compute.goose) | Loads `libvulkan.so.1` dynamically via `dlopen` (no `vulkan-dev` headers required). Supports multi-slot reusable command buffers (`vk_cmd_select`), host-visible coherent buffers (`vk_buf_create_host`), a deduplicated `VkPipeline` cache, a persistent staging buffer, a dedicated hardware async DMA transfer queue (`vk_dma_*`), `requiredSubgroupSize = 32`, cooperative matrix extensions, and integer dot products. |
| Native Metal runtime | [`gpu/metal_compute.h`](gpu/metal_compute.h) | Implements the same `goose_vk_*` ABI on macOS using pure C via `dlopen` on `libobjc`, `Metal.framework`, and `Foundation.framework` (no Objective-C++ or extra linker flags). Uses unified `MTLResourceStorageModeShared` memory, runtime MSL compilation with a 256-entry PSO cache, `simdgroup_matrix` hardware matrix ops, and single-encoder reusable command replay. |
| Core logic library | [`goose_logic/`](goose_logic/) | Shared AnTT arithmetic, word, vector, slice, and IEEE 754 float semantics used by generated proof obligations. |
| CLI launcher and tests | [`bin/goose-antt`](bin/goose-antt), [`src/tests.goose`](src/tests.goose) | POSIX `sh` launcher and native regression suite, including 18 `gpu-check` safety tests. |
| Agent skills | [`skills/antt`](skills/antt), [`skills/goose`](skills/goose) | Reference guides for writing AnTT proofs and high-performance Goose code. |

## How `compile-gpu` works

`compile-gpu` turns pure-Goose compute kernels into self-contained shader modules without hand-written GLSL or MSL. Every kernel passes normal `goose check` before compilation.

1. **Parse and typecheck (`src/lexer.goose`, `src/parser.goose`, `src/ast.goose`).** Parses the kernel file and optional verified core package into the native Goose AST.
2. **Inline AnTT-verified helpers (`src/emit_gpu.goose`).** Extracts pure functions proved in the core package (such as `llama_rmsnorm_denom`, `llama_rope_x0`, `llama_rope_x1`, or bounds and quantization helpers) and lowers them into device helpers so the proved arithmetic runs inside each shader.
3. **Check GPU safety (`src/gpu_check.goose`).** Rejects kernels with unsafe control flow or memory access before code generation:
   - Tracks thread-divergent variables (`gpu_lx()`, `gpu_ly()`, `gpu_gid_x()`, `gpu_gid_y()`, and derived values) across branches and loops in a two-pass fixed-point analysis, rejecting `gpu_barrier()`, `gpu_mem_barrier()`, and `gpu_subgroup_*()` calls under divergent control flow.
   - Enforces workgroup invocation limits, static shared-memory array bounds, and portable shared-memory limits (`<= 48 KB`; kernels targeting Apple Silicon Metal keep shared memory `<= 32 KB`).
   - Tracks read and write barrier epochs per shared array to reject unprotected cross-thread RAW or WAR hazards.
4. **Lower to GLSL 450 or Metal MSL (`src/emit_gpu.goose`).** Translates Goose GPU constructs into target-specific shader code and enables required extensions automatically.
5. **Embed shader modules (`src/emit_gpu.goose`).** On Vulkan, standard kernels emit `let SHADER_<NAME> = embed_shader("comp", ...)` (`GSHD` bundles compiled by Goose), while `VK_KHR_cooperative_matrix` and FP16 kernels invoke `glslangValidator -V --target-env vulkan1.3` (with optional `spirv-opt -O`) and embed raw SPIR-V bytes as `const SHADER_<NAME>: u8[...]`. On `--target metal`, the generated MSL source is embedded directly for runtime compilation by `gpu/metal_compute.h`. In both cases, host code loads the resulting constants through `vk_pipe_create`.

### GPU intrinsic mapping

| Goose construct | Vulkan GLSL 450 | Apple Silicon Metal MSL |
| --- | --- | --- |
| `gpu_workgroup(x, y, z)` | `layout(local_size_x/y/z = ...) in;` | Workgroup metadata consumed by `metal_compute.h` |
| `const T[:]` / `distinct T[:]` | `readonly` / `restrict` `std430` SSBO bindings | `device const T*` / `device T*` buffer parameters |
| `var s...: T[N]` | `shared T s...[N];` | `threadgroup T s...[N];` |
| `UVec4` | 128-bit coalesced `uvec4` loads and stores | 128-bit coalesced `uint4` loads and stores |
| `gpu_subgroup_add` / `max` | `GL_KHR_shader_subgroup_arithmetic` (`subgroupAdd` / `subgroupMax`) | `simd_sum` / `simd_max` |
| `gpu_dp4a(a, b)` | `GL_EXT_integer_dot_product` (`dotPacked4x8EXT`) | Packed 4x8 integer dot helper |
| `gpu_unpack_f16_lo` / `hi` | `unpackHalf2x16(...).x` / `.y` | `as_type<half2>(...)` |
| `gpu_mem_barrier()` | `memoryBarrierBuffer(); barrier();` | `threadgroup_barrier(mem_flags::mem_device)` and `mem_threadgroup` |
| Cooperative matrix ops | `GL_KHR_cooperative_matrix` (Tensor Cores) | `simdgroup_matrix` (`simdgroup_multiply_accumulate`) |

## Why Goose and AnTT work well together

Across the benchmarks in [da-z/goose-antt-examples](https://github.com/da-z/goose-antt-examples), verified pure Goose beats established libraries (`FFTW3`, `cuFFT`, `cuBLAS`, `cuSPARSE`, `cuSOLVER`, `Meta FAISS`, `SciPy`, `PyTorch 2.11`, `POT`, `Libxc`, and `WFA2-lib`) by `1.1×–3.2×` on identical algorithms and by `10×–1,000×` when paired with stronger algorithms. Four concrete properties account for those results.

**Pipeline fusion removes library boundaries.** Production libraries ship separate general-purpose kernels that pass intermediate arrays through DRAM or VRAM, where data movement costs more than arithmetic. Because Goose compiles host orchestration, AVX-512 CPU loops, and GPU shaders from one source language, entire pipelines fuse into cache-resident or shared-memory passes. In `ssm_hyena`, fusing an R2C Radix-8⁴ FFT, spectral multiply, C2R IFFT, and gating into one shared-memory kernel runs `1.98×` faster than `cuFFT`. In `var_poisson_cg`, replacing a `63 MB` CSR matrix with an L2-resident matrix-free flux runs `3.06×` faster than `cuSPARSE`. In `ppr_push`, running 8 intra-cluster PageRank rounds inside `4.8 KB` of shared memory runs `18.0×` faster than `cuSPARSE SpMM`.

**Compile-time proofs replace defensive checks.** General-purpose math libraries must guard against `NaN`, `Inf`, zero denominators, out-of-bounds indices, and arbitrary strides at runtime. AnTT proves domain invariants mathematically at compile time with zero runtime overhead, and Goose's static bounds-check elimination (`checkfree fn`) keeps hot loops memory-safe without runtime branches. Proved input bounds allow replacing slow hardware transcendentals and divisions with certified Padé rationals (`quantum_chem`, `nystrom_gp`, `epi_seir`), Montgomery batch inversion (`hodgkin_huxley`), division-free integer cross-multiplication (`edt_3d`, `2.49×` faster than CUDA 13.5 with zero voxel mismatches), and certified exact or bounded-error pruning (`pq_ann`, `cryo_bnb`, `sparse_flash`) that skips `97.5%–99.9985%` of candidate work.

**Proofs make asymptotically faster algorithms safe to ship.** The largest speedups (`10×–1,000×`) come from changing complexity class: $O(N r^2 + r^3)$ Nyström-Woodbury GP over $O(N^3)$ Cholesky (`nystrom_gp`, `630.6×` over SciPy OpenBLAS), $O(N r)$ Nyström-Sinkhorn over $O(N^2)$ Sinkhorn (`sinkhorn_ot`, `200.4×` over POT), $O(1/(\alpha \epsilon))$ Local Push over full-graph SpMM (`ppr_push`, `1,074×` over SciPy), and super-time-stepping or multigrid solvers (`rkl2_sts`, `multigrid_3d`, `cheb_quantum`). Aggressive low-rank, pruning, and super-time-stepping methods can silently corrupt physics on a single sign or rounding bug; AnTT proofs certify their core algebraic invariants before deployment.

**Explicit SIMD and memory layout remove framework stalls.** Even on identical algorithms, Goose's explicit `simd for` loops and checked `distinct` non-aliasing produce deterministic AVX-512 code across branches where C and C++ auto-vectorizers often bail out. Flat SoA arrays, explicit L1 and shared-memory tiling (eliminating 64 KB L1D set-associativity thrashing in `edt_3d` and local-memory spilling in `edt_3d_gpu`), and reusable GPU command buffers cut both microarchitectural stalls and host dispatch overhead.

## Ecosystem

- **[da-z/goose-antt-examples](https://github.com/da-z/goose-antt-examples):** 51 verified scientific and ML examples, 442 zero-axiom AnTT contracts, 147 GPU compute shaders, and CPU/GPU benchmarks against cuBLAS, cuFFT, FFTW3, FAISS, PyTorch, SciPy, cuSOLVER, and cuSPARSE.
- **[da-z/llama.goose](https://github.com/da-z/llama.goose):** Clean-room, AnTT-verified pure-Goose GGUF, `.basalt` NVFP4, and `safetensors` / MLX LLM inference engine for Vulkan 1.4, Apple Silicon Metal, and AVX-512 CPU with DFlash-2 speculative decoding.
- **[da-z/honk](https://github.com/da-z/honk):** Pure-Goose, AnTT-verified HTTP/1.1, Radix Trie, and RFC 8446 TLS 1.3 web framework with post-quantum cryptography.

## License

Apache-2.0. See [LICENSE](LICENSE).
