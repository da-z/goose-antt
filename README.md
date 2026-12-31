# goose-antt

> [!WARNING]
> **Experimental & moving target:** This project is experimental and under active development. APIs, file layouts, CLI flags, and behavior may change without notice, and it is not intended for production use yet.

**Formal verification bridge and zero-GLSL Vulkan 1.4 GPU shader compiler for [Goose](https://github.com/aardappel/goose) + [AnTT](https://github.com/anthropics/rattle).**

> **Looking for the 51 verified examples, 442 zero-axiom proofs, AVX-512 & RTX 5080 SOTA benchmarks, and SVG charts?**
> They live in the companion repository: **[da-z/goose-antt-examples](https://github.com/da-z/goose-antt-examples)**.
> This repository keeps only the core `goose-antt` toolchain, AnTT logic library, static GPU verifier, and headless Vulkan 1.4 compute runtime so downstream projects (such as `llama.goose`, `honk`, and `goose-antt-examples`) can embed it as a lean git submodule.

---

## Why Goose and AnTT fit scientific and GPU computing

Across the benchmarks in [da-z/goose-antt-examples](https://github.com/da-z/goose-antt-examples), verified pure Goose beats established libraries (`FFTW3`, `cuFFT`, `cuBLAS`, `cuSPARSE`, `cuSOLVER`, `Meta FAISS`, `SciPy`, `PyTorch 2.11`, `POT`, `Libxc`, and `WFA2-lib`) by `1.1×–3.2×` on identical algorithms and by `10×–1,000×` when paired with stronger algorithms. Four concrete mechanisms explain why these two tools work so well together:

1. **Eliminating the library boundary tax through fusion.** Production libraries are compiled as separate, general-purpose kernels that exchange intermediate buffers through DRAM or VRAM. On modern hardware, moving data costs far more than arithmetic. Because Goose compiles host orchestration, AVX-512 CPU loops, and Vulkan 1.4 SPIR-V shaders from one source language, we fuse entire pipelines into single cache- or shared-memory-resident passes: `ssm_hyena` fuses R2C Radix-8⁴ FFT, spectral multiply, C2R IFFT, and gating in one shared-memory kernel (`1.98×` faster than `cuFFT`), `var_poisson_cg` replaces a `63 MB` CSR matrix with an L2-resident matrix-free flux (`3.06×` faster than `cuSPARSE`), and `ppr_push` runs 8 intra-cluster PageRank rounds inside `4.8 KB` of shared memory (`18.0×` faster than `cuSPARSE SpMM`).
2. **Turning defensive runtime cost into compile-time proofs.** General-purpose math libraries must defend against every possible input (`NaN`, `Inf`, zero denominators, out-of-bounds indices, and arbitrary strides). AnTT proves domain invariants mathematically at compile time with zero runtime cost, while Goose's static bounds-check elimination (`checkfree fn` + BCE) keeps memory safety free inside hot loops. Proved input bounds let us replace slow hardware transcendentals and divisions with certified Padé rationals (`quantum_chem`, `nystrom_gp`, `epi_seir`), Montgomery batch inversion (`hodgkin_huxley`), division-free integer cross-multiplication (`edt_3d`, `2.49×` faster than CUDA 13.5 with zero voxel mismatches), and certified exact or bounded-error pruning (`pq_ann`, `cryo_bnb`, `sparse_flash`) that skips `97.5%–99.9985%` of work.
3. **Making asymptotically faster algorithms safe to deploy.** The largest speedups (`10×–1,000×`) come from changing the asymptotic complexity class—such as $O(N r^2 + r^3)$ Nyström-Woodbury GP vs. $O(N^3)$ Cholesky (`nystrom_gp`, `630.6×` vs. SciPy OpenBLAS), $O(N r)$ Nyström-Sinkhorn vs. $O(N^2)$ Sinkhorn (`sinkhorn_ot`, `200.4×` vs. POT), $O(1/(\alpha \epsilon))$ Local Push vs. full-graph SpMM (`ppr_push`, `1,074×` vs. SciPy), and super-time-stepping or multigrid solvers (`rkl2_sts`, `multigrid_3d`, `cheb_quantum`). Aggressive low-rank, pruning, and super-time-stepping methods are often avoided in critical workloads because one sign or rounding mistake silently corrupts physics; AnTT proofs certify their core algebraic invariants before deployment.
4. **Hardware-aligned execution with zero framework overhead.** Even on identical algorithms, Goose's explicit `simd for` loops and checked `distinct` non-aliasing guarantee deterministic AVX-512 code generation across branches where C/C++ auto-vectorizers frequently give up. On CPU and GPU alike, flat SoA arrays, explicit L1/SMEM tiling (eliminating 64 KB L1D set-associativity thrashing in `edt_3d` and per-thread local-memory spilling in `edt_3d_gpu`), and reusable Vulkan command buffers remove both microarchitectural stalls and host dispatch overhead.

---

## What Is Included

| Component | Path | Description |
| --- | --- | --- |
| **Goose-to-AnTT Verifier** | `src/` | Parses Goose source (`lexer.goose`, `parser.goose`, `ast.goose`), translates pure kernels and loop invariants into zero-axiom AnTT models (`emit_model.goose`, `emit_loops.goose`, `emit_types.goose`, `emit_needs.goose`), verifies proofs with `antt-core --kernel`, audits spec warnings (`runner.goose`), and runs contract fuzzing (`fuzz.goose`). |
| **Goose-to-SPIR-V GPU Compiler** | `src/emit_gpu.goose` | Compiles pure-Goose compute kernels into GLSL 4.60 -> Vulkan 1.4 SPIR-V (`GSHD` bundles). Supports `gpu_subgroup_add`/`max`, `UVec4` 128-bit coalesced loads, `gpu_dp4a` (`GL_EXT_integer_dot_product`), FP16 unpack, `gpu_mem_barrier()`, cooperative matrix (Tensor Core) ops, and inlining AnTT-verified pure helpers. |
| **Static GPU Safety Checker** | `src/gpu_check.goose` | Runs automatically during `compile-gpu`: enforces workgroup/subgroup barrier uniformity (2-pass loop fixed point), `<= 48 KB` SMEM, invocation limits, static SMEM bounds, and barrier-epoch SMEM RAW/WAR race freedom. |
| **Headless Vulkan 1.4 Runtime** | `gpu/vk_compute.h`, `gpu/vk_compute.goose` | Zero-dependency headless Vulkan compute runtime (`dlopen("libvulkan.so.1")`, no `vulkan-dev` headers needed). Supports multi-slot reusable command buffers (`vk_cmd_select`), host-visible coherent buffers (`vk_buf_create_host`), dedicated transfer command buffer, cooperative matrix, and integer dot product extensions. |
| **Core Logic Library** | `goose_logic/` | Base AnTT arithmetic/logic definitions shared by generated proof obligations. |
| **CLI Launcher & Tests** | `bin/goose-antt`, `src/tests.goose` | POSIX `sh` launcher (`bin/goose-antt`) and native regression suite (`src/tests.goose`, including 18 `gpu-check` safety tests). |
| **Agent Skills** | `skills/antt`, `skills/goose` | Reference guides for writing AnTT proofs and high-performance Goose code. |

---

## Quick Start

### Build the Native Toolchain

```sh
GOOSE_CC=clang ./bin/goose build --simd native src/main.goose -o bin/goose-antt.bin
```

### Verify a Package

```sh
./bin/goose-antt verify path/to/pkg --no-cache --core
./bin/goose-antt audit path/to/pkg
./bin/goose-antt fuzz path/to/pkg --strict
```

### Compile Goose GPU Kernels to SPIR-V

```sh
./bin/goose-antt compile-gpu path/to/kernels.goose path/to/shaders.goose path/to/verified_core
```

`compile-gpu` runs `gpu-check` on every kernel before emitting SPIR-V and aborts if any barrier uniformity, SMEM size, bounds, or RAW/WAR race violation is detected.

## How `compile-gpu` Works

`compile-gpu` compiles pure-Goose compute kernels directly into embedded Vulkan 1.4 SPIR-V shader bundles (`GSHD`) with zero hand-written GLSL. The pipeline runs in five stages:

1. **Parse & Typecheck (`src/lexer.goose`, `src/parser.goose`, `src/ast.goose`)** — Parses the kernel `.goose` file and any referenced verified core package (`path/to/verified_core`) into the native Goose AST. Every GPU kernel is valid Goose source that also passes `goose check`.
2. **AnTT-Verified Helper Inlining (`src/emit_gpu.goose`)** — Pure helper functions proved in the AnTT core package (such as `llama_rmsnorm_denom`, `llama_rope_cos`, or quantization/bounds helpers) are automatically extracted and lowered into device helper functions, so the exact proved math runs inside the shader.
3. **Static GPU Safety Verification (`src/gpu_check.goose`)** — Before emitting any code, `gpu-check` statically verifies every kernel:
   - **Barrier & subgroup uniformity:** 2-pass fixed-point dataflow analysis tracks thread-divergent variables (`gpu_lx()`, `gpu_gx()`, etc.) across branches and loops, rejecting any `gpu_barrier()`, `gpu_mem_barrier()`, or `gpu_subgroup_*()` call under divergent control flow.
   - **Shared memory (SMEM) bounds & budget:** Checks total `shared` allocation per workgroup (`<= 48 KB`), invocation count limits, and static array bounds.
   - **SMEM RAW/WAR race detection:** Tracks read/write barrier epochs per shared array and rejects unprotected cross-thread Read-After-Write or Write-After-Read hazards.
4. **GLSL 4.60 Lowering (`src/emit_gpu.goose`)** — Lowers the verified AST into GLSL 4.60 compute shaders with automatic Vulkan extension enablement:
   - `gpu_workgroup(x, y, z)` -> `layout(local_size_x = ..., local_size_y = ..., local_size_z = ...) in;`
   - `const T[:]` / `T[:]` / `distinct T[:]` -> `readonly` / `restrict` SSBO bindings (`layout(std430, binding = N)`)
   - `var s...: T[N]` -> `shared T s...[N];`
   - `UVec4` -> 128-bit coalesced `uvec4` loads/stores
   - `gpu_subgroup_add` / `gpu_subgroup_max` -> `GL_KHR_shader_subgroup_arithmetic` (`subgroupAdd` / `subgroupMax`)
   - `gpu_dp4a(a, b)` -> `GL_EXT_integer_dot_product` (`dotPacked4x8EXT(int(a), int(b))`)
   - `gpu_unpack_f16_lo` / `hi` -> `unpackHalf2x16(...).x/.y`
   - `gpu_mem_barrier()` -> `memoryBarrierBuffer(); barrier();`
   - Cooperative matrix ops -> `GL_KHR_cooperative_matrix` (Tensor Cores)
5. **SPIR-V Compilation & `GSHD` Embedding (`src/emit_gpu.goose`)** — Invokes `glslangValidator -V --target-env vulkan1.4` on each generated compute shader, packs the resulting SPIR-V words into a self-contained Goose module (`const SHADER_<NAME>: u32[...] = [...]`) with `GSHD` metadata, and deletes all temporary files. The host binary then loads these constants directly through `gpu/vk_compute.h` (`vk_pipe_create`).

### Run Core Regression Tests

```sh
GOOSE_CC=clang ./bin/goose build --simd native src/tests.goose -o /tmp/goose_antt_tests
/tmp/goose_antt_tests
```

### Use as a Goose Package (Zero Submodules!)

Import the headless Vulkan 1.4 compute runtime directly from GitHub:

```goose
import vk_compute from "da-z/goose-antt@v0.1.0";
```

Goose fetches the package into `~/.goose/pkg/` and automatically splices `gpu/vk_compute.h` via `vk_compute.build`.

*(Git submodule usage `git submodule add https://github.com/da-z/goose-antt.git upstream/goose-antt` also remains supported.)*

---

## Ecosystem

- **[da-z/goose-antt-examples](https://github.com/da-z/goose-antt-examples)** — 51 verified scientific & ML examples, 442 zero-axiom AnTT contracts, 147 GPU compute shaders, and head-to-head CPU/GPU SOTA benchmarks (cuBLAS, cuFFT, FFTW3, FAISS, PyTorch, SciPy, cuSOLVER, cuSPARSE).
- **[da-z/llama.goose](https://github.com/da-z/llama.goose)** — Clean-room, AnTT-verified pure-Goose GGUF & `.basalt` LLM inference engine (Vulkan 1.4 DP4A + AVX-512 CPU + DFlash-2 speculative decoding).
- **[da-z/honk](https://github.com/da-z/honk)** — Pure-Goose, AnTT-verified coroutine HTTP/1.1 + Radix Trie + RFC 8446 TLS 1.3 HTTPS web framework.

## License

Apache-2.0. See [LICENSE](LICENSE).
