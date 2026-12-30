# Goose AnTT roadmap

Repository: `da-z/goose-antt`
Playbook & agent notes: [`docs/RESEARCH_PLAYBOOK.md`](../docs/RESEARCH_PLAYBOOK.md)
Current status: 26 verified examples, 241 zero-axiom AnTT contracts (`antt-core --kernel proved`), 100% native Goose verifier (`src/`, zero Python), shared `GooseLogic.Proofs` binary32 proof library, and 21 pure-Goose AVX-512 computational science engines with automated C baselines, Tier 2 upstream SOTA harnesses (`bench/sota/`: Edlib, Parasail, WFA2-lib, Libxc 7.3), per-example `README.md` guides, and SVG charts (`bench/`).

## Completed

### Backend and Rattle parity

- [x] **Core semantics (`goose_logic/`)** — Formalized `Words` (including width-aware bitwise operators), `Floats` (`f32`/`f64`, IEEE bit-casts, `f64_to_u8_wrap`), `Double3`/`Float3`, and SIMD lane vectors (`U8x16`, `U8x64`, `I16x16`, `I16x32`, `U32x16`, `I32x16`, `F32x8`, `F32x16`, `F64x8`, `U64x8`). Verified `GooseLogic.Tests.all_ok` with zero axioms and zero holes.
- [x] **Native Goose verification toolchain (`src/` and `bin/goose-antt`)** — Ported the entire `goose-antt` verifier from Python to native Goose (arena AST, lexer, recursive-descent parser, `json::reader` manifest validator, type/model/loop/needs emitters, FFI boundary auditor, runner, CLI, and `src/tests.goose`). Byte-for-byte parity verified across all 12 examples (129 contracts) with zero Python dependencies.
- [x] **Upstream Rattle parity examples** — Verified five packages against unmodified upstream `anthropics/rattle` specifications:
  - `examples/ray_tracer_pure/` (12 contracts, 0 externs)
  - `examples/ray_tracer/` (13 contracts, 27 audited externs, 5-scene geomean 4.612 s vs 4.906 s for `rust-avx512-asm`)
  - `examples/rounding/` (13 contracts, 0 externs)
  - `examples/chunks/` (2 contracts, 0 externs)
  - `examples/zlib/` (10 contracts, 0 externs)
- [x] **Agent skills (`skills/goose/`, `skills/antt/`)** — Distilled the upstream `aardappel/goose` documentation into `skills/goose/` and brought in the official Apache-2.0 AnTT proof-authoring skill from `anthropics/rattle` into `skills/antt/`.
- [x] **Spec bug-finder & mutation fuzzer (`src/fuzz.goose`, `goose-antt fuzz`, `audit`)** — Added static spec linting (unconstrained parameters, bare `IsFinite result`, hot-loop call-site coupling), 4,096-sample IEEE 754 boundary fuzzing, and AnTT mutation fuzzing (`64/64` mutants killed, `0` survived across `rad_transfer`, `ct_recon`, `fusion_pic`, `phylo_like`).
- [x] **Benchmark & Pareto-frontier tracker (`bench/`)** — Built `bench/main.goose` and git-tracked `bench/results.csv` to measure 1T/MT medians and accuracy metrics across all twenty-one computational science engines and check whether code changes advance (`DOMINATES`/`PARETO`), match (`PARITY`), or regress against the Pareto frontier.

### Pure-Goose AVX-512 computational science engines

All twenty-one engines use unmodified upstream Goose (`0` externs, `0` AnTT axioms), `checkfree fn` hot kernels, and `simd for` + `par for` parallelism. Peak benchmarks below are on an AMD Ryzen 7 9800X3D (8 cores / 16 threads, `GOOSE_CC=clang goose build --simd native`).

- [x] **`examples/dna_align/` (13 contracts)** — 64-lane `u8[64]` 7-instruction 8-row-blocked Smith-Waterman with verified `i16[32]` overflow fallback (`953–1,102 GCUPS` 16T) and fused 2-stream `u64[8]` Myers bit-parallel edit distance with MSB sign-bit mask selection (`2,147–2,668 GCUPS` 16T).
- [x] **`examples/hodgkin_huxley/` (14 contracts)** — Monic shared-denominator Triple-Padé Rush-Larsen Hodgkin-Huxley with 2-pack interleaved Montgomery batch inversion and verified unclamped `[0, 1]` gating (`11.65–13.24 B neuron-steps/s` 16T).
- [x] **`examples/molecular_dynamics/` (16 contracts)** — 4×16 cluster-strip shifted-force Lennard-Jones MD with zero-sqrt bit-cast `rsqrt`, 8-slab periodic Newton's 3rd law (`slab_half_keep`), and Velocity-Verlet NVE integration (`112.0–137.9 M atom-steps/s` 8T, `dE/E = 2.4e-5`, `|p|/N < 1e-7`).
- [x] **`examples/pair_hmm/` (10 contracts)** — GATK HaplotypeCaller `1 read × 16 haplotypes` 2-row-blocked `f32[16]` Pair-HMM Forward engine with verified `f64` underflow trigger and fallback (`103.7–117.0 GCUPS` 16T, `ref_max_err = 6e-7`).
- [x] **`examples/quantum_chem/` (10 contracts)** — Zero-libm `f32[16]` Boys function `F_0..F_4` (`[6/6]` Padé + downward recursion + asymptotic branch, `12.35–16.52 B pts/s` 16T) and DFT PBE exchange-correlation with verified Lieb-Oxford bound (`5.48–7.26 B pts/s` 16T).
- [x] **`examples/pme_electrostatics/` (8 contracts)** — Zero-sqrt 2-pack interleaved `f32[16]` Ewald/PME short-range electrostatics (`erfc(αr)/r`) + Lennard-Jones with 2-way Montgomery inversion and exact IEEE 754 Newton's 3rd law (`2.22 G pairs/s` 1T, `11.94–12.28 G pairs/s` 16T).
- [x] **`examples/mc_dose/` (8 contracts)** — 16-wide SPMD lockstep Monte Carlo radiation therapy photon transport over a 64³ heterogeneous thoracic CT phantom with Woodcock delta-tracking and Klein-Nishina Compton scattering (`149.0–224.1 M photons/s` 16T, `E_err = 0.0000000`).
- [x] **`examples/vina_dock/` (8 contracts)** — 2-ligand × 16-receptor AVX-512 AutoDock Vina virtual drug screening (gauss1, gauss2, repulsion, hydrophobic, H-bond scoring + analytical force gradients) over an L1-resident 512-atom receptor pocket (`1.52 G/s` 1T, `13.09 G pairs/s` 16T, `1.33x` vs native C, `ref_max_err = 2.9e-5`).
- [x] **`examples/ctdna_call/` (8 contracts)** — 16-wide AVX-512 liquid-biopsy ctDNA somatic variant caller with cancellation-free 8-VAF Beta-Binomial LOD sweep and stabilized log-sum-exp (`820.7 M/s` 1T, `5,311 M evals/s` 16T, `0.93x` vs native C, exact `calls = 117,248`).
- [x] **`examples/wfa_align/` (8 contracts)** — Long-read affine-gap Wavefront Alignment (WFA2 with SNPs + indels, 8-slot even-score ring buffer + branchless `checkfree` 16-diagonal AVX-512 updates + dirty-range clearing: `652.0 K/s` 1T, `5,074.8 K reads/s` 16T, **`1.80x` faster than official upstream WFA2-lib**, `1.25x` vs C11, exact Gotoh DP parity) and 16-predecessor AVX-512 Minimap2 anchor chaining DP (`1,044–1,084 M anchors/s` 16T, `1.04–1.12x` vs C).
- [x] **`examples/tumor_pde/` (8 contracts)** — 128³ coupled 3D Fisher–KPP tumor + oxygen reaction–diffusion PDE (`checkfree` 16-wide AVX-512 7-point stencil, `1.01 G/s` 1T, `6.96 G vox-steps/s` 16T, `0.91x` vs C, exact `mass_err = 0.0000000`).
- [x] **`examples/fusion_pic/` (8 contracts)** — Clean fusion energy: 2-pack Montgomery-batched relativistic Boris PIC plasma pusher (`0 vsqrtps`, `1 vdivps`/32 particles, `0.94 G/s` 1T, `11.38 G p-steps/s` 16T, `1.55x` vs C, exact `B_dE/E = 0.0000000`).
- [x] **`examples/phylo_like/` (8 contracts)** — Pandemic phylodynamics: 16-wide AVX-512 4-state Felsenstein phylogenetic tree-pruning likelihood (`2.28 G/s` 1T, `18.67 G node-sites/s` 16T, `1.33x` vs C, exact `ll = -19473202.7`).
- [x] **`examples/rad_transfer/` (8 contracts)** — Climate modeling: 2-pack Montgomery-batched two-stream atmospheric radiative transfer + Adding-Doubling (`1.81 G/s` 1T, `15.06 G layer-cols/s` 16T, `0.94x` vs C, `ref_max_err = 5e-7`, strict `R_tot + T_tot <= 1`).
- [x] **`examples/ct_recon/` (8 contracts)** — Low-dose medical CT imaging: `checkfree` 16-voxel × 4-Z-slice × 2-proj Montgomery 3D Cone-Beam CT FDK reconstruction (`0.80 G/s` 1T, `7.40 G vox-proj/s` 16T, `0.95x` vs C, `ref_max_err = 1e-7`).
- [x] **`examples/tsunami_swe/` (8 contracts)** — Real-time tsunami early warning: `checkfree` 16-wide AVX-512 2D Audusse–Rusanov shallow-water equations with wetting/drying and 4-way Montgomery desingularization (`0.49 G/s` 1T, `2.89 G cell-steps/s` 16T, `0.67x` vs persistent-barrier C, exact `lake_err = 0.0000000`, `vol_err = 0.0000000`).
- [x] **`examples/battery_spme/` (8 contracts)** — Grid-scale Li-ion storage: `checkfree` 16-shell register-resident spherical Fickian diffusion + Butler–Volmer SPMe (`19.50 G/s` 1T, `225.72 G shell-steps/s` 16T, `1.57x` vs C, `li_err = 4e-7`, `ref_max_err = 4.7e-6`).
- [x] **`examples/seismic_fdtd/` (8 contracts)** — Earthquake early warning: `checkfree` 16-wide AVX-512 3D Virieux staggered-grid elastic wave propagation (`0.26 G/s` 1T, `2.23 G cell-steps/s` 16T, `0.82x` vs persistent-barrier C, exact `eq_err = 0.0000000`, `ke = 1.34`).
- [x] **`examples/cardiac_mono/` (8 contracts)** — Cardiac arrhythmia & defibrillation: `checkfree` 32-voxel 2-way Montgomery 3D anisotropic Aliev–Panfilov monodomain electrophysiology (`1.38 G/s` 1T, `13.13 G vox-steps/s` 16T, `0.63x` vs persistent-barrier C, exact `rest_err = 0.0000000`, `u_sum = 54315.5`).
- [x] **`examples/wildfire_spread/` (8 contracts)** — Wildfire spread & smoke plume forecasting: `checkfree` `simd for x in 1..nx-1` 2D Rothermel surface fire + upwind advection-diffusion smoke transport (`1.33 G/s` 1T, `7.94 G cell-steps/s` 16T, `1.26x` vs pre-warmed barrier C, exact `eq_err = 0.0000000`, `smoke = 4884.8`).
- [x] **`examples/epi_seir/` (8 contracts)** — Epidemic metapopulation forecasting: register-resident `checkfree` `simd for` 65,536-scenario × 365-day SEIR ensemble with Padé(1,1) monotone probabilities (`2.91 G/s` 1T, `42.43 G reg-days/s` 16T, `1.04x` vs pre-warmed barrier AVX-512 C on both 1T and 16T, exact `dfe_err = 0.0000000`, `pop_err = 5.1e-6`).
- [x] **Shared `GooseLogic.Proofs` binary32 helper library (`goose_logic/src/Proofs.antt`)** — Deduplicates `F32InRange`, `fl_int`/`fl_div2..512`, `in_range32`, `f32_{add,sub,mul,div}_bound`, `sq_bound`, `nonneg_mul_bound`, `sym_mul_sym`, and `f32_mul_unit` across example `proofs/Lib.antt` files (`44` declarations admitted, `0` axioms, `0` holes).
- [x] **Enhanced `goose-antt fuzz --strict` & parser range support** — Added constant-perturbation mutants (`1.0 -> 2.0`, `0.5 -> 0.25`), `--strict` non-zero exit on surviving mutants, and `simd for x in lo..hi` parsing in `src/parser.goose`.
- [x] **AnTT-verified Goose GPU compute (`src/emit_gpu.goose`, `gpu/`)** — Added `goose-antt emit-gpu` (lowering `antt-core`-verified Goose kernels directly to GLSL 450 for Goose `embed_shader("comp", ...)`) and a zero-dependency headless Vulkan 1.4 compute runtime (`gpu/vk_compute.h`). On an NVIDIA GeForce RTX 5080, AnTT-verified Goose GPU beats standard CUDA 13.5 (`-O3` / `--use_fast_math`) across Epidemic SEIR (`1,858.6 G reg-days/s`, `1.78×` / `1.51×`), Hodgkin-Huxley (`240.0 B neuron-steps/s`, `2.84×` / `1.23×`), and Quantum Chem Boys `F_0..F_4` (`527.2 G pts/s`, `1.92×` / `1.10×`), matching or edging out same-algorithm `--use_fast_math` CUDA (`1.00×–1.02×`).

## Backlog (Whitepaper-Driven Humanitarian Impact)

- [ ] **Non-vacuity spec witnesses in `goose-antt`** — Optional/built-in concrete witness check per contract so `requires-antt` is mechanically proved satisfiable alongside every `ensures-antt` proof.
