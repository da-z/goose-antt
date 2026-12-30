# Goose AnTT

Goose AnTT is a general-purpose formal verification backend and FFI boundary auditor for the [Goose](https://aardappel.github.io/goose/) programming language, powered by AnTT (`antt` and the proved kernel `antt-core`). Any pure Goose module—covering integer and bit-level logic, exact IEEE 754 `f32`/`f64` arithmetic, slices and folds, `simd for` SIMD kernels, and `par for` chunked loops—can declare contracts in a `goose-antt.json` manifest and prove them against AnTT specifications with zero axioms and zero holes.

For each package, the `goose-antt` CLI typechecks every source file with `goose check`, cross-checks declared functions with `goose doc`, enforces an explicit `allow-ffi` boundary on `extern` declarations, lowers checked Goose code into AnTT types, executable models, proof obligations, and a seal, and rechecks the full proof closure in `antt-core --kernel proved`.

The repository includes thirty-three example packages demonstrating `goose-antt` across computational science, deep learning/Transformers, systems programming, and graphics (298 contracts, zero axioms, zero holes):

- Twenty-seven pure Goose computational science engines with zero `extern` declarations and full-width AVX-512 SIMD kernels (`u8[64]`, `i16[32]`, `i32[16]`, `f32[16]`, `f64[8]`, and `u64[8]`): `examples/dna_align/` (13 contracts), `examples/hodgkin_huxley/` (14 contracts), `examples/molecular_dynamics/` (16 contracts), `examples/pair_hmm/` (10 contracts), `examples/quantum_chem/` (10 contracts), `examples/pme_electrostatics/` (8 contracts), `examples/mc_dose/` (8 contracts), `examples/vina_dock/` (8 contracts), `examples/ctdna_call/` (8 contracts), `examples/wfa_align/` (8 contracts), `examples/tumor_pde/` (8 contracts), `examples/fusion_pic/` (8 contracts), `examples/phylo_like/` (8 contracts), `examples/rad_transfer/` (8 contracts), `examples/ct_recon/` (8 contracts), `examples/tsunami_swe/` (8 contracts), `examples/battery_spme/` (8 contracts), `examples/seismic_fdtd/` (8 contracts), `examples/cardiac_mono/` (8 contracts), `examples/wildfire_spread/` (8 contracts), `examples/epi_seir/` (8 contracts), `examples/mri_cs/` (8 contracts), `examples/cryo_em/` (8 contracts + mechanical non-vacuity witnesses), `examples/protein_evo/` (8 contracts + mechanical non-vacuity witnesses), `examples/flash_attn/` (8 contracts + mechanical non-vacuity witnesses), `examples/rkl2_sts/` (8 contracts + mechanical non-vacuity witnesses), and `examples/cryo_bnb/` (8 contracts + mechanical non-vacuity witnesses).
- One pure Goose deep learning and Transformer library (`examples/goose_torch/`, 9 contracts, 0 externs) compiled directly from idiomatic, `goose check`-verified Goose GPU kernels (`gpu/mnist_kernels.goose`, `gpu/nanogpt_kernels.goose`) to RTX 5080 Vulkan SPIR-V via `goose-antt compile-gpu` to train real MNIST digit recognition (`97.71%` test accuracy in `325.5 ms`) and Karpathy's `nanoGPT` (`4,666.3 K tok/s`, Tiny Shakespeare loss `4.235 -> 1.653` in `877.8 ms` — `1.25x` faster than PyTorch 2.11 eager `1,096 ms`, `1.06x` faster than `torch.compile` `934 ms`, and `2.20x` faster than `torch.compile` on `B=1` inference at `8,472 tok/s`).
- Five packages verified against unmodified specifications from [`anthropics/rattle`](https://github.com/anthropics/rattle): `examples/rounding/` (13 contracts, 0 externs), `examples/chunks/` (2 contracts, 0 externs), `examples/zlib/` (10 contracts, 0 externs), `examples/ray_tracer_pure/` (12 contracts, 0 externs), and `examples/ray_tracer/` (13 contracts, 27 audited externs).

## Computational science benchmarks

Measured on an AMD Ryzen 7 9800X3D (8 physical Zen 5 cores, 16 threads) built with `GOOSE_CC=clang goose build --simd native` (using `-O2`, strict IEEE 754 arithmetic with explicit `math::mul_add` FMA in uncontracted driver polynomials, and `checkfree fn` static zero-bounds-check enforcement on hot kernels), alongside hand-written `clang -O3 -march=native -ffp-contract=fast -pthread` AVX-512 C baselines on the same workloads with identical checksums and physics outputs. All twenty-seven engines are pure Goose using `simd for l in 8`, `16`, `32`, or `64` and `par for` with zero `extern` FFI calls.

![Verified Pure Goose vs Hand-Written AVX-512 C](bench/charts/throughput_vs_c.svg)

![Multi-Core Speedup in Pure Goose](bench/charts/scaling_1t_vs_mt.svg)

| Example | Workload | Verified pure Goose | Same-algorithm C11 (`-O3`, FMA) | Verified properties (zero axioms) |
| --- | --- | ---: | ---: | --- |
| `examples/dna_align/` (`sw64`) | 131,072 read pairs, 256×256 Smith-Waterman (`u8[64]` + `i16[32]` fallback) | **1,164.80 GCUPS** (16 threads, **1.76×** vs C; 137.10 GCUPS on 1 thread) | 662.80 GCUPS (16 threads; 127.90 GCUPS on 1 thread) | 64-lane `u8` (7-insn cell, 8-row blocking) and 32-lane `i16` SIMD-to-scalar DP equivalence, overflow-free `u8` condition and `i16` fallback soundness, `par for` `revcomp` involution |
| `examples/dna_align/` (`myers64x8`) | 1,048,576 alignments, 64×256 Myers bit-parallel (`u64[8]`, 2-stream) | **2,849.00 GCUPS** (16 threads, **1.60×** vs C; 274.00 GCUPS on 1 thread) | 1,776.20 GCUPS (16 threads, `vpternlogq`; 319.20 GCUPS on 1 thread) | Myers (1999) Theorem 1 across all 8×64 lanes (`myers_advance8` fused single-loop), MSB sign-bit DNA mask selection (`myers_eq_select8`), `pv & mv == 0` invariance, exact row-63 score update |
| `examples/hodgkin_huxley/` | 65,536 neurons × 2,000 steps (`dt = 0.025 ms`, Triple-Padé Rush-Larsen HH) | 11.65 to 13.24 B neuron-steps/s (16 threads; 1.83 B/s on 1 thread) | 6.69 to 8.02 B neuron-steps/s (16 threads) | Singularity-free `vtrap_patch` positivity, 3-way and 4-way Montgomery batch inversion (`hh_batch_inv3`, `hh_batch_inv4`), rational and fused unclamped `[0, 1]` gating (`gate_step_rat`, `gate_step_fused`, `gate_step_fused16`), `[-77, +50] mV` voltage envelope (`hh_v_inf_ext`) |
| `examples/molecular_dynamics/` | 32,000 Argon atoms × 100 steps (LAMMPS `in.lj` scale, GROMACS 4×8 cubic `GPack16` slab N3L, NVE) | **142.01 M atom-steps/s** (8 threads, **1.22×** vs C, **7.99×** scaling; 17.77 M/s on 1 thread) | 116.61 M atom-steps/s (8 threads; 18.35 M/s on 1 thread) | Exact IEEE 754 Newton's 3rd law (`F(-dr) == -F(dr)`) for double-division, single-division, and zero-sqrt bit-cast `rsqrt` LJ kernels (`lj_pair_force`, `lj_pair_force_fast`, `lj_pair_force_div_rsqrt`), cutoff continuity at `r = 2.5`, exact periodic slab and cyclic N3L tournament antisymmetry (`slab_half_keep`, `cyclic_half_keep`), antisymmetric PBC, Velocity-Verlet time-reversibility over `ℝ` |
| `examples/pair_hmm/` | 262,144 GATK read-haplotype pairs (`128 × 160`, 2-row blocked SoA FMA `f32[16]` + `f64` fallback) | **122.30 GCUPS** (16 threads, **1.03×** vs C; 17.80 GCUPS on 1 thread) | 119.00 GCUPS (16 threads; 18.70 GCUPS on 1 thread) | One-step `f32` (`[0, 2^122]`) and `f64` (`[0, 2^502]`) 3-state DP cell finiteness and non-negativity, `f32` underflow-trigger soundness (`phmm_needs_f64` at `2^-93`), match and mismatch prior bounds, all-lane `f32[16]` and `f64[8]` bounds with `l0` and last-lane scalar DP equivalence |
| `examples/quantum_chem/` (`boys`) | 33,554,432 ERI shell quartets, Boys `F_0..F_4` (4-pack Montgomery + Estrin `f32[16]`, 0 libm) | **19.18 B pts/s** (16 threads, **1.19×** vs C; 2.41 B pts/s on 1 thread) | 16.09 B pts/s (16 threads; 2.53 B pts/s on 1 thread) | Pole-free `[6/6]` Padé `boys_f4_pade` finiteness on `[0, 20]`, downward recursion (`boys_downward_step`, `boys_downward16`) and asymptotic branch (`boys_asymp_f0`, `boys_asymp_step`) non-negativity and bounds |
| `examples/quantum_chem/` (`pbe`) | 33,554,432 Becke 3D quadrature points, DFT PBE XC (`f32[16]`, 0 libm calls) | **7.83 B pts/s** (16 threads, **1.37×** vs C; 671.5 M pts/s on 1 thread) | 5.72 B pts/s (16 threads; 713.2 M pts/s on 1 thread) | Vacuum low-density guard (`pbe_rho_guard >= 2^-40`), Lieb-Oxford exchange bound (`1 <= pbe_fx(s^2) <= 1.805`, covering `binary32(1.804)`), derivative monotonicity (`0 <= pbe_dfx_ds2 <= 1/4`), negative exchange energy (`pbe_x_energy <= 0`), all-lane `pbe_x_step16` bounds with `l0` and `l15` scalar equivalence |
| `examples/pme_electrostatics/` | 33,554,432 biomolecular charged PME + LJ pairs (4-pack Montgomery `const&` `f32[16]`, 0 `vsqrtps`) | **18.98 G pairs/s** (16 threads, **1.16×** vs C; 2.73 G pairs/s on 1 thread) | 16.33 G pairs/s (16 threads; 2.46 G pairs/s on 1 thread) | Pole-free A&S 7.1.26 `pme_as_t` (`[0, 1]`), `pme_erfcx_poly` and `pme_damping` bounds, `pme_elec_coeff` and `pme_lj_coeff` finiteness, cutoff vanishing (`pme_cutoff_mask == 0` for `r2 >= rc2`), exact IEEE 754 Newton's 3rd law (`pme_pair_force`), 16-lane `pme_elec_step16` bounds with `l0` and `l15` equivalence |
| `examples/mc_dose/` | 4,194,304 clinical MeV photons in 64³ thoracic CT phantom (`f32[16]` SPMD Woodcock + Klein-Nishina) | 149.0 to 224.1 M photons/s (16 threads; 17.8 M/s on 1 thread) | 98.2 to 122.1 M photons/s (16 threads; 12.8 M/s on 1 thread, scalar C) | Valid Woodcock probability (`0 <= mc_woodcock_prob <= 1`), Compton energy ratio (`0 <= mc_compton_ratio <= 1`), energy non-increase (`0 <= E' <= E`), non-negative voxel dose (`0 <= E_dep <= E`), `mc_cos_clamp` (`[-1, 1]`), `mc_sin2_from_cos` (`[0, 1]`), 3D voxel bounds (`mc_voxel_in_bounds`), 16-lane `mc_compton_step16` bounds with `l0` and `l15` equivalence |
| `examples/vina_dock/` | 33,554,432 AutoDock Vina ligand-pose × 512-atom pocket pairs (`f32[16]`, 0 `vsqrtps`, 0 libm) | 13.09 G pairs/s (16 threads; 1.52 G/s on 1 thread) | 9.85 G pairs/s (16 threads; 1.35 G/s on 1 thread) | Steric repulsion non-negativity and `d >= 0` vanishing (`vina_repulsion`), purely repulsive derivative (`vina_repulsion_deriv <= 0`), `[0, 1]` hydrophobic and H-bond piecewise-linear invariants (`vina_hydrophobic`, `vina_hbond`), `8.0 Å` cutoff vanishing (`vina_cutoff_mask`), `[-1, 64]` weighted energy envelope (`vina_weighted_energy`), exact IEEE 754 Newton's 3rd law (`vina_pair_force`), 16-lane `vina_terms_step16` bounds with `l0` and `l15` equivalence |
| `examples/ctdna_call/` | 4,194,304 cfDNA loci × 8 VAFs = 33.55M Beta-Binomial evals (4-way Montgomery + Estrin log `f32[16]`) | **6,255.0 M evals/s** (16 threads, **1.01×** vs C; 883.1 M/s on 1 thread) | 6,212.2 M evals/s (16 threads; 896.4 M/s on 1 thread) | `[0, 1]` effective alt-read probability (`ctdna_eff_prob`, `ctdna_eff_prob16`), non-negative bounded `ctdna_log1p_exp_neg`, overflow-free stabilized log-sum-exp (`max(a, b) <= ctdna_lse2 <= max(a, b) + 1`), bounded non-negative LOD when `ll_alt >= ll_null` (`ctdna_lod_score`), interior VAF clamp (`ctdna_vaf_clamp`), Beta-Binomial shape positivity (`ctdna_bb_alpha`), rational sigmoid probability (`ctdna_posterior_prob`) |
| `examples/wfa_align/` (`wfa2`) | 32,768 × 1,024-bp long-read affine-gap WFA2 (`x=4, o=6, e=2`, SNPs + indels, `checkfree` `i32[16]` + `ctz` LCP) | 5,074.8 K reads/s (16 threads; 652.0 K/s on 1 thread) | 4,057.7 K reads/s (16 threads; 576.3 K/s on 1 thread) | Exact WFA2 insertion, deletion, and match/mismatch wavefront dominance (`wfa_next_i`, `wfa_next_d`, `wfa_next_m`) and 16-diagonal `wfa_next_m16` dominance with `l0` and `l15` scalar equivalence |
| `examples/wfa_align/` (`chain`) | 16,384 × 512 Minimap2-style anchor chaining DP (`i32[16]`, 64-anchor window) | 1,084.2 M anchors/s (16 threads; 108.0 M/s on 1 thread) | 972.0 M anchors/s (16 threads) | Non-overlapping anchor gain bounds (`chain_alpha`, `chain_alpha16`), exact non-negativity and symmetry of diagonal gap (`chain_gap_diff`), candidate score envelope (`chain_step_score`) |
| `examples/tumor_pde/` | 128³ coupled 3D Fisher–KPP tumor + oxygen PDE × 40 steps = 83.9M voxel-steps (`checkfree` FMA `min/max` `f32[16]`) | **9.64 G vox-steps/s** (16 threads, **1.32×** vs C; 1.20 G/s on 1 thread) | 7.33 G vox-steps/s (16 threads; 1.61 G/s on 1 thread) | 3D explicit CFL guard (`pde_cfl_ok`), finite clamped 7-point 3D stencil (`0 <= pde_diffuse_7pt <= 1`, `pde_diffuse_step16`), exact IEEE 754 diffusive flux antisymmetry (`pde_flux`, discrete mass conservation), Fisher–KPP proliferation bounds (`pde_fisher_growth`), tumor and oxygen `[0, 1]` reaction invariance (`pde_tumor_react`, `pde_oxygen_react`, `pde_clamp01`) |
| `examples/fusion_pic/` | 1,048,576 magnetized plasma particles × 32 steps = 33.55M relativistic Boris steps (`f32[16]`, 2-way Montgomery) | 11.38 G p-steps/s (16 threads; 0.94 G/s on 1 thread) | 7.36 G p-steps/s (16 threads; 0.87 G/s on 1 thread) | Pole-free Cayley denominator (`boris_inv_denom` in `[1/64, 1]`), bounded rotation vector (`boris_s_vec`), half-acceleration bounds (`boris_half_accel`), exact IEEE 754 cross-product antisymmetry (`boris_cross_comp`), relativistic `gamma^2 >= 1` (`boris_gamma_sq`, `boris_gamma_sq16`), bounded Boris rotation (`boris_rot_x`), periodic box wrap (`pic_wrap_pos`) |
| `examples/phylo_like/` | 2,097,152 alignment sites × 15 internal tree nodes = 31.46M Felsenstein node-sites (`f32[16]`, 16-taxon K80/HKY85) | 18.67 G node-sites/s (16 threads; 2.28 G/s on 1 thread) | 14.03 G node-sites/s (16 threads; 2.06 G/s on 1 thread) | Jukes-Cantor transition probability bounds (`phylo_jc_diag` in `[1/4, 1]`, `phylo_jc_off` in `[0, 1/4]`), non-negative finite 4-state Markov dot product (`phylo_dot4`), parent node and root site likelihood bounds (`phylo_node_state`, `phylo_site_like`), `2^-16` underflow-detector soundness (`phylo_needs_rescale`), bounded `2^16` rescaling (`phylo_rescale_up`), 16-site `phylo_prune_step16` bounds with `l0` and `l15` equivalence |
| `examples/rad_transfer/` | 1,048,576 columns × 64 atmospheric layers = 67.11M layer-columns (4-pack Montgomery Adding-Doubling `f32[16]`) | **16.80 G layer-cols/s** (16 threads, **1.06×** vs C; 1.77 G/s on 1 thread) | 15.90 G layer-cols/s (16 threads; 2.18 G/s on 1 thread) | Diffuse two-stream scattering realizability (`rad_gamma1` in `[1/8, 2]`, `rad_gamma2 <= rad_gamma1`), pole-free two-stream and Adding-Doubling denominators (`rad_two_stream_denom >= 1/16`, `rad_add_denom` in `[1/16, 1]`), unclamped Adding-Doubling monotonicity (`rad_add_refl >= r1`), transmittance bounds (`rad_add_trans`), strict IEEE 754 energy conservation (`0 <= R_tot + T_tot <= 1`, `rad_add_energy`), 16-column `rad_add_denom16` bounds with `l0` and `l15` equivalence |
| `examples/ct_recon/` | 128³ 3D Cone-Beam CT volume × 128 ramp-filtered projections = 268.4M voxel-projections (`checkfree` ZMM-pinned branchless f2i `f32[16]`) | **9.46 G vox-proj/s** (16 threads, **1.20×** vs C; 1.08 G/s on 1 thread) | 7.86 G vox-proj/s (16 threads; 1.09 G/s on 1 thread) | Pole-free perspective denominator (`fdk_proj_denom` in `[1, 20]`, `fdk_proj_denom16` with `l0` and `l15` equivalence), FDK inverse-square distance weight (`fdk_inv_w_sq` in `[0, 256]`), bounded detector coordinates (`fdk_det_coord`), convex 1D/2D bilinear detector resampling (`fdk_lerp1`, `fdk_bilerp`), finite voxel accumulation (`fdk_voxel_accum`), exact detector bounds guard (`fdk_in_detector`) |
| `examples/tsunami_swe/` | 512×512 coastal shelf + dry-beach 2D shallow-water tsunami × 128 steps = 33.55M cell-steps (`checkfree` 16-wide strip + vector tail, 5-way Montgomery) | **4.30 G cell-steps/s** (16 threads, **1.05×** vs C; 0.57 G/s on 1 thread) | 4.08 G cell-steps/s (16 threads; 0.62 G/s on 1 thread) | Symmetric interface bathymetry (`swe_z_star`), positivity-preserving Audusse hydrostatic reconstruction (`0 <= swe_h_recon <= h`, `swe_h_recon16` with `l0` and `l15` equivalence), pole-free Kurganov–Petrova velocity (`swe_desing_vel`), Rusanov mass flux with exact lake-at-rest well-balancing (`swe_rusanov_h_flux`), bounded momentum flux (`swe_rusanov_hu_flux`), non-negative depth update (`swe_depth_update`), CFL stability guard (`swe_cfl_ok`) |
| `examples/battery_spme/` | 262,144 heterogeneous Li-ion particles × 16 spherical radial shells × 256 steps = 1.07B shell-steps (`checkfree` `f32[16]`, SPMe + Butler–Volmer) | 225.72 G shell-steps/s (16 threads; 19.50 G/s on 1 thread) | 143.35 G shell-steps/s (16 threads; 17.09 G/s on 1 thread) | Interior lithium stoichiometry bounds (`batt_stoich_clamp` in `[1/64, 63/64]`), strictly positive exchange current density (`batt_j0_sq >= 1/512`, `batt_j0_sq16` with `l0` and `l15` equivalence), exact IEEE 754 charge/discharge antisymmetry (`batt_bv_sinh_poly`), exact IEEE 754 radial Fickian flux antisymmetry (`batt_radial_flux`), stoichiometry-preserving shell update (`batt_shell_update`), `[3.0, 4.5] V` OCV envelope (`batt_ocv_poly`), radial diffusion CFL guard (`batt_cfl_ok`) |
| `examples/seismic_fdtd/` | 128×128×64 3D Virieux staggered-grid elastic crust × 40 steps = 41.94M cell-steps (`checkfree` direct `simd for`, 9-field) | 4.23 G cell-steps/s (16 threads; 0.70 G/s on 1 thread) | 2.65 G cell-steps/s (16 threads; 0.67 G/s on 1 thread) | 3D elastic CFL guard (`seis_cfl_ok`), exact IEEE 754 staggered finite-difference antisymmetry (`seis_diff_fd`), velocity and Hooke's-law normal/shear stress bounds (`seis_vel_step`, `seis_vel_step16`, `seis_normal_stress_step`, symmetric `seis_shear_stress_step`), PML non-amplification (`|seis_pml_damp| <= |u|`), non-negative kinetic energy density (`seis_ke_density`) |
| `examples/cardiac_mono/` | 128×128×64 3D anisotropic Aliev–Panfilov myocardium × 64 steps = 67.11M voxel-steps (`checkfree` 32-voxel 2-way Montgomery + vector tail FMA) | **19.15 G vox-steps/s** (16 threads, **1.09×** vs C; **3.21 G/s** on 1 thread) | 17.58 G vox-steps/s (16 threads; 3.18 G/s on 1 thread) | 3D explicit diffusion CFL guard (`card_cfl_ok`), exact IEEE 754 gap-junction flux antisymmetry (`card_diff_flux`), transmembrane potential `[0, 1]` invariance (`card_clamp01`, `card_u_step`, `card_u_step16`), resting-state equilibrium (`u = 0 -> card_ap_react = 0`), pole-free recovery rate (`card_eps_rate >= 1/64`), recovery gate `[0, 4]` invariance (`card_v_step`) |
| `examples/wildfire_spread/` | 256×256 Rothermel surface fire + 2D upwind smoke plume × 128 steps = 8.39M cell-steps (`checkfree` `simd for x in 1..nx-1`) | 7.94 G cell-steps/s (16 threads; 1.33 G/s on 1 thread) | 6.31 G cell-steps/s (16 threads; 1.29 G/s on 1 thread) | 2D advection-diffusion CFL guard (`wf_cfl_ok`), Rothermel cubic moisture damping `[0, 1]` (`wf_moisture_damp`), non-negative spread rate with zero-intensity equilibrium (`wf_rothermel_ros`), monotone `[0, 1]` fuel consumption (`wf_fuel_burn`, `wf_fuel_burn16`), upwind-diffusion smoke flux with zero-wind uniform equilibrium (`wf_smoke_flux`), bounded smoke and temperature updates (`wf_smoke_step`, `wf_temp_step`) |
| `examples/epi_seir/` | 65,536 metapopulation SEIR scenarios × 365 days = 23.92M region-days (register-resident `checkfree` `simd for`, Padé(1,1) prob) | 42.43 G reg-days/s (16 threads; 2.91 G/s on 1 thread) | 40.75 G reg-days/s (16 threads; 2.79 G/s on 1 thread) | Monotone Padé(1,1) transition probability `[0, 1]` with zero-rate identity (`epi_prob_step`), disease-free force of infection (`epi_foi`), bounded compartment flows `0 <= d <= comp` (`epi_flow`, `epi_flow16`), monotone susceptible depletion (`epi_s_next`), `[0, 1]` compartment invariance (`epi_e_next`, `epi_i_next`), monotone immunity accumulation (`epi_r_next`) |
| `examples/mri_cs/` | 512×512 Shepp-Logan brain phantom 4× undersampled FISTA Compressed Sensing MRI × 32 iters = 8.39M pixel-iters (4-barrier fused `checkfree` SIMD FFT + Haar + TV) | **367.90 M pix-iters/s** (16 threads, **1.29×** vs C; **51.50 M/s** on 1 thread) | 284.70 M pix-iters/s (16 threads; 35.60 M/s on 1 thread) | L1 soft-thresholding shrinkage & exact deadzone (`mri_soft_thresh`, `mri_soft_thresh16`), orthonormal Haar approximation/detail with constant-signal zero (`mri_haar_lo`, `mri_haar_hi`), k-space convex data-consistency projection with exact `0`/`1` boundaries (`mri_dc_step`), FISTA Nesterov momentum fixed points (`mri_nesterov_extrap`), TV divergence fixed point (`mri_tv_step`), physical `[0, 64]` magnitude projection (`mri_mag_clamp`) |
| `examples/cryo_em/` | 16,384 noisy CTF-modulated Cryo-EM particles × 512 refs × 128 shells = 1.07B comparisons (4-particle register-blocked `checkfree` `simd for`) | **271.75 G cmp/s** (16 threads, **1.38×** vs C; **32.28 G/s** on 1 thread) | 197.47 G cmp/s (16 threads; 22.91 G/s on 1 thread) | Exact-DC CTF phase (`cryo_ctf_phase`), bounded CTF amplitude (`cryo_ctf_amp`), SFU-free Padé(0,1) B-factor envelope (`cryo_envelope`), pole-free Wiener filter with exact zero crossing (`cryo_wiener_filter`, `cryo_wiener_filter16`), non-negative residual (`cryo_sq_diff`), non-positive log-likelihood weight (`cryo_log_weight`), pole-free FSC ratio (`cryo_fsc_term`), plus mechanical non-vacuity witnesses (`"check-non-vacuity": true`) |
| `examples/protein_evo/` | AlphaFold2/3 Evoformer Triangle Multiplicative Update (`N = 256, C = 64 = 1.07B` MACs, single fused `par for` 4-row-blocked `checkfree` `simd for` + IPA) | **259.27 G tri-mac/s** (16 threads, **1.67×** vs C; **34.26 G/s** on 1 thread) | 155.64 G tri-mac/s (16 threads; 31.46 G/s on 1 thread) | SFU-free rational sigmoid (`evo_sigmoid_pade`, `evo_sigmoid_pade16`), gated projection (`evo_gate_proj`), triangle pair term (`evo_tri_term`), pole-free LayerNorm denominator (`evo_ln_denom`), non-negative 3D IPA squared distance (`evo_dist_sq`), IPA spatial logit (`evo_ipa_logit`), gated residual preservation (`evo_res_update`), plus mechanical non-vacuity witnesses (`"check-non-vacuity": true`) |
| `examples/flash_attn/` | Online-Softmax FlashAttention-2 (`H = 32, T = 512, D = 64`, `Bc = 32` `O(T)` memory, 4-query-row `checkfree` `simd for`) | 515.28 GFLOP/s (16 threads; 58.57 GFLOP/s on 1 thread) | 441.02 GFLOP/s (16 threads; 46.69 GFLOP/s on 1 thread) | Exact causal masking (`fa_causal_score`), running-max dominance (`fa_online_max`, `fa_online_max16`), non-positive overflow-free rescaling shift (`fa_rescale_shift`), strictly positive pole-free denominator (`fa_online_denom`), bounded accumulator (`fa_online_acc`), pole-free output normalization (`fa_final_norm`), backward `dS` (`fa_bwd_ds`), plus mechanical non-vacuity witnesses (`"check-non-vacuity": true`) |
| `examples/rkl2_sts/` | Astrophysics-to-Medicine RKL2 Super-Time-Stepping 3D Neumann diffusion (`128×128×64`, `T = 144.0`, `3×36 = 108` stages vs `960` explicit Euler steps) | **112.11 G eff-vox-steps/s** (16 threads, **3.44×** vs C Euler; **19.72 G/s** on 1 thread) | 32.61 G eff-vox-steps/s (16 threads; 6.14 G/s on 1 thread) | Legendre stage weights (`rkl2_b_coeff`, `rkl2_w1`), sound super-CFL gate (`rkl2_super_cfl_ok`), delta-form 7-point Laplacian and 3-term stage updates with **exact IEEE 754 constant-field equilibrium preservation** (`rkl2_laplacian_7pt`, `rkl2_stage1_step`, `rkl2_stage_step`, `rkl2_stage_step16`), Strang `[0, 1]` reaction (`rkl2_strang_react`), plus mechanical non-vacuity witnesses |
| `examples/cryo_bnb/` | BVH/Metric-Tree Branch-and-Bound Cryo-EM Orientation Matching (`16,384 × 2,048 × 128 = 4.29B` eq. cmps, `98.44%` pruned, exact argmax) | **3,717.94 G eff-cmp/s** (16 threads, **10.71×** vs C AVX-512, **8.03×** scaling; **463.27 G/s** on 1 thread) | 347.17 G eff-cmp/s (16 threads; 44.87 G/s on 1 thread) | Non-negative residual (`bnb_sq_diff`, `bnb_sq_diff16`), **exact IEEE 754 monotone partial-distance accumulation** (`bnb_partial_monotone`) and early-exit gate (`bnb_partial_prune`), Reverse Triangle Inequality lower bound (`bnb_tri_lb`) and sound cluster pruning gates (`bnb_cluster_prune`, `bnb_sq_prune_gate`), monotone upper-bound update (`bnb_best_update`), plus mechanical non-vacuity witnesses |

All twenty-seven computational science engines match their C baselines on runtime diagnostics: `sw_sum = 15055134` and `my_sum = 201989600` in `dna_align`, `spikes = 245760` and `v10 = [-75.1, 40.3] mV` in `hodgkin_huxley`, NVE energy drift `dE/E = 2.4e-5` with momentum drift `|p|/N < 1e-7` in `molecular_dynamics`, exact log-likelihood sum `-7897196.0` with `ref_max_err = 6e-7` in `pair_hmm`, `boys_max_err = 5.1e-7` and `pbe_max_rel = 8.7e-7` in `quantum_chem`, `ref_max_rel = 3.76e-5` and checksum `1006358336.0` in `pme_electrostatics`, exact energy conservation `E_err = 0.0000000` with `dep_frac = 0.3689` in `mc_dose`, `E = 479014.7` and `ref_max_err = 2.9e-5` in `vina_dock`, exact `calls = 117248` in `ctdna_call`, exact Gotoh DP score parity and `chn_sum = 131429632` in `wfa_align`, `mass_err = 0.0000000` with `tumor_mass = 4144.9` in `tumor_pde`, `B_dE/E = 0.0000000` with `KE = 809677.0` in `fusion_pic`, exact `ll = -19473202.7` with `ref_max_rel = 2.8e-6` in `phylo_like`, exact `sum_R = 215165.1` with `max_RT = 0.466044` and `ref_max_err = 5e-7` in `rad_transfer`, exact `sum = 16639.9` with `ref_max_err = 1e-7` in `ct_recon`, exact `lake_err = 0.0000000` and `vol_err = 0.0000000` (`vol = 1851345.9`) in `tsunami_swe`, `li_err = 4e-7` with `ref_max_err = 4.7e-6` (`v_avg = 3.7595 V`) in `battery_spme`, exact `eq_err = 0.0000000` and `ke = 1.34` in `seismic_fdtd`, exact `rest_err = 0.0000000` with `u_sum = 54315.5` in `cardiac_mono`, exact `eq_err = 0.0000000` with `burned = 2442.4` and `smoke = 4884.8` in `wildfire_spread`, exact `dfe_err = 0.0000000` with `pop_err = 5.1e-6` and `r_sum = 63632.8` in `epi_seir`, exact `PSNR: 25.93 -> 27.33 dB` with `sum = 64084.9` in `mri_cs`, exact `acc = 99.88%`, `fsc = 0.3646`, and `ll_sum = -7857.9` in `cryo_em`, exact `z_sum = 215.5` and `ipa = 101.7` in `protein_evo`, exact `o_sum = -265.6`, `bwd = 0.02`, and `max_err = 1e-7` in `flash_attn`, exact `eq_err = 0.0` with `mass = 524287.99` (exact `524288.0`) in `rkl2_sts`, and exact `ref_sum = 16768999` (`d2_sum = 2832.8`, `100.00%` brute-force argmax parity) in `cryo_bnb`. The molecular dynamics benchmark runs fastest at `GOOSE_THREADS=8` (one thread per physical Zen 5 core, matching its 8 periodic slabs) because SMT thread contention and barrier wakeup latency affect sub-0.3 ms force steps at 16 threads.

## Ray tracer renders and performance

All five 1280×720 Rattle benchmark scenes (`256` samples per pixel, `4` bounces) rendered by `examples/ray_tracer/`:

| `stairs` (27 primitives) | `town` (6.3K primitives) | `desk` (5.2M primitives) |
| :---: | :---: | :---: |
| ![stairs render](renders/stairs.jpg) | ![town render](renders/town.jpg) | ![desk render](renders/desk.jpg) |

| `room` (5.9M primitives) | `hall` (11.4M primitives) |
| :---: | :---: |
| ![room render](renders/room.jpg) | ![hall render](renders/hall.jpg) |

Measured on the same Ryzen 7 9800X3D with 16 threads at 1280×720, 256 samples per pixel, and 4 bounces. The `goose-asm` (`-O3`) column compiles Goose-emitted C (`goose -o out.c`) with `clang -O3 -march=native -mtune=native`. The `goose-pure` column is pure Goose compiled with `goose build --simd native` and no `crowd_asm.h`. The `rust-avx512-asm` column is the upstream Rattle reference binary, and Intel Embree 4 uses the same raygen, shading, scatter, dice tables, and tile scheduling with `libembree4` user-geometry callbacks.

| Scene | `goose-asm` (`-O3`) | `rust-avx512-asm` | Intel Embree 4 | `goose-pure` | Parity against ref (`goose-asm`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `stairs` (27) | 0.576 s | **0.568 s** | 0.797 s | 0.80 s | MAE 0.0001, 85.23 dB |
| `town` (6.3K) | **1.277 s** | 1.490 s | 1.838 s | 1.88 s | MAE 0.0023, 70.67 dB |
| `desk` (5.2M) | **12.876 s** | 13.584 s | 29.150 s | 21.7 s | MAE 0.3505, 49.20 dB |
| `room` (5.9M) | **12.631 s** | 13.036 s | 21.396 s | 21.5 s | MAE 0.1722, 53.78 dB |
| `hall` (11.4M) | **17.427 s** | 18.939 s | 32.209 s | 31.3 s | MAE 1.1935, 42.06 dB |
| **5-scene geomean** | **4.612 s** | 4.906 s | 7.826 s | 7.181 s | |
| **3-large geomean** | **14.152 s** | 14.968 s | 27.184 s | 24.472 s | |

Embree 4 builds BVHs 3 to 3.7× faster (`178` to `386 ms` compared to `534` to `1355 ms` on the large scenes), while the 240-ray software-prefetched crowd traversal and 16-wide sphere packets in Goose pull ahead on incoherent diffuse tracing.

## Layout

| Path | Contents |
| --- | --- |
| `bin/goose-antt` | POSIX launcher (`emit`, `verify`, `audit`) that builds and runs the native Goose verifier (`src/main.goose`) |
| `src/` | Pure-Goose `goose-antt` verifier: arena AST, lexer, recursive-descent parser, JSON manifest validator, AnTT type/model/loop/needs emitters, FFI boundary auditor, runner, CLI, and native self-tests (`tests.goose`) |
| `goose_logic/` | AnTT formal semantics for Goose (`Words` with two's-complement wrap, Euclidean modulo, and bitwise shifts; `Vectors` for integer SIMD types `U8x16`, `U8x64`, `I16x16`, `I16x32`, `I32x16`, `U32x16`, and `U64x8`; `Slices` for `List` folds, `tabulate`, and exact `gs_chunk` `par for` partitions; `Floats` with exact `as! uW` wrapping, float bit-casts, `Double3`, `Float3`, `F32x8`, `F32x16`, `F64x8`; and self-tests) |
| `examples/ray_tracer_pure/` | Pure Goose ray-tracer optics, `binary64` and `binary32` math, BVH bounds, and 16-wide `simd for l in 16` kernels verified against upstream Rattle specs |
| `examples/ray_tracer/` | Full Goose `plain` and `fast` path tracer (`optics.goose`, `plain.goose`, `bvh.goose`, `fast.goose`, `crowd_asm.h`, `scene_io.goose`, `stairs.goose`, `main.goose`) with AnTT proofs and FFI audit |
| `examples/rounding/` | IEEE 754 `binary32` tie-mending and bit-cast kernels verified against unmodified upstream Rattle `rounding` specs |
| `examples/chunks/` | Parallel row numbering with `par for` and `.chunk()` verified against unmodified upstream Rattle `chunks` specs |
| `examples/zlib/` | RFC 1950/1951 zlib header, Adler-32, stored block, and canonical Huffman kernels plus RFC 1951 tables mounted into unmodified upstream Rattle `zlib/format` specs |
| `examples/dna_align/` | 2-bit DNA reverse-complement, 64-wide `u8[64]` AVX-512 Smith-Waterman aligner with 32-wide `i16[32]` overflow fallback, and 8-wide `u64[8]` Myers 64-bit bit-parallel edit distance with `par for` batching |
| `examples/hodgkin_huxley/` | 16-wide AVX-512 SoA Hodgkin-Huxley spiking neural network simulator with algebraic exponential sharing, Estrin Rush-Larsen decays, Montgomery batch inversion, 4-pack blocking, and PPM waveform trace output |
| `examples/molecular_dynamics/` | 3D liquid-Argon Lennard-Jones shifted-force molecular dynamics engine with GROMACS-style 2D-column 4×16 cluster pairs, verified cyclic Newton's 3rd law half-lists, SIMD-pruned Verlet neighbor lists, and Velocity-Verlet NVE integration |
| `examples/pair_hmm/` | GATK HaplotypeCaller Pair-HMM Forward engine with 2-row register-blocked 16-wide `f32[16]` AVX-512 fast path, verified `f32` underflow fallback to exact `f64`, and `par for` active-region batching |
| `examples/quantum_chem/` | 16-wide AVX-512 Boys function `F_0..F_4` (`[6/6]` Padé + downward recursion + bit-cast `rsqrt` asymptotic branch) and DFT PBE exchange-correlation functional over 3D Becke quadrature grids with zero libm calls in hot loops |
| `examples/pme_electrostatics/` | 16-wide AVX-512 biomolecular Ewald/PME short-range electrostatics (`erfc(alpha*r)/r`) and C12/C6 Lennard-Jones pair forces with 2-way Montgomery batch inversion, magic-add `exp(-x^2)`, and exact IEEE 754 Newton's 3rd law |
| `examples/mc_dose/` | 16-wide AVX-512 SPMD clinical radiotherapy Monte Carlo photon transport over a 64³ heterogeneous thoracic CT phantom using Woodcock delta-tracking, Klein-Nishina Compton scattering, and worker-private 3D dose grids |
| `examples/vina_dock/` | 2-ligand × 16-receptor AVX-512 AutoDock Vina virtual drug screening engine (gauss1, gauss2, steric repulsion, hydrophobic, H-bond scoring + analytical force gradients) over an L1-resident 512-atom receptor pocket |
| `examples/ctdna_call/` | 16-wide AVX-512 liquid-biopsy ctDNA somatic variant caller evaluating a cancellation-free 8-point VAF Beta-Binomial log-likelihood ratio sweep with stabilized log-sum-exp marginalization |
| `examples/wfa_align/` | Long-read affine-gap Wavefront Alignment (WFA2, 16-diagonal `i32[16]` + 64-bit `ctz` LCP) and 16-predecessor AVX-512 Minimap2-style anchor chaining DP |
| `examples/tumor_pde/` | 128³ 3D tumor microenvironment Fisher–KPP reaction–diffusion PDE solver (`checkfree` 16-wide AVX-512 7-point stencil + `par for` Z-slice parallelization) |
| `examples/fusion_pic/` | 2-pack Montgomery-batched 16-wide AVX-512 relativistic Boris Particle-in-Cell fusion plasma pusher (`0 vsqrtps`, `1 vdivps` per 32 particles, exact pure-B energy conservation) |
| `examples/phylo_like/` | 16-wide AVX-512 Felsenstein phylogenetic tree-pruning likelihood engine over a 16-taxon viral phylogeny (`K80`/`HKY85` 4-state Markov transition matrices, zero libm in pruning loops) |
| `bench/` | Goose benchmark and Pareto-frontier tracker (`main.goose`, `bench_exec.h`, `main.build`) plus git-tracked baseline history (`results.csv`) |
| `renders/` | Compact 1280×720 JPEG renders of the five Rattle scenes produced by `examples/ray_tracer/` |
| `skills/antt/` | Official AnTT proof-authoring skill from `anthropics/rattle` (`SKILL.md`, Apache-2.0) |
| `skills/goose/` | Distilled Goose language reference, standard library map, and SIMD/parallel/BCE playbook (`SKILL.md`, `references/stdlib.md`, `references/spec_and_idioms.md`) |
| `tasks/TODO.md` | Development log, benchmark history, and prioritized computational science roadmap |

## Setup

`goose-antt` requires the Goose compiler (`goose`), a C compiler (`clang` or `gcc`), and AnTT (`antt` and `antt-core`) built from `anthropics/rattle`. No Python runtime is required.

1. Clone `anthropics/rattle` into `upstream/rattle` and build `antt` and `antt-core`:

```sh
git clone https://github.com/anthropics/rattle.git upstream/rattle
cargo build --release --manifest-path upstream/rattle/antt/Cargo.toml -p antt -p antt-core
cp upstream/rattle/antt/target/release/antt upstream/rattle/antt/target/release/antt-core bin/
```

2. Run `./bench/setup.sh` to detect `clang`/`gcc`, build upstream `aardappel/goose` into `bin/goose` if missing, and build `bin/goose-antt.bin` and `bin/goose-bench` (or put `goose` on `PATH` / set `GOOSE_BIN=/path/to/goose`).

## Verification commands

Run the native Goose verifier self-test suite (parser, soundness, FFI-policy, and multi-output SIMD rejections):

```sh
GOOSE_CC=clang ./bin/goose build src/tests.goose -o /tmp/goose-antt-tests && /tmp/goose-antt-tests
```

Check `goose_logic` directly with `antt` and `antt-core`:

```sh
ANTT_CACHE_DIR=/tmp/goose-logic-cache ./bin/antt check -j 4 goose_logic/src
./bin/antt-core --kernel proved --allow-native-ext nat --show GooseLogic.Tests.all_ok /tmp/goose-logic-cache
```

Verify and audit all thirty examples from a fresh cache:

```sh
for pkg in ray_tracer_pure ray_tracer rounding chunks zlib dna_align hodgkin_huxley molecular_dynamics pair_hmm quantum_chem pme_electrostatics mc_dose vina_dock ctdna_call wfa_align tumor_pde fusion_pic phylo_like rad_transfer ct_recon tsunami_swe battery_spme seismic_fdtd cardiac_mono wildfire_spread epi_seir mri_cs cryo_em protein_evo goose_torch; do
  ./bin/goose-antt verify "examples/$pkg" --no-cache --core
  ./bin/goose-antt audit "examples/$pkg"
done
```

Set `GOOSE_ANTT_ROOT` if invoking `bin/goose-antt` from a moved checkout. Remove generated verification caches with `rm -rf examples/*/.goose-antt`.

Run the built-in spec bug-finder (static spec linter, 4,096-sample IEEE 754 boundary fuzzer, and AnTT mutation fuzzer) on any package to catch weak postconditions, vacuous preconditions, unconstrained parameters, or uncoupled hot loops:

```sh
./bin/goose-antt fuzz examples/rad_transfer --max-mutants 16
./bin/goose-antt fuzz examples/ct_recon --max-mutants 16
```

## Building and running examples

Build any example with `goose build --simd native` (using `GOOSE_CC=clang`):

```sh
# Ray tracer (built-in or saved .bin scene to P6 PPM)
GOOSE_CC=clang goose build --simd native examples/ray_tracer/main.goose -o raytracer
GOOSE_THREADS=16 ./raytracer fast stairs 1280 720 --stats > stairs.ppm

# DNA alignment (smoke test + 16-thread GCUPS benchmark)
GOOSE_CC=clang goose build --simd native examples/dna_align/main.goose -o dna_align
GOOSE_THREADS=16 ./dna_align --bench

# Hodgkin-Huxley spiking network (benchmark or voltage waveform PPM)
GOOSE_CC=clang goose build --simd native examples/hodgkin_huxley/main.goose -o hodgkin_huxley
GOOSE_THREADS=16 ./hodgkin_huxley --bench
./hodgkin_huxley --trace trace.ppm

# 3D Lennard-Jones molecular dynamics (NVE conservation + 32,000-atom benchmark)
GOOSE_CC=clang goose build --simd native examples/molecular_dynamics/main.goose -o molecular_dynamics
GOOSE_THREADS=8 ./molecular_dynamics --bench

# GATK Pair-HMM Forward variant-calling engine (262,144 read-haplotype pairs)
GOOSE_CC=clang goose build --simd native examples/pair_hmm/main.goose -o pair_hmm
GOOSE_THREADS=16 ./pair_hmm --bench

# Quantum chemistry Boys F_0..F_4 + DFT PBE XC grid (33.55M points)
GOOSE_CC=clang goose build --simd native examples/quantum_chem/main.goose -o quantum_chem
GOOSE_THREADS=16 ./quantum_chem --bench

# Biomolecular Ewald/PME short-range electrostatics + LJ (33.55M pairs)
GOOSE_CC=clang goose build --simd native examples/pme_electrostatics/main.goose -o pme_electrostatics
GOOSE_THREADS=16 ./pme_electrostatics --bench

# Clinical radiotherapy Monte Carlo dose transport (4.19M photons, 64^3 CT)
GOOSE_CC=clang goose build --simd native examples/mc_dose/main.goose -o mc_dose
GOOSE_THREADS=16 ./mc_dose --bench
```

### Benchmark and Pareto-frontier tracker

`bench/` builds and benchmarks both the twenty-one pure-Goose computational science engines and their portable native C baselines (`bench/c_baselines/*.c`, compiled with `-O3 -march=native -ffp-contract=fast -pthread`) on any host machine. Results are tracked in [`bench/results.csv`](bench/results.csv), classified against the Pareto frontier over `(1T throughput, MT throughput, error metric)` (`DOMINATES`, `PARETO`, `PARITY`, `REGRESSION`), and plotted directly in Goose (`bench/charts.goose` + `bench/tmpl.goose`):

```sh
# One-time setup on a new machine (detects clang/gcc, installs upstream goose if needed, builds bin/goose-bench)
./bench/setup.sh

# Compare current code against the tracked Pareto frontier (exit 1 on regression with --strict)
./bin/goose-bench run --runs 3 --strict

# Record new Goose + C results to bench/results.csv and regenerate SVG charts
./bin/goose-bench run --runs 3 --record --label my-opt

# Inspect the current Pareto frontier, compare snapshots, or regenerate SVG charts
./bin/goose-bench frontier
./bin/goose-bench compare --base baseline --head my-opt
./bin/goose-bench plot
```

### Upstream SOTA library comparisons (Tier 2)

To distinguish Goose codegen parity (Tier 1 `bench/c_baselines/*.c`) from algorithmic competitiveness against published open-source C/C++ libraries, [`bench/sota/run_sota.sh`](bench/sota/run_sota.sh) clones and builds official upstream libraries natively (`clang -O3 -march=native`) and runs them on the exact same inputs and thread counts:

| Workload | Verified pure Goose (1T / 16T) | Official upstream SOTA library (1T / 16T) | Ratio (16T) | Checksum & algorithm note |
| --- | ---: | ---: | ---: | --- |
| Myers edit distance (`1.05M × 64×256`) | **272.9 / 2,847.0 GCUPS** | [Edlib](https://github.com/Martinsos/edlib) (`EDLIB_MODE_NW`): 8.8 / 78.9 GCUPS | **36.1×** | Exact `my_sum = 201989600`; Goose batches 16 pairs across AVX-512 `u64[8]` vs Edlib's single-pair scalar loop |
| Smith-Waterman (`131K × 256×256`) | **137.0 / 1,205.5 GCUPS** | [Parasail](https://github.com/jeffdaily/parasail) (AVX2 striped `sat`): 12.4 / 135.9 GCUPS | **8.9×** | Goose batches 64 pairs in `u8[64]` (linear gap, `sw_sum = 15055134`); Parasail aligns 1 pair at a time (Gotoh affine gap, `sw_sum = 15020997`) |
| Affine-gap WFA2 (`32K × 1024 bp`, SNPs + indels) | **652.0 / 5,074.8 K reads/s** | [WFA2-lib](https://github.com/smarco/WFA2-lib) (`-O3 -march=native`): 327.7 / 2,817.9 K reads/s | **1.80×** | Exact `wfa_sum = 2079232` (`X=4, O=6, E=2`); 8-slot even-score ring buffer + branchless `checkfree` 16-diagonal AVX-512 updates + dirty-range clearing (**1.99×** on 1T) |
| DFT PBE exchange-correlation (`33.55M` Becke grid pts) | **669.8 / 7,779.0 M pts/s** | [Libxc 7.3](https://gitlab.com/libxc/libxc) (`XC_GGA_X_PBE` + `XC_GGA_C_PBE`, `xc_gga_exc`): 9.2 / 100.5 M pts/s | **77.4×** | Specialized AVX-512 `f32` minimax + Montgomery batch inversion (`rel_err = 9e-7` vs `f64`) against general `f64` `libm` Libxc (**72.8×** on 1T) |

```sh
./bench/sota/run_sota.sh
```

### AnTT-verified Goose GPU compute vs CUDA 13.5 (RTX 5080)

`goose-antt compile-gpu` compiles idiomatic, `goose check`-verified Goose GPU kernels (`gpu/*_kernels.goose`, importing the AnTT-verified `examples/*/*_core.goose` packages directly via `import ... from "..."`) into Vulkan 1.4 SPIR-V modules via Goose's built-in `embed_shader("comp", ...)` — with **zero hand-written GLSL** across all 46 GPU compute shaders — and dispatches them through a headless Vulkan compute runtime ([`gpu/vk_compute.h`](gpu/vk_compute.h), zero `vulkan-dev` headers, zero UI windows). On an **NVIDIA GeForce RTX 5080**, AnTT-unlocked SFU elimination, clamp elimination, Montgomery batch inversion, fused Radix-8 FFT+DC+IFFT, and fused 32×64 `Vec4` contractions beat standard CUDA 13.5 (`nvcc -O3 -arch=native`, even with `--use_fast_math`), NVIDIA cuFFT, and NVIDIA cuBLAS:

| Engine (RTX 5080, 100% idiomatic Goose) | AnTT-verified Goose GPU | Standard CUDA 13.5 (`-O3` / `fast_math`) | Same-algo / Library CUDA 13.5 | Goose vs CUDA (`-O3` / best) |
| --- | ---: | ---: | ---: | ---: |
| **Epidemic SEIR** (`gpu/epi_seir_kernels.goose`, `7.65B` region-days) | **1,856.0 G reg-days/s** (`4.12 ms`) | 1,126.4 / 1,258.9 G/s | 1,861.3 G/s (`4.11 ms`) | **1.65×** / **1.47×** |
| **Hodgkin-Huxley** (`gpu/hh_kernels.goose`, `2.10B` neuron-steps) | **239.6 B neuron-steps/s** (`8.75 ms`) | 84.4 / 200.6 B/s | 238.8 B/s (`8.78 ms`) | **2.84×** / **1.19×** |
| **Quantum Chem Boys `F_0..F_4`** (`gpu/qchem_kernels.goose`, `1.34B` quartets) | **526.6 G pts/s** (`2.55 ms`) | 275.0 / 478.0 G/s | 516.9 G/s (`2.60 ms`) | **1.91×** / **1.10×** |
| **Compressed Sensing MRI FISTA** (`gpu/mri_cs_kernels.goose`, `512×512×32`, 4× accel, `PSNR: 24.74 -> 35.60 dB`) | **2,118.7 slices/s** (`0.47 ms/slice`) | 609.8 slices/s (`1.64 ms`, Radix-2 SMEM) | 1,833.1 (`C2C`) / 2,109.3 (`R2C`) slices/s (**cuFFT**) | **3.47×** / **1.16× C2C** (**1.00× R2C**) |
| **Cryo-EM 3D Orientation Matching** (`gpu/cryo_em_kernels.goose`, `4.29B` CTF cmps, `acc = 100.00%`) | **5.05 T cmp/s** (`0.85 ms`) | — | 4.82 T cmp/s (`0.89 ms`, **NVIDIA cuBLAS SGEMM 2×**) | **1.05× vs cuBLAS** |
| **AlphaFold2/3 Evoformer Triangle Update** (`gpu/protein_evo_kernels.goose` + `protein_evo_tc_kernels.goose`, `N = 256, C = 128 = 2.15B` MACs) | **4.88 T tri-mac/s** (`0.44 ms`, Tensor Core; `4.77 T` FP32) | — | 2.12 T tri-mac/s (`1.01 ms`, **NVIDIA cuBLAS StridedBatched**) | **2.30× vs cuBLAS** |
| **Online-Softmax FlashAttention-2 (Strict FP32)** (`gpu/flash_attn_kernels.goose`, `B=8, H=8, D=64, T=512/1024/2048`, `O(T)` mem) | **12.44 / 16.12 / 19.14 TFLOP/s** (`0.173 / 0.533 / 1.795 ms`) | — | 12.17 / 14.39 / 15.93 TFLOP/s (`0.177 / 0.597 / 2.156 ms`, **PyTorch 2.11 SDPA FP32**) | **1.02× / 1.12× / 1.20× vs PyTorch 2.11** |
| **Online-Softmax FlashAttention-2 (Blackwell Tensor Cores)** (`gpu/flash_attn_tc_kernels.goose`, `VK_KHR_cooperative_matrix`, FP32 I/O & accum) | **33.87 / 44.02 / 50.79 TFLOP/s** (`0.063 / 0.195 / 0.677 ms`) | — | 12.17 / 14.39 / 15.93 TFLOP/s (`0.177 / 0.597 / 2.156 ms`, **PyTorch 2.11 SDPA FP32**) | **2.81× / 3.06× / 3.18× vs PyTorch 2.11** |
| **RKL2 Super-Time-Stepping 3D Diffusion** (`gpu/rkl2_sts_kernels.goose`, `128×128×64`, `T = 144.0`, `3×36` stages vs `960` Euler steps) | **1,289.18 G eff-vox-steps/s** (`0.781 ms`, `mass = 524287.98`) | 237.90 G/s (`4.231 ms`, **CUDA 13.5 Explicit Euler Graph**) | — | **5.42× vs CUDA 13.5** |
| **Branch-and-Bound Cryo-EM Matching** (`gpu/cryo_bnb_kernels.goose`, `16K × 2K × 128`, `98.44%` pruned, exact `ref_sum = 16768999`) | **14.02 T eff-cmp/s** (`0.306 ms`) | — | 5.02 T eff-cmp/s (`0.856 ms`, **NVIDIA cuBLAS SGEMM**) | **2.79× vs cuBLAS** |

```sh
./gpu/run_gpu_bench.sh
```

### Goose-Torch GPU deep learning: MNIST & Karpathy `nanoGPT` (RTX 5080)

Built directly on top of the zero-axiom AnTT-verified [`examples/goose_torch/`](examples/goose_torch/README.md) primitives (`gt_relu`, `gt_relu_bwd`, `gt_gelu_approx`, `gt_softmax_shift`, `gt_cross_entropy`, `gt_rmsnorm_denom`, `gt_causal_mask`, `gt_adamw_step`, `gt_relu16`), with all 28 ML GPU shaders (7 MNIST + 21 nanoGPT) written in idiomatic, `goose check`-verified Goose and compiled to Vulkan SPIR-V via `goose-antt compile-gpu`:

- **Real MNIST handwritten digit recognition (`gpu/mnist_kernels.goose` + `gpu/mnist_train_gpu.goose`)**: `784 -> 256 -> 10` MLP trained end-to-end on all 60,000 official MNIST training images (10 epochs = 600K image-steps) in **311.1 ms GPU / 325.5 ms wall time** (`1.84 M imgs/s`), reaching **97.71% held-out test accuracy** (`test_loss = 0.0795`, all 10,000 test images evaluated in `0.86 ms`).
- **Karpathy `nanoGPT` (`gpu/nanogpt_gpu.goose` vs [`gpu/bench_karpathy_nanogpt.py`](gpu/bench_karpathy_nanogpt.py))**: Complete 2-layer Pre-LN Transformer (`418,688` params, `C=128`, 4-head causal self-attention with AnTT-verified zero future-token leakage, RMSNorm, SFU-free GELU MLP, AdamW) trained end-to-end on Tiny Shakespeare (1,000 steps = 4.10M tokens) + 160-token `B=1` autoregressive inference on the RTX 5080:
  - **Goose-Torch GPU (100% idiomatic Goose kernels in [`gpu/nanogpt_kernels.goose`](gpu/nanogpt_kernels.goose) compiled via `goose-antt compile-gpu` to Vulkan SPIR-V, zero hand-written GLSL, AnTT-verified pure IEEE 754 `f32`)**: Train **877.8 ms** (`4,666.3 K tok/s`, loss `4.235 -> 1.653`), Inference **18.88 ms** (`8,472 tok/s`, `0.118 ms/tok`). **1.25x faster** than PyTorch eager (`1,096 ms`), **1.06x faster** than `torch.compile` (`934 ms`), and **2.20x faster** than `torch.compile` on `B=1` inference (`41.52 ms`).
  - **Karpathy's upstream `nanoGPT` (`PyTorch 2.11+cu128` eager / `torch.compile`, cuBLAS + FlashAttn, `410,368` params)**: Train **1,096 ms** (`3,737 K tok/s`) / **934 ms** (`4,385 K tok/s`, loss `3.336 -> 1.796`), Inference **41.91 ms** (`3,818 tok/s`) / **41.52 ms** (`3,853 tok/s`).
  - Goose-Torch GPU beats PyTorch 2.11 on both training (`877.8 ms` vs `1,096 ms` eager / `934 ms` `torch.compile`, lower final loss `1.653` vs `1.790`) and `B=1` autoregressive inference (`18.88 ms` vs `41.52 ms`, **2.20x faster**) with zero Python, CUDA, cuBLAS, or hand-written GLSL dependencies.

```sh
./gpu/run_ml_gpu.sh
```

## How verification works

For each package with a `goose-antt.json` manifest, `goose-antt verify` runs these steps:

1. Runs `goose check --stats` on `entry` and `goose check` on every file listed in `sources`.
2. Runs `goose doc` on every source file and confirms that all contracted functions and `model-fns` exist uniquely and are not `extern` declarations.
3. Scans all `.goose` files in the package tree recursively and rejects any `extern` declaration not listed in `allow-ffi` (defaulting to zero allowed FFI declarations).
4. Lowers parsed Goose structs, enums, const tables, type aliases, and pure functions (including `match` expressions, multi-return tuples, slice `for` folds, `par for` over `.chunk()`, and `simd for l in 8`, `16`, `32`, or `64` loops) into `.goose-antt/{types,model,needs,verify}`, refusing declared axioms, tautological postconditions, recursion, mutable `T&` parameters, and non-tail early returns.
5. Runs `bin/antt check -j 4 .goose-antt/verify/src`, mounting Goose-generated `types` libraries directly into unmodified upstream Rattle or domain specifications.
6. Runs `bin/antt-core --kernel proved --show verify.seal .goose-antt/.cache` with each manifest's `native-extensions` (`nat`, plus `char` and `string` in `examples/chunks`) to recheck the transitive proof closure in the proved AnTT kernel.

## Proved scope and trust boundary

All thirty-three examples verify with zero axioms and zero holes.

- `examples/ray_tracer_pure` (12 contracts, 0 externs) proves `binary64` exactness and rounding (`p_fixed`, `p_point`, `p_fraction`, `p_color`, `p_die`, `p_develop_tone`, `p_develop`), `binary32` exactness (`f_fixed`), all 12 BVH containment inequalities (`box1_join`), `IsI16` bounds (`sat_add_i16`), 16-lane center-ray `Rounds binary32` (`simd16_sphere_discriminant`), and 16-lane `IsMinF32` (`simd16_select_closer`), plus type-checked witnesses for `picture`, `SpecConverges`, `HitIsFirst`, and `Quadratic` against Goose-generated `Rattle.optics.types`.
- `examples/ray_tracer` (13 contracts, 27 audited externs) proves `p_fixed`, `p_point`, `p_fraction`, `p_color`, `p_die`, `p_develop_tone`, and `p_develop` in `plain.goose`, `f_fixed`, `f_point`, `box1_join`, and `sat_add_i16` in `bvh.goose`, and the 16-lane tree bounds `reduce_min16` and `reduce_max16` in `fast.goose`.
- `examples/rounding` (13 contracts, 0 externs) proves `listed`, `mend`, all nine upstream `binary32` tie-mending chains covering the 31 Rattle bit patterns, and `f32_abs_bits` / `f32_sign_bit` against unmodified `Rattle.rounding.specs`.
- `examples/chunks` (2 contracts, 0 externs) proves `number_rows_chunked` (using real Goose `par for` and `.chunk()`) and `number_rows` against unmodified `Rattle.chunks.specs`.
- `examples/zlib` (10 contracts, 0 externs) mounts Goose-generated RFC 1951 constant tables as `Rattle.format.types` and proves `is_header`, `stored_size`, `adler32`, `adler32_trailer`, `stored_block_header`, and five canonical Huffman checks against unmodified `Rattle.format.specs`.
- `examples/dna_align` (13 contracts, 0 externs) proves 2-bit Watson-Crick complement involution, `par for` reverse-complement involution on all valid DNA sequences, `gc_count` fold equivalence, saturating `i16` overflow-flag soundness, scalar, 64-lane `u8` (`sw_cell_u8_fast`, `sw_step64_u8`), and 32-lane `i16` (`sw_step32_i16`) Smith-Waterman DP equivalence and overflow freedom, branchless 4-way 2-bit DNA mask selection (`myers_eq_select`, `myers_eq_select8`), and Myers (1999) Theorem 1 bit-vector equivalence to Levenshtein DP on all 64 rows plus `pv & mv == 0` invariance and exact score updates across scalar and 8-lane `u64[8]` (`myers_step64`, `myers_score_delta`, `myers_advance8`).
- `examples/hodgkin_huxley` (14 contracts, 0 externs) proves singularity-free `vtrap_patch` finiteness and strict positivity for `x` in `[-128, 128]` (covering the `x = 0` removable singularities at `V = -40 mV` and `-55 mV`), 3-way and 4-way Montgomery batch inversion finiteness, range bounds, and `2^-20` reciprocal accuracy (`hh_batch_inv3`, `hh_batch_inv4`), degree-3 Estrin Rush-Larsen decay finiteness and `[0, 1]` invariance under exact IEEE 754 `binary32` (`exp_poly3_decay`), rational and fused unclamped `[0, 1]` gating invariance (`hh_gate_inf`, `gate_step_scalar`, `gate_step16`, `gate_step_fused`, `gate_step_fused16`, `gate_step_rat`), equilibrium voltage bounds (`hh_v_inf`, `hh_v_inf_ext`), and the `[-77, +50] mV` envelope (`voltage_step_scalar`, `voltage_step16`).
- `examples/molecular_dynamics` (16 contracts, 0 externs) proves `wrap_pbc` box containment, `min_image` `[-L/2, L/2]` containment and exact IEEE 754 antisymmetry, shifted-force Lennard-Jones bounds, zero force beyond cutoff, cutoff continuity at `r = 2.5` for double-division (`lj_coeff_inner`, `lj_coeff_scalar`, `lj_coeff16`), single-division (`lj_coeff_fast_inner`, `lj_coeff_fast_scalar`), and zero-sqrt bit-cast `rsqrt` (`lj_coeff_div_rsqrt_inner`, `lj_coeff_div_rsqrt_scalar`) kernels, exact IEEE 754 Newton's 3rd law (`lj_pair_force`, `lj_pair_force_fast`, `lj_pair_force_div_rsqrt`), exact tournament antisymmetry and totality of both cyclic (`cyclic_half_keep`) and periodic adjacent slab (`slab_half_keep`) N3L schedulers, and 16-lane `verlet_drift16` / `verlet_kick16` bounds plus algebraic time-reversibility of Velocity-Verlet over `ℝ`.
- `examples/pair_hmm` (10 contracts, 0 externs) proves `phmm_prior_f32` match and mismatch emission bounds, one-step `f32` (`[0, 2^122]`) and `f64` (`[0, 2^502]`) 3-state DP cell finiteness and non-negativity (`phmm_cell_m_f32`, `phmm_cell_i_f32`, `phmm_cell_d_f32`, `phmm_cell_m_f64`, `phmm_cell_i_f64`, `phmm_cell_d_f64`), underflow-trigger soundness (`phmm_needs_f64` guaranteeing `acc >= 2^-93` whenever accepted), and all-lane bounds plus `l0` and last-lane scalar DP equivalence for 16-lane `f32[16]` and 8-lane `f64[8]` (`phmm_step16_f32`, `phmm_step8_f64`).
- `examples/quantum_chem` (10 contracts, 0 externs) proves pole-free `[6/6]` Padé `boys_f4_pade` finiteness on `[0, 20]`, downward Boys recursion (`boys_downward_step`, `boys_downward16`) and asymptotic branch (`boys_asymp_f0`, `boys_asymp_step`) non-negativity and bounds, Becke grid low-density guard (`pbe_rho_guard >= 2^-40`), Lieb-Oxford exchange enhancement bound (`1 <= pbe_fx(s^2) <= 1.805`, covering `binary32(1.804)`), derivative monotonicity (`0 <= pbe_dfx_ds2 <= 1/4`), negative exchange energy (`pbe_x_energy <= 0`), and all-lane `pbe_x_step16` bounds with `l0` and `l15` scalar equivalence.
- `examples/pme_electrostatics` (8 contracts, 0 externs) proves pole-free A&S 7.1.26 `pme_as_t` (`[0, 1]`), `pme_erfcx_poly` and `pme_damping` bounds, `pme_elec_coeff` and `pme_lj_coeff` finiteness, cutoff vanishing (`pme_cutoff_mask == 0` whenever `r2 >= rc2`), exact IEEE 754 Newton's 3rd law (`pme_pair_force`), and all-lane `pme_elec_step16` bounds with `l0` and `l15` scalar equivalence.
- `examples/mc_dose` (8 contracts, 0 externs) proves valid Woodcock probability (`0 <= mc_woodcock_prob <= 1`), Compton energy ratio (`0 <= mc_compton_ratio <= 1`), photon energy non-increase (`0 <= mc_compton_energy <= E`), non-negative voxel dose deposition (`0 <= mc_deposit_energy <= E`), `mc_cos_clamp` (`[-1, 1]`), `mc_sin2_from_cos` (`[0, 1]`), exact 3D CT voxel bounds (`mc_voxel_in_bounds`), and all-lane `mc_compton_step16` bounds with `l0` and `l15` scalar equivalence.
- `examples/vina_dock` (8 contracts, 0 externs) proves steric repulsion (`vina_repulsion`, `vina_repulsion_deriv`), piecewise-linear hydrophobic and H-bond scoring in `[0, 1]` (`vina_hydrophobic`, `vina_hbond`), cutoff vanishing (`vina_cutoff_mask`), weighted pair energy finiteness (`vina_weighted_energy`), exact IEEE 754 Newton's 3rd law (`vina_pair_force`), and 16-lane `vina_terms_step16` bounds with `l0` and `l15` equivalence.
- `examples/ctdna_call` (8 contracts, 0 externs) proves effective allele-fraction probability (`ctdna_eff_prob`, `ctdna_eff_prob16`), non-negative `log1p(exp(-d))` (`ctdna_log1p_exp_neg`), stabilized log-sum-exp (`ctdna_lse2`), LOD non-negativity when `ll_alt >= ll_null` (`ctdna_lod_score`), VAF clamping (`ctdna_vaf_clamp`), Beta-Binomial concentration positivity (`ctdna_bb_alpha`), and posterior probability in `[0, 1]` (`ctdna_posterior_prob`).
- `examples/wfa_align` (8 contracts, 0 externs) proves WFA2 affine-gap wavefront monotonicity (`wfa_next_i`, `wfa_next_d`, `wfa_next_m`, `wfa_next_m16`), non-overlapping anchor chaining gain (`chain_alpha`, `chain_alpha16`), non-negative symmetric diagonal gap (`chain_gap_diff`), and candidate score bounds (`chain_step_score`).
- `examples/tumor_pde` (8 contracts, 0 externs) proves 3D explicit CFL soundness (`pde_cfl_ok`), finite clamped 7-point 3D stencil (`pde_diffuse_7pt`, `pde_diffuse_step16`), exact IEEE 754 diffusive flux antisymmetry (`pde_flux`), Fisher-KPP proliferation bounds (`pde_fisher_growth`), and `[0, 1]` reaction invariance (`pde_tumor_react`, `pde_oxygen_react`, `pde_clamp01`).
- `examples/fusion_pic` (8 contracts, 0 externs) proves pole-free Cayley denominator (`boris_inv_denom` in `[1/64, 1]`), bounded rotation vector (`boris_s_vec`), half-acceleration bounds (`boris_half_accel`), exact IEEE 754 cross-product antisymmetry (`boris_cross_comp`), relativistic `gamma^2 >= 1` (`boris_gamma_sq`, `boris_gamma_sq16`), bounded Boris rotation (`boris_rot_x`), and periodic domain wrap (`pic_wrap_pos`).
- `examples/phylo_like` (8 contracts, 0 externs) proves Jukes-Cantor transition probability bounds (`phylo_jc_diag`, `phylo_jc_off`), non-negative finite 4-state Markov dot product (`phylo_dot4`), parent node and root site likelihood bounds (`phylo_node_state`, `phylo_site_like`), `2^-16` underflow-detector soundness (`phylo_needs_rescale`), bounded `2^16` rescaling (`phylo_rescale_up`), and 16-site `phylo_prune_step16` bounds with `l0` and `l15` equivalence.
- `examples/rad_transfer` (8 contracts, 0 externs) proves two-stream scattering realizability (`rad_gamma1`, `rad_gamma2 <= rad_gamma1`), pole-free two-stream and Adding-Doubling denominators (`rad_two_stream_denom`, `rad_add_denom`, `rad_add_denom16`), unclamped reflectance monotonicity (`rad_add_refl >= r1`), transmittance bounds (`rad_add_trans`), and strict IEEE 754 energy conservation (`0 <= R_tot + T_tot <= 1`, `rad_add_energy`).
- `examples/ct_recon` (8 contracts, 0 externs) proves pole-free perspective denominator (`fdk_proj_denom`, `fdk_proj_denom16`), FDK inverse-square distance weight (`fdk_inv_w_sq`), scaled detector coordinate bounds (`fdk_det_coord` up to `d_sd <= 512`), convex 1D/2D bilinear detector resampling (`fdk_lerp1`, `fdk_bilerp`), finite voxel accumulation (`fdk_voxel_accum`), and detector bounds guard (`fdk_in_detector`).
- `examples/tsunami_swe` (8 contracts, 0 externs) proves symmetric interface bathymetry (`swe_z_star`), Audusse positivity-preserving hydrostatic reconstruction (`0 <= swe_h_recon <= h`, `swe_h_recon16`), pole-free Kurganov–Petrova dry-bed velocity (`swe_desing_vel`), Rusanov mass flux with exact lake-at-rest well-balancing (`swe_rusanov_h_flux`), momentum flux bounds (`swe_rusanov_hu_flux`), non-negative depth update (`swe_depth_update`), and CFL stability (`swe_cfl_ok`).
- `examples/battery_spme` (8 contracts, 0 externs) proves interior lithium stoichiometry bounds (`batt_stoich_clamp`), strictly positive exchange current density (`batt_j0_sq`, `batt_j0_sq16`), exact IEEE 754 charge/discharge antisymmetry (`batt_bv_sinh_poly`), exact IEEE 754 radial Fickian flux antisymmetry (`batt_radial_flux`), stoichiometry-preserving shell update (`batt_shell_update`), `[3.0, 4.5] V` OCV envelope (`batt_ocv_poly`), and radial diffusion CFL stability (`batt_cfl_ok`).
- `examples/seismic_fdtd` (8 contracts, 0 externs) proves 3D elastic CFL stability (`seis_cfl_ok`), exact IEEE 754 staggered finite-difference antisymmetry (`seis_diff_fd`), velocity and Hooke's-law stress bounds (`seis_vel_step`, `seis_vel_step16`, `seis_normal_stress_step`, symmetric `seis_shear_stress_step`), PML non-amplification (`seis_pml_damp`), and non-negative kinetic energy density (`seis_ke_density`).
- `examples/cardiac_mono` (8 contracts, 0 externs) proves 3D diffusion CFL stability (`card_cfl_ok`), exact IEEE 754 gap-junction flux antisymmetry (`card_diff_flux`), transmembrane potential `[0, 1]` invariance (`card_clamp01`, `card_u_step`, `card_u_step16`), resting-state equilibrium (`card_ap_react`), pole-free recovery rate positivity (`card_eps_rate`), and `[0, 4]` recovery gate invariance (`card_v_step`).
- `examples/wildfire_spread` (8 contracts, 0 externs) proves 2D advection-diffusion CFL stability (`wf_cfl_ok`), Rothermel cubic moisture damping `[0, 1]` (`wf_moisture_damp`), non-negative spread rate with zero-intensity equilibrium (`wf_rothermel_ros`), monotone `[0, 1]` fuel consumption (`wf_fuel_burn`, `wf_fuel_burn16`), upwind-diffusion smoke flux with zero-wind uniform equilibrium (`wf_smoke_flux`), and bounded smoke/temperature updates (`wf_smoke_step`, `wf_temp_step`).
- `examples/epi_seir` (8 contracts, 0 externs) proves monotone Padé(1,1) transition probability `[0, 1]` with zero-rate identity (`epi_prob_step`), disease-free force of infection (`epi_foi`), bounded compartment flows `0 <= d <= comp` (`epi_flow`, `epi_flow16`), monotone susceptible depletion (`epi_s_next`), `[0, 1]` compartment invariance (`epi_e_next`, `epi_i_next`), and monotone immunity accumulation (`epi_r_next`).
- `examples/mri_cs` (8 contracts, 0 externs) proves L1 soft-thresholding shrinkage and exact deadzone (`mri_soft_thresh`, `mri_soft_thresh16`), orthonormal Haar approximation/detail with constant-signal zero (`mri_haar_lo`, `mri_haar_hi`), k-space convex data-consistency projection with exact `0`/`1` boundaries (`mri_dc_step`), FISTA Nesterov momentum fixed points (`mri_nesterov_extrap`), TV divergence fixed point (`mri_tv_step`), and physical `[0, 64]` magnitude projection (`mri_mag_clamp`).
- `examples/cryo_em` (8 contracts + 8 mechanical non-vacuity witnesses, 0 externs) proves exact-DC CTF phase (`cryo_ctf_phase`), bounded CTF amplitude (`cryo_ctf_amp`), SFU-free Padé(0,1) B-factor envelope (`cryo_envelope`), pole-free Wiener filter with exact zero crossing (`cryo_wiener_filter`, `cryo_wiener_filter16`), non-negative residual (`cryo_sq_diff`), non-positive log-likelihood weight (`cryo_log_weight`), and pole-free FSC ratio (`cryo_fsc_term`).
- `examples/protein_evo` (8 contracts + 8 mechanical non-vacuity witnesses, 0 externs) proves SFU-free rational sigmoid (`evo_sigmoid_pade`, `evo_sigmoid_pade16`), gated projection (`evo_gate_proj`), triangle pair term (`evo_tri_term`), pole-free LayerNorm denominator (`evo_ln_denom`), non-negative 3D IPA squared distance (`evo_dist_sq`), IPA spatial logit (`evo_ipa_logit`), and gated residual preservation (`evo_res_update`).
- `examples/flash_attn` (8 contracts + 8 mechanical non-vacuity witnesses, 0 externs) proves exact causal masking (`fa_causal_score`), running-max dominance (`fa_online_max`, `fa_online_max16`), non-positive overflow-free rescaling shift (`fa_rescale_shift`), strictly positive pole-free denominator (`fa_online_denom`), bounded online output accumulation (`fa_online_acc`), pole-free output normalization (`fa_final_norm`), and backward `dS` bounds with exact zeroing (`fa_bwd_ds`).
- `examples/goose_torch` (9 contracts, 0 externs) proves ReLU non-negativity and dominance (`gt_relu`, `gt_relu16`), ReLU subgradient zeroing (`gt_relu_bwd`), SFU-free GELU boundedness and zero preservation (`gt_gelu_approx`), overflow-free max-shifted softmax (`gt_softmax_shift`), non-negative cross-entropy (`gt_cross_entropy`), pole-free RMSNorm denominator (`gt_rmsnorm_denom`), exact causal self-attention future masking (`gt_causal_mask`), and bounded AdamW updates (`gt_adamw_step`).

`goose-antt` verifies pure Goose at the lowered source and model level. The trusted base includes the Goose front end, C code generation, the C compiler, the `goose-antt` lowering pass, AnTT (`antt` and `antt-core`), the AnTT native extensions declared in each manifest (`nat` across packages, plus `char` and `string` in `examples/chunks`), and any `extern` FFI kernels listed in `allow-ffi` (`crowd_asm.h` in `examples/ray_tracer`). Whole-program driver loops (full path-tracing loops, Smith-Waterman multi-row drivers, Triple-Padé evaluation in `hh_step_2packs_inter`, GROMACS cluster-list assembly, the 2-row Pair-HMM driver loop in `pair_hmm_read_vs_16haps`, the `quantum_chem` and `pme_electrostatics` 2-pack FMA helpers, the `mc_dose` lockstep transport loop, and `crowd_asm.h` kernels) are outside the contracted kernel set.

## Rationale

High-throughput scientific code usually forces a split between readable reference code and hand-tuned C, C++, or assembly intrinsics. In this repository, Goose and AnTT divide the work cleanly.

Goose handles parallelism, memory safety, and native SIMD code generation on its own. Its borrow and effect checker enforces disjoint `.chunk()` writes, index-only writes, and side-effect freedom inside `par for`, while `simd for` lowers directly to native AVX-512 vectors. AnTT does not speed up generated machine code and does not prove `par for` race freedom; Goose already provides those guarantees.

AnTT is what makes aggressive kernel optimizations safe to adopt. Dropping `exp()`, `sqrt()`, and `[0, 1]` clamps, introducing bit-cast `rsqrt`, switching to 8-bit dynamic programming with overflow fallbacks, or partitioning Newton's 3rd law across periodic slabs all introduce failure modes that smoke tests easily miss: silent NaNs at removable singularities (`V = -40 mV` and `-55 mV`), gate values drifting outside `[0, 1]`, asymmetric rounding breaking `F(-dr) == -F(dr)`, or wrap-around bugs dropping or double-counting atom pairs. Zero-axiom AnTT proofs check those invariants across the full input domain under exact IEEE 754 `binary32` and `binary64` semantics.

## Where this approach helps

Workstation-class prototyping is the most immediate beneficiary. Running 65,536 Hodgkin-Huxley neurons at over 11 billion neuron-steps per second, one million DNA alignments in under 10 ms, 33.5 million quantum-chemistry or PME evaluations in a few milliseconds, or 4.2 million radiotherapy photons in ~25 ms on an 8-core desktop CPU turns parameter sweeps and model exploration from batch jobs into interactive runs without requiring a GPU cluster.

The single-source structure also helps code review and reproducibility. Domain scientists and reviewers can inspect the short pure-Goose kernel files (`dna_core.goose`, `hh_core.goose`, `md_core.goose`, `pair_hmm_core.goose`, `qchem_core.goose`, `pme_core.goose`, `mc_core.goose`) instead of auditing separate Python reference scripts and opaque AVX-512 intrinsic files that drift apart over time. Because every `extern` declaration is gated by `allow-ffi` and audited by `goose-antt audit`, all twenty-one computational science engines compile with zero FFI escape hatches.

## Remaining gaps

- **Outer driver loops are not yet verified.** AnTT verifies the contracted pure kernels, not the orchestration code in `main.goose` (such as neighbor-list construction, halo buffer indexing, or calling `verlet_drift16` with the right time-step argument). Those paths still rely on Goose's type/bounds/effect checker and runtime conservation or checksum assertions.
- **Production scientific ecosystems need more than core kernels.** The twenty-one engines cover core numerical, Monte Carlo, and bit-parallel kernels, not full production suites. Real lab workflows also need synaptic connectivity and multi-compartment morphology for neuroscience, bonded terms and reciprocal-space FFTs for biomolecular MD, affine-gap CIGAR traceback with FASTQ/BAM/VCF I/O for genomics, and full DICOM/cross-section tables for clinical radiotherapy.
- **Upstream Goose SIMD intrinsics leave further performance on the table.** Upstream Goose's `codegen_spmd.h` currently lowers `math::mul_add` as a scalar call per lane (`LF_CALL`) rather than a vector FMA instruction, and has no hardware `vrsqrt14ps` lane operation. Prototyping vector `LF_FMA` in Goose's SPMD backend (emitting 254 `vfmadd.*zmm` instructions) lifted `hodgkin_huxley` to 12.98 B neuron-steps/s on 16 threads (1.83 B/s on 1 thread) with exact spike counts, and compiling Goose's emitted C with `clang -O3` lifted `molecular_dynamics` to 125.2 M atom-steps/s on 8 threads. The committed examples intentionally remain compatible with unmodified upstream Goose (`aardappel/goose`).
- **Sequential setup steps during neighbor-list rebuilds.** In `examples/molecular_dynamics/main.goose`, `bin_and_pack_atoms` and `build_ghost_directory` still run sequentially during neighbor-list rebuilds, though coarse `par for w in 0..n_workers` chunking in `reduce_kick_and_drift` and `refresh_ghosts` now achieves `7.99×` scaling on 8 physical cores (`142.01 M atom-steps/s`, `1.22×` vs C).

## License

Apache License 2.0 (SPDX `Apache-2.0`). See [LICENSE](LICENSE). Upstream Goose and the specifications cloned into `upstream/rattle` are also licensed under Apache-2.0 by their authors.
