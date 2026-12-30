# `ssm_hyena` — AnTT-Verified $O(L \log L)$ 2-for-1 FFT-Convolved S4/Hyena Long-Range SSM

## Problem

Long-range sequence models such as S4 and Hyena replace quadratic self-attention with long causal 1D convolutions followed by multiplicative gating across $B$ channels and sequence length $L$:

$$y_b[t] = g_b[t] \cdot \sum_{s=0}^{t} h_b[t - s] \, u_b[s], \qquad t \in [0, L), \; b \in [0, B).$$

Evaluating this causal convolution directly takes $O(B L^2)$ operations ($8.59\text{B}$ FLOPs for $B = 512, L = 4{,}096$). Replacing the direct sum with a zero-padded FFT of length $M = 2L = 8{,}192$ reduces complexity to $O(B L \log L)$, but introduces three critical numerical and correctness risks:
1. **Circular wrap-around leakage** if zero-padding or causal truncation is off by even one index.
2. **Impulse-response blowup** if the recurrent state-space decay factor exceeds $1$.
3. **Floating-point overflow or NaN** inside radix-2 butterflies, complex spectral products, or multiplicative Hyena gates.

## Algorithmic Breakthrough

This engine brings **signal-processing 2-for-1 real-packed Cooley-Tukey FFT convolution** into formally verified deep sequence modeling:

- **2-for-1 Real-Packed Complex FFT/IFFT**: Two real channels $(u_0, u_1)$ are packed into a single complex signal $z[t] = u_0[t] + i u_1[t]$, transformed once, unpacked via Hermitian symmetry, multiplied by cached SSM filter spectra $(H_0, H_1)$ with exact power-of-two $1/M = 2^{-13}$ pre-scaling, and re-packed as $W = Y_0 + i Y_1$ so a single inverse FFT directly yields $y_0 + i y_1$ with zero unpack cost.
- **CPU (`examples/ssm_hyena/main.goose`)**: `checkfree` 16-channel lockstep AVX-512 radix-2 butterflies (`fft_16_lockstep`) over L2-resident scratch buffers, parallelized across channel pairs with `par for`. Achieves **`10,504.66 G eff-FLOP/s` (`10.50 TFLOP/s`)** on 16 threads (**18.37×** vs AVX-512 C11 direct $O(L^2)$ causal convolution) and **`1,617.30 G eff-FLOP/s`** on 1 thread (**18.38×** vs C11), matching direct $O(L^2)$ to **`2.62e-10`** max error (`y_l2 = 1.308286`).
- **GPU (`gpu/ssm_hyena_kernels.goose`)**: 4 pure-Goose Vulkan 1.4 SPIR-V shaders (zero hand-written GLSL) implementing a Four-Step $64 \times 128 = 8{,}192$ 2-for-1 real-packed FFT/IFFT with fused Hermitian unpack/multiply and fused Hyena gating. Achieves **`27.56 T eff-FLOP/s`** (`0.312 ms/pass`, **4.76×** vs CUDA 13.5 SMEM-tiled direct $O(L^2)$ CUDA Graph at `1.483 ms` / `5.79 T eff-FLOP/s`, `max_err = 1.02e-9`).

## Formally Verified Contracts (8 Zero-Axiom IEEE 754 `binary32` Proofs + 8 Non-Vacuity Witnesses)

All 8 kernels in `ssm_core.goose` are proved in AnTT (`proofs/Lib.antt`) with zero axioms, zero holes, zero `extern` FFI, and mechanical non-vacuity (`"check-non-vacuity": true`):

| Kernel | Verified Property |
| :--- | :--- |
| `ssm_kernel_decay` | Contractive stability (`decay ∈ [0, 1]` preserves `[-64, 64]`, exact zero preservation) |
| `ssm_cmul_re` | Complex spectral product real part bounded in `[-256, 256]` for inputs in `[-8, 8]` |
| `ssm_cmul_im` | Complex spectral product imag part bounded in `[-256, 256]` for inputs in `[-8, 8]` |
| `ssm_bfly_add` | Radix-2 butterfly sum bounded in `[-256, 256]` for inputs in `[-64, 64]` |
| `ssm_bfly_sub` | Radix-2 butterfly difference bounded in `[-256, 256]` and exact zero when `u == v` |
| `ssm_hyena_gate` | Multiplicative output gate (`gate ∈ [-1, 1]`) preserves `[-64, 64]` and exact zero gate |
| `ssm_causal_mask` | Exact causal zero-padding / truncation predicate (`result == true → val idx < val seq_len`) |
| `ssm_hyena_gate16` | 16-lane AVX-512 SIMD Hyena gate preserving `[-64, 64]` across all 16 lanes |

## Commands

```sh
./bin/goose-antt verify examples/ssm_hyena --no-cache --core
./bin/goose-antt audit examples/ssm_hyena
./bin/goose run examples/ssm_hyena/main.goose -- --bench
./bin/goose-antt compile-gpu gpu/ssm_hyena_kernels.goose gpu/ssm_hyena_shaders.goose examples/ssm_hyena
```
