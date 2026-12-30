---
name: goose
description: "Goose programming language reference, idioms, and high-performance systems/SIMD/parallel playbook (distilled from aardappel/goose docs). Use whenever writing, optimizing, debugging, or reviewing `.goose` code, running `goose check` / `goose build` / `goose run`, tuning `simd for` / `par for` / `par simd for` / BCE / `checkfree fn` / `abortfree fn` / SoA / index types / relative references, or translating C++ or Rust patterns into Goose."
---

# Goose Language Skill

Goose compiles a whole program from one root `.goose` file to C (AOT via `goose build`) or runs it in-process via vendored TinyCC (`goose run`). There is no general heap (`malloc`), no garbage collector, no reference counting, and no destructors. Dynamic data lives on statically counted **data stacks** (virtual address reservations with bump pointers and guard pages).

For full standard library signatures see [references/stdlib.md](references/stdlib.md). For BCE rules, `const for`, coroutines, `linear` handles, FFI/packages, and C++/Rust translations see [references/spec_and_idioms.md](references/spec_and_idioms.md).

## Core mental model

- **Four size classes**: `fixed` (native stack/registers), `variable` (size chosen at construction, frozen after), `resizable` (`T[>..]` grow-only or `T[>..<]` grow-shrink, always at the top of its own data stack), and `root` (`root struct`, owns independent resizable fields on separate data stacks; local/global only).
- **Stable addresses and O(1) cleanup**: `push` on `T[>..]` is a pointer bump with no reallocation and no moves. References and slices into `T[>..]` stay valid across arbitrary pushes. Scope exit frees all data stacks created in that scope with a single pointer reset.
- **No implicit copies of non-fixed values**: Fixed values copy on `=`. Non-fixed lvalues bind by reference at ref/slice/untyped destinations and require explicit `copy(x)` to duplicate. Non-fixed returns and `push(...)` construct directly in the caller's destination (guaranteed NRVO/RVO when returning one named local on all paths).
- **Transparent references (`T&`) and optionals (`T?`)**: No `*` or `->`. `r = v` writes the pointee; bind or rebind a reference with `.=` (`let r .= xs[i];`); compare addresses with `.==` and `.!=`. `T?` is a nullable reference (0 = null, zero overhead) narrowed by `if`, `while`, `guard`, `assert`, or `!= null` on variables (bind fields/elements with `.=` first).
- **`let` vs `var` vs `const`**: `let` prevents reassigning the binding, not mutating its contents (`let xs = [1, 2]; xs[0] = 9;` is valid). `const` applies shallowly to the first `&` or `[:]` on the base type (`const u8[:]`, `const (u8[:])&`). Top-level untyped `let`/`const` with constant initializers adapt to any fitting integer or float type.
- **Packed structs and two-mode enums**: Structs have alignment 1 with zero implicit padding (`pad n` or bare `pad` adds alignment). Enums choose storage at the use site: fixed mode (`Shape`, indexable, variant replaceable, copies in `match`) vs variable mode (`Shape..`, exact variant size, sequential in arrays, allows mutable interior `&` refs in `match`). Case functions (`fn area(c: Shape.Circle)`) dispatch over an enum via exhaustive jump table.
- **Exact arithmetic**: No C integer promotion (`u8 + u8` is 8-bit). `%` is **Euclidean** (`-7 % 3 == 2`, always in `[0, |b|)`), which enables BCE on `x % n`. Unsigned wraps everywhere; signed aborts in `--debug` and wraps in release. `/` truncates toward zero; div/mod by 0 and `i64.min / -1` always abort. `x as T` checks range in `--debug` and wraps in release; `x as! T` always wraps/truncates (`NaN -> 0` for float-to-int). Implicit FP contraction is disabled globally (`fp-contract=off`); use `math::mul_add` explicitly.
- **Memberwise aggregate arithmetic**: `+ - * / %` and unary `-` apply elementwise to matching structs or fixed arrays of all ints or all floats, with scalar broadcast on `*` and `/`. Warning: on `mat` and `quat`, `*` is elementwise; use `mul(a, b)` for matrix or Hamilton product.

## Array family quick reference

| Syntax | Class | Elements | Notes |
| --- | --- | --- | --- |
| `T[k]` | fixed | fixed | No metadata; inline `k` elements |
| `T[]`, `T[u8..u64]`, `T[varint]` | variable | fixed or variable | Frozen after construction; variable elements are sequential |
| `T[..k]` | fixed | fixed | Inline capacity `k`, grows/shrinks within `k` |
| `T[..]` | variable | fixed | Runtime cap `[..cap]`, grows/shrinks within `cap` |
| `T[>..]` | resizable | fixed or variable | Default grow-only; shrinkable when no live ref/slice/holder exists |
| `T[>..<]` | resizable | fixed | Grow-shrink stack/heap; refs/slices live in variables only |
| `T[:]` | slice | fixed or variable | `{ data, len }` view; arrays coerce automatically; `^k` is `len - k` |

Only the **last** field of an ordinary `struct` may be resizable, and array elements can never be resizable. For multi-vector owners, use `root struct` (passed by `Owner&`), `slot_pool<T>`, or `slice_pool<T>`.

## High-performance Goose playbook

### 1. `simd for` (SPMD vectorization)

`simd for` executes `W = GS_VBITS / U` iterations per vector step (SSE2 128-bit, NEON 128-bit, AVX2 256-bit, AVX-512 512-bit) with a scalar tail. Always inspect lowering with `goose check --simd-report`.

- **Match vector unit width `U`**: `U = max(min_varying_bits, max_varying_bits / 4)`. Mixing `u8` with `f32` inside `simd for` forces `U = 8`, splitting every `f32` across 4 vector registers (up to 20x slowdown). Store narrow inputs (such as DNA bases or flags) as `u32` when mixing with `f32`, or widen `u8` in a separate pass.
- **Keep `i64` narrow in 32-bit loops**: `i64` takes 2 registers in an `f32` loop unless BCE proves `i32` range (e.g., `while k < 256`, `h & 255`, `as i32`). Avoid `floor(x) as i64` inside `simd for`; use `as i32` or `as! u32`.
- **Zero libm calls in hot lanes**: Builtins `sqrt`, `floor`, `ceil`, `trunc`, float `abs`, `binary::bits_of_f32` / `f32_of_bits`, and `std` `min`/`max`/`clamp`/`abs` vectorize natively. Other `extern pure fn` calls (`sin`, `cos`, `exp`, `log`, `pow`) execute **scalar per lane**. Replace them with pure-Goose Padé/Chebyshev polynomials, range reduction, or IEEE bit-cast `rsqrt`/`rcbrt` + Newton-Raphson.
- **FMA opt-in**: Mark math helpers `inline fn` and call `math::mul_add(x, y, z)` so Goose inlines them before SIMD lowering and fuses `vfmadd` on AVX2+/AVX-512/arm64.
- **Avoid `PerLane` / scalar fallbacks**:
  - Do not call multi-return functions (`let a, b = f(x)`) inside `simd for`; they cannot inline and run lane-by-lane. Return a small fixed `struct` or split into single-return `inline fn`s.
  - Do not call `recursive fn`, `simd fn`, or enum case-dispatch inside `simd for` (compile errors).
  - Do not use `defer`, varying `a.chunk(i, n)`, jumps inside expressions, or explicitly typed index binders (`simd for x, i: u32 in xs`) in `simd for`.
  - Keep struct-of-arrays (`f32[16]` packs or `root struct` columns) instead of AoS; contiguous `a[i]` loads beat strided `for &p in ps` and computed gathers (`table[k]`). Scatters (writes at computed indices) are compile errors.
- **Elementwise `GS_VEC` and `simd fn`**: On clang/gcc, arithmetic on fixed structs/arrays of 2, 4, 8, or 16 floats of one width emits vector ops automatically outside `simd for`. Use `simd fn` on non-`simd for` loops that clang auto-vectorizes (avoid LUTs; prefer branchless arithmetic and row-update order).

### 2. `par for` and `par simd for` (multithreading)

- **Static contiguous partitioning**: `par for` splits the range evenly across `GOOSE_THREADS` (default `hardware_threads() - 1 - hardware_threads() / 16`; `GOOSE_THREADS=1` runs sequentially). There is no work-stealing; balance uneven work manually with `a.chunk(k, P)` or `a.chunk_at(bounds, k)`.
- **Overhead threshold**: Warm fork+join is ~1 to 3 µs; use `par for` when single-threaded work is at least ~1 ms. Nested `par for` runs sequentially (`gs_inpar` guard). Combine `par for` outside with `simd for` inside over disjoint chunks (`let row = out.chunk(j, h); simd for i in w { ... }`).
- **Stackless 4096-byte limit**: `par for` iterations have no data stack. Growable locals (`T[>..]`), `format`, and fixed locals or by-value binders exceeding **4096 bytes** are rejected. Pre-allocate per-worker scratch buffers outside `par for` and hand each worker `buf.chunk(w, n_workers)`.
- **Disjoint writes and `distinct`**: Each iteration may write only `for &x`, `a[i]`, `a.chunk(i, n)`, or `a.chunk_at(bounds, i)`. When reading one slice at arbitrary indices (`src[i - 1]`) while writing another of the same element type, mark the output parameter `distinct` (e.g., `out: distinct f32[:]`). Globals are read-only in `par for`; pass mutable buffers as parameters or use `root struct` fields (each field is an independent root).
- **Deterministic SIMD reductions**: Sums, minimums, maximums, and counts in `simd for` run in SIMD lanes where faster. Integer `var` reductions (`+=`, `-=`, `*=`, `&=`, `|=`, `^=`, `++`, `--`, `min`, `max`) work automatically; float reductions require `reduce var total = 0.0;` and use a fixed 256-block × 16-lane tree so results are bit-identical across thread counts and SIMD widths.

### 3. Working SoA idiom (available today)

Column arrays (`T[||..]`) are not yet implemented, but a **`root struct` of `f32[>..]` columns plus a `requires` equal-length clause** achieves identical codegen:

```goose
root struct Particles {
    px: f32[>..] = [], py: f32[>..] = [], pz: f32[>..] = [],
    vx: f32[>..] = [], vy: f32[>..] = [], vz: f32[>..] = [],
}

checkfree fn step(ps: Particles&, dt: f32)
    requires ps.py.len == ps.px.len && ps.pz.len == ps.px.len
          && ps.vx.len == ps.px.len && ps.vy.len == ps.px.len && ps.vz.len == ps.px.len
{
    simd for i in ps.px.len {
        ps.px[i] += ps.vx[i] * dt;
        ps.py[i] += ps.vy[i] * dt;
        ps.pz[i] += ps.vz[i] * dt;
    }
}
```

Each `root struct` field gets its own data stack (with page-offset bases to prevent 4K aliasing), independent checker root (no aliasing conflicts), and 100% BCE elision.

### 4. Bounds check elimination (BCE) and compile-time safety contracts

- **`checkfree fn`**: Compile error if any bounds check or callee `requires` check survives BCE transitively.
- **`abortfree fn`**: Compile error if any runtime abort (bounds, div/mod-by-0, `i64.min / -1`, limited-array overflow, empty pop, failing assert, narrow relative-ref store, `resume`, untimed `qget`) remains.
- **`requires` / `ensures` & provably-failing checks**: Integer-comparison conjunctions (`&&` only, `.len` allowed). `ensures` is proved statically at zero runtime cost and propagates across calls; `requires` is elided when all callers prove it (stdlib functions declare `requires` so bad calls fail at compile time). Checks that can only fail (e.g., `xs[xs.len]`) are compile errors.
- **Index types (`u32 in global_arr`)**: For global non-shrinking `T[>..]` or `T[N]` (or global `root struct` fields), convert once with checked `x as (u32 in nodes)` (`as!` forbidden); all later `nodes[id]` accesses are check-free. Use `u32 in? nodes` (`null` = `u32.max`) for optional indices or `dictionary` values. (See `design/local_index_types.html` for non-global array index-type design notes.)
- **Hoist assertions and avoid BCE killers**: Hoist one `assert(a.len == n && b.len == n);` above a hot loop. Do not index directly with values loaded from mutable arrays/structs (`dist[q[i]]`) without index types or a guarded local. Move `push`/`resize` out of read/write loops so the compiler hoists slice `(ptr, len)` into registers.
- **Diagnostics & regression diffs**: `goose check --claims`, `--claims-json`, `--claims-since before.json` (lists lost BCE proofs, new abort paths, new effects, and changed contracts, traced to the introducing function), `--bce-lines`, `--stats`.

### 5. Compiler-recognized loop & layout idioms

- **Restated loops**: Clang auto-vectorization is automatically unlocked for four patterns: `stripk` (`lanes[i % K]`, `K` in 2..16), `sumred` (`for x in xs { s += term(x); }`, 8-wide), `lenbound` (small `T[..8]` loops unrolled to capacity), and `countdown` (`while v > 0 { v--; ... }`).
- **O(1) loop-scoped scratch**: Declaring a growable scratch array inside a loop body (or in a `{ }` block before a `recursive` call) resets it in O(1) via stack watermark restore.
- **Relative links and zero-copy serialization**: Use `T&<u32 in pool>` for relink-heavy structures (copyable, faster than self-relative on relinks) and `T&<u32>` for position-independent trees serializable via `to_bytes`/`bytes_of`/`from_bytes<T[>..]>` (which runs a full verifier on load). Use `slot_pool.alloc_with() { Node { ..., me: self } }` for in-place construction.
- **`const for` / `const if` / `const assert`**: Specialization-time expansion over `fields<T>`, `variants<E>`, `types<...>`, and `[c1, c2, ...]` inside statements, struct constructors, and `match` arms. Untaken `const if` branches are not typechecked.

### 6. Idiomatic library & framework API design (`::`, UFCS, trailing blocks)

Goose has no runtime function pointers or boxed closure tables, so idiomatic libraries (e.g. `goose-http`, `plod`) turn control flow into zero-overhead compile-time inlined code:

- **Module qualification (`namespace`) & remote packages**: Declare `namespace pkg;` at the top of library files so callers can use `pkg::symbol` (`http::Config`, `plod::serve`). Packages can be imported directly from git tags: `import plod from "github.com/kaitk/plod@v0.7.1";`.
- **Struct default-rest syntax (`..`)**: Populate optional config fields with defaults via `Config { port: 8080, .. }` (explicit fields must follow declaration order).
- **UFCS method syntax**: Any function whose first parameter is `cx: Cx&` (or `const Cx&`) can be called as `cx.get("/hello/:name")`, giving ergonomic fluent APIs without classes.
- **Zero-overhead `inline fn` trailing blocks (`<F>`)**: Trailing blocks are passed as a **generic type parameter `<F>`** (not a value parameter): `inline fn get<F>(cx: Cx&, pat: const u8[:]) { ... F(); }`. Middleware wraps inner blocks (`cx.security_headers() { cx => cx.routes() { cx => cx.get("/x") { ... }; }; }`) with zero boxing or dynamic dispatch. Use `return ... from <label>` for early exits.
- **Overload-based extractors & `const for` serialization**: Implement trait-like extractors (`cx.take<T>()`) by overloading `from_request(cx, _: const T?)` per type (resolved during monomorphization). Use `const for` over `fields<T>` for generic JSON/wire formatting without macros.
- **Shared-nothing `thread_fn` workers**: Spawn OS workers via `thread_fn worker(cfg: Config)` (each worker owns its own state and communicates via channels/mail). Always build with `goose build` (not TinyCC `goose run`) when using threads.

## CLI and build workflow

```sh
# Fast typecheck, BCE, claims, and SIMD lowering reports
goose check file.goose --stats --bce-lines
goose check file.goose --simd-report
goose check file.goose --claims

# Production native build (Clang gives best AVX2/AVX-512 codegen)
GOOSE_CC=clang goose build --simd native file.goose -o prog
GOOSE_THREADS=16 ./prog

# Inspect emitted C (e.g., to check vectorization or verify FMA)
goose --simd native file.goose -o prog.c

# Quick iteration via embedded TinyCC JIT (scalar only: GS_SPMD=0, GS_PAR=0, no threads)
goose run file.goose
```

- `--simd sse2 | sse2+ (default) | avx2 | avx2+ | avx512 | native`: `+` levels multiversion per function with runtime CPU dispatch; non-`+` levels target one ISA with zero dispatch overhead.
- `-O0`, `-O1`, `-O2` (default) control Goose-level inlining thresholds (0 / 8 / 16 AST nodes); native C `-O2` always runs in release builds. `-g`/`--debug` disables SIMD lowering and enables signed-overflow and `as` range checks.
- `--split N` (1–32) splits C output for parallel native compilation.

## Common gotchas

- Whole-array assignment (`xs = ...`) clears then constructs in place, so the RHS cannot read `xs` (`xs = f(xs)` fails; build in a temp then assign `copy(tmp)`).
- `for x in xs` yields a read-only copy for fixed elements; use `for &x in xs` to mutate in place.
- `let r = fn_returning_ref()` copies fixed targets; use `let r .= fn_returning_ref();` or an explicit `T&` annotation.
- `goose run` (TinyCC) runs `simd for` scalar and `par for` sequentially, and refuses `thread_spawn`/queues; always benchmark with `GOOSE_CC=clang goose build --simd native`.
- Do not write `return` inside a trailing block expecting to return from the HOF: plain `return` inside `{ ... }` returns from the lexically enclosing named function.
- `recursion` requires `recursive fn` with explicit signatures and forbids live non-fixed locals across recursive calls; pass accumulators by `T[>..]&` or use a balanced `T[>..<]&` stack (`let mark = s.len; ... s.resize(mark);`).
