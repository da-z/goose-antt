# Goose Specification, BCE, Reflection, and C++/Rust Translation Reference

## 1. Bounds Check Elimination (BCE) patterns

### Guaranteed 100% BCE elision
- Constant indices into fixed arrays; indices guarded by `if`, `match`, `assert`, or `guard` (`guard s.len > 0; s[s.len - 1]`).
- `for i in a.len`, `for x, i in a`, `while i < a.len { ...; i++; }`, downward `while d > 0 { d--; a[d]; }` (even when loop grows `a`).
- Monotonic step counters in `for` loops (`w += if keep { 1 } else { 0 }` starting `<= i`).
- Counted fills: `for i in n { a.push(...); }` (no `break`/`continue` or other touches to `a`) proves `a.len == n`.
- Euclidean modulo / bitmask: `a[k % a.len]` (with `a.len > 0`), `a[(h & 63) as! i64]`, open-addressing `(i + 1) & mask` (`mask = a.len - 1`, `a.len >= 1`).
- Halving (`a[i / 2]`, `a[i >> 1]`, `a[(i - 1) / 2]`), scaled/2D (`r[2 * i + 1]` when `r.len == 2 * n`, `src[y * W + x]` when `src.len == W * H`), and row slices `let row = src[lo..lo + W]`.
- Narrow types (`u8` into 256-entry table, `s[i] >> 2` into 64-entry table) and reads from `const` global integer-literal arrays.
- Index types (`nodes[w]` for `w: u32 in nodes`, plus `dist[w]` once `dist.len >= nodes.len` and `nodes` does not grow).
- Interprocedural `requires` / `ensures` clauses and non-recursive call sites where every caller establishes the length fact.

### Patterns that break BCE (checks kept)
- Indices loaded from mutable array or struct fields (`dist[q[i]]`, `n.count`). Fix: use index types or bind to `i64` local + `assert`.
- Unproven `u64` indices or casts; crossing `pop`, `pop_n`, `resize`, `clear`, whole assignment, or a resizing call.
- `var + c` at widths narrower than `i64`, or unbounded `var + c` in comparisons (possible wrap).
- Disjunctive loop exits (`while i < n && ok`); step counters incremented twice per iteration or inside `while`/nested loops; doubling recurrences (`c = 2 * c + 1`).

## 2. Specialization-time expansion (`const for`, `const if`, `const assert`)

Expanded at monomorphization time (100,000-node global clone cap; no runtime fallback):
- **Sources**: `fields<T>` (`<Name, Accessor[, ReadType]>`), `variants<E>` (`<Name, Variant>`), `types<T1, T2, ...>`, `[c1, c2, ...]` (supports integer generic params `fn f<i64 N>`).
- **Valid positions**: statement lists, struct/variant initializers (`T { const for ... { A: ..., } }`), and `match` arm lists.
- **`const if` queries**: constant comparisons, `!`, `&&`, `||`, `has_default<A>`, `same<T1, T2>`, `holds_linear<T>`. Untaken branches are parsed/name-bound but not typechecked. Chain with `else const if` (never `else if`).
- **`const assert c, "msg";`**: compile-time specialization assertion.

## 3. Stackless coroutines (`coro fn`, experimental)

`coro fn` defines both a suspendable function and a fixed-size frame struct (`f { args }`). Drive via `resume(f)` / `resume(f, x) -> yielded, did_yield` and read completion with `result(f)`. Bidirectional narrowing: `yield e as (Ready, Hangup)`.

**Strict rules at every `yield` or nested coro call (R1–R8)**:
- No variable-size, resizable, or `linear` locals in scope, and no non-fixed temporaries live.
- No pending `defer`, no `yield` inside `for` over variable-size elements, no `yield` inside nested fn/block/`par`/`simd` or sub-expressions (args, literals, indexing, non-local assignments).
- Live locals spill to the frame; spilled refs cannot point to coro locals, by-value params, or temps, and cannot hold self-relative or pool refs.

## 4. Linear handles (experimental)

`linear` prefix (before `const`) on refs, slices, non-root structs, or non-index ints enforces exact-once consumption on every control-flow path (including `defer` and `return from`) with zero runtime overhead:
- `trusted fn` creates and consumes linear handles.
- Non-consuming uses borrow as the plain type.
- `take(place)` and `replace(place, v)` move out of `linear T?` or `linear T[:]` fields.
- `defer release(pool, h)` claims `h` across all exits.

## 5. `extern`, `export`, packages, and `.build` sidecar files

- **`extern fn name(...) -> R = "c_sym";`**: Allowed ABI shapes are scalars, `bool`, flat packed fixed values, `T&`, `T[:]`, and `T[>..]&` (builder `gs_rref`, C appends via `gs_bld_append`). No varints, optionals, index types, or refs in structs.
- **`extern pure fn`**: Promises no side effects, no writes to globals/pointees, no I/O; enables `par for`/`simd for` calls and preserves BCE length facts.
- **Dynamic libraries**: `extern "SDL2" { fn ...; }` loads only called symbols at startup before global init (no C compiler needed even under `goose run`). No C-to-Goose callbacks (`export fn` cannot be called from inside an `extern` call).
- **`export fn`**: Emits C wrapper (`--header out.h` omits `main`, generates `goose_init`/`goose_exit`).
- **Packages**: Only the root file declares `import pkg from "owner/repo@tag";` or `"../local"`. Library files write the same line as a requirement verified against the root.
- **Sidecar `<name>.build`**: `c_sources`, `c_include`, `c_defines`, `c_flags_cc`, `c_flags_msvc`, `c_libs`, `c_headers` (spliced after Goose types, TinyCC-compatible), `cmake_target`, `dylibs_<os>`, `main_thread_only = true;`.

## 6. C++ and Rust to Goose translation table

| C++ / Rust pattern | Goose idiom |
| --- | --- |
| `struct S { Vec<A> a; Vec<B> b; }` | `root struct S { a: A[>..] = [], b: B[>..] = [] }` passed by `S&` |
| `Vec<Vec<T>>` | Flat `T[>..]` + offset array, `T[..k][>..]`, or `slice_pool<T>` |
| `Arc<T>` / `Rc<T>` / slab | `slot_pool<T>` + `T&<u32 in pool>` or `u32 in pool.items` |
| `Result<T, E>` / `?` | Multiple returns `-> T, bool`, optional `T?` + `guard`, or `return E from f` (`exception::try`) |
| Closures / `FnMut` | Compile-time `<F>` + trailing block `{ x => ... }` (non-escaping) or enum tag + case functions |
| `impl Trait` / virtual dispatch | `enum` + `match` or exhaustive case functions `fn f(x: E.Var)` |
| `Arc<Mutex<T>>` / shared threads | `par for` / `par simd for` with `.chunk()` + `distinct`, or share-nothing `thread_fn` + `qput`/`qget<T>` |
| `Vec::with_capacity` + `reserve` | Just `T[>..]` (virtual address reservation; bump-pointer `push` never reallocates or moves) |
| Custom RAII / `Drop` | O(1) data-stack scope exit, `defer` for external resources, `linear` handles for checked release |
| `serde` / FlatBuffers | Inline structs + self-relative `T&<u32>` + `to_bytes` / `bytes_of` / `from_bytes<T[>..]>` |
