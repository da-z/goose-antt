# Goose Standard Library Reference

## Module namespace map (22 modules)

- **Global-namespace modules** (names enter scope directly on `import`): `std`, `dictionary`, `slot_pool`, `slice_pool`, `vec`, `mat`, `quat`, `math`, `os`.
- **Namespaced modules** (`mod::fn`): `path`, `time`, `ffi`, `binary`, `base64`, `csv`, `json`, `regex`, `exception`, `audio`, `gfx`, `physics`, `ui` (plus `ascii::*` and `float_text::*` inside `std`).
- **Builtins (no import required)**: `print`, `format`, `str`, `to_bytes`, `bytes_of`, `from_bytes`, `copy`, `assert`, `abort`, `exit`, `embed_file`, `embed_shader`, `src_file`, `src_line`, `hardware_threads`, `qput`, `qget`, `qpoll`, `qlimit`, `thread_spawn`, `thread_spawn_contained`, `thread_wait`.

**Universal conventions**:
- Read/mutate in place: `xs: T[:]` (any array coerces). Length-changing: `xs: A&`.
- Fresh arrays return `T[>..]` constructed in caller destination.
- Optional element returns `T?`; missing index returns `-1`; fallible scalar returns trailing `bool` (`let v, ok = parse_int(s);`).
- Text output appends to `out: u8[>..]&` (or generic `B&`).
- Comparators are trailing blocks `{ a, b => ... }` ("a before b"); move-based array ops (`sort`, `reverse`, `shuffle`, `retain`, `swap_remove`) use `.=` and preserve references and relative links.

## `std` (Global)

### Scalars, bit ops, and multi-precision (all `checkfree`-safe)

```goose
min<T>(a, b)   max<T>(a, b)   clamp<T>(x, lo, hi)   abs<T>(x)   sign<T>(x)
rem<T>(a, b)             // truncating remainder (pairs with /)
div_euclid<T>(a, b)      // Euclidean quotient (pairs with %)
lerp(a, b, t)            // f32 and f64: a + (b - a) * t
next_pow2(x: i64) -> i64   is_pow2<T>(x) -> bool   ilog2<T>(x) -> i64 (-1 if <=0)
isqrt<T>(x) -> T           gcd<T>(a, b) -> T       lcm<T>(a, b) -> T
popcount(x: u64) -> i64    clz(x: u64) -> i64      ctz(x: u64) -> i64 // 64 for 0
mul_hi(a: u64, b: u64) -> u64       mul_wide(a: u64, b: u64) -> u64, u64 // hi, lo
add_carry(a, b, c: u64) -> u64, u64 sub_borrow(a, b, c: u64) -> u64, u64
rotl<N>(x: u32|u64, n: N)           rotr<N>(x: u32|u64, n: N)
byte_swap(x: u16|u32|u64)           swap<T>(a: T&, b: T&)
```

### Hashing and RNG

```goose
hash(x: int|bool|f32|f64|u8[:]) -> u64    hash_combine(seed: u64, h: u64) -> u64

struct rng { s: u64 }                     // splitmix64, non-cryptographic; seed with random_seed()
rand_u64(r: rng&) -> u64                  rand_int(r: rng&, n: i64) -> i64      // [0, n)
rand_range(r: rng&, size: i64) -> i64     rand_range(r: rng&, lo: i64, size: i64) -> i64
rand_flt(r: rng&) -> f64                  rand_f32(r: rng&) -> f32
rand_gaussian(r: rng&) -> f64             shuffle<T>(xs: T[:], r: rng&)
```

### Arrays, slices, heaps, and SIMD `ByteSet`

```goose
// Search & read (position-returning fns carry `ensures` bounds for `checkfree` callers)
each_rev<T, F>(xs)   each_chunk<T, F>(xs, n)   find<T, F>(xs) -> T?
find_index<T, F>(xs) -> i64   position<T>(xs, v) -> i64   contains<T>(xs, v) -> bool
any<T, F>(xs)   all<T, F>(xs)   count<T, F>(xs) -> i64
min<T>(xs)   max<T>(xs)   min_by<T, F>(xs) -> i64   max_by<T, F>(xs) -> i64   last<T>(xs) -> T&
lower_bound<T, F>(xs) -> i64   binary_search<T>(xs, v) -> i64, bool
find<T>(xs, sub) -> i64   rfind<T>(xs, sub) -> i64   starts_with<T>(xs, p)   ends_with<T>(xs, p)

// SIMD byte scanning (construct ByteSet once outside loops)
byte_set(bytes: u8[:]) -> ByteSet         byte_set(members: bool[256]) -> ByteSet
find_any(s: const u8[:], set: const ByteSet&) -> i64
find_pair(s: u8[:], a: const ByteSet&, d: i64, b: const ByteSet&) -> i64

// Transform, in-place, length-changing, heap
map<T, F>(xs)   filter<T, F>(xs) -> T[>..]   fold<T, A, F>(xs, acc) -> A   sum<T>(xs)   concat<T>(a, b)
fill<T>(xs, v)  copy_from<T>(dst, src)       dst.move_from(src)   reverse<T>(xs)
sort<T>(xs)     // branchless pdqsort, O(n log n), 0 alloc
stable_sort<T>(xs) // natural merge sort
push_n<A, T>(xs, v, n)   insert_at<A, T>(xs, i, v)   remove_at<A>(xs, i) -> T   swap_remove<A>(xs, i) -> T
retain<A, F>(xs)         dedup<A>(xs)
heap_push<A, T>(xs, v)   heap_pop<A>(xs) -> T        make_heap<A>(xs) // min-heap
```

### Strings, formatting, parsing, UTF-8, ASCII

```goose
format_int<B>(out, v: i64, base = 10, width = 0, padc = ' ')
format_uint<B>(out, v: u64, base = 10, width = 0, padc = ' ')
format_flt<B>(out, v: f64, decimals: i64)
parse_int(s, base = 10) -> i64, bool    parse_uint(s, base = 10) -> u64, bool    parse_flt(s) -> f64, bool
format_uleb<B>(out, v: i64)             parse_uleb(s) -> i64, i64 // value, bytes
compare(a, b) -> i64   trim(s)   trim_start(s)   trim_end(s)   to_lower(s)   to_upper(s)
split(s, sep)   each_split<F>(s, sep)   split_once(s, sep) -> a, b, bool   words(s)   each_word<F>(s)
join<T>(out, parts, sep)                format_replaced(out, s, old, with)
decode_utf8(s) -> cp, bytes             each_utf8<F>(s)       push_utf8(out, cp)
ascii::is_digit(c)   ascii::is_alpha(c)   ascii::is_alnum(c)   ascii::hex_value(c)
```

## `dictionary`, `slot_pool`, `slice_pool` (Global)

- **`dictionary<K, V>`**: Open-addressed linear probing with 31-bit hash tags (`slots: [>..<]`). Use `dict.update(k, v0) { it += 1; }` for single-lookup updates. Use `const u8[:]` for string-literal/split keys. Store `T?` values when refs must survive subsequent `insert`/`remove`.
  - API: `get -> V?`, `contains`, `insert`, `get_or_insert -> V&`, `update`, `remove`, `clear`, `reserve`, `each`.
- **`slot_pool<T>`** (`root struct`, grow-only `items: T[>..]`): `alloc_index -> i64` (`ensures 0 <= i < pool.items.len`), `alloc_ref -> T&`, `alloc_with<T, F> -> T&` (in-place, supports `self` links), `alloc_index_with`, `free`, `free_ref`, `recycle_all`. Experimental linear API: `take`, `take_with`, `release`, `release_all`.
- **`slice_pool<T>`** (`root struct`, coalescing B+ tree): `alloc_slice(pool, n)`, `alloc_copy(pool, src)` (skips default-fill, overlap-safe), `free_slice`, `realloc_slice`, `recycle_all`, `trim` (returns free pages to OS). Experimental linear API: `take_slice`, `take_copy`, `release`, `resize`.

## `vec`, `mat`, `quat`, `math` (Global)

- **`vec`**: `vec2/3/4<T>`, `float2/3/4`, `double2/3/4`, `int2/3/4`, `dot`, `cross`, `length_sq`, `length`, `normalize`, `distance`, `lerp`, `xy`, `xyz`.
- **`mat`**: Column-major `float2x2/3x3/4x4`, `double2x2/3x3/4x4`, `*_identity`. **`*` is elementwise; use `mul(a, b)` for matrix product.** `transpose`, `determinant`, `inverse`, `outer_product`, `row`, `translate`, `scale`, `rotate`, `rotate_x/y/z`, `perspective`, `ortho` (RH, depth 0..1), `look_at`, `transform_point`, `transform_vector`.
- **`quat`**: `floatq`/`doubleq`, `*_identity`. **`*` is elementwise; use `mul(a, b)` for Hamilton product.** `rotate`, `angle_axis`, `to_angle_axis`, `rotation`, `quat_look_at`, `slerp`, `nlerp`, `from_euler`, `euler_angles`, `mat3_cast`, `mat4_cast`, `compose`, `quat_cast`, `conjugate`, `inverse`, `normalize`.
- **`math`**: `f32`/`f64` overloads with no `errno`: `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `log`, `log2`, `log10`, `pow`, `hypot`, `cbrt`, `exp2`, `expm1`, `log1p`, `sinh`, `cosh`, `tanh`, `floor`, `ceil`, `round`, `trunc`, `copysign`, `mul_add(x, y, z)` (fuses FMA on arm64/AVX2+/AVX-512 when inlined), `PI`, `TAU`, `E`, `INF`, `NAN`, `radians`, `degrees`, `is_nan`, `is_inf`, `is_finite`, `fract`, `inverse_lerp`, `smoothstep`, `wrap_angle`.

## `os` (Global) and namespaced utility modules

- **`os`**: `read_file`, `write_file`, `write_file_atomic`, `append_file`, `file_exists`, `delete_file`, `rename_file`, `make_dir`, `is_dir`, `delete_dir`, `list_dir`, `read_line`, `read_stdin`, `write_stdout`, `write_stderr`, `flush_stdout`, `arg_count`, `arg`, `args()`, `env`, `resource_dir`, `temp_dir`, `home_dir`, `trim_memory()` (decommits unused data-stack pages), `time()`, `clock()` (monotonic seconds), `time_ns()`, `clock_ns()`, `sleep`, `sleep_ms`, `random_seed()`, `random_bytes(out)` (CSPRNG).
- **`path`**: `path::split`, `path::ext`, `path::join`.
- **`time`**: `days_in_month`, `date_ok`, `days_from_civil`, `civil_from_days`, `format_time`, `parse_time`.
- **`ffi`**: `ffi::cstr(u64_ptr[, out])`, `ffi::bytes(u64_ptr, n[, out])`.
- **`binary`**: `bits_of_f32`, `f32_of_bits`, `bits_of_f64`, `f64_of_bits`; checked LE/BE `read_*`/`write_*` for `u8..u64`, `i8..i64`, `f32`, `f64`; cursor `Reader`, `subreader`, `read_bytes`, `read_name`, `read_cstring`, `read_uleb128`, `read_sleb128`, `write_uleb128`, `write_sleb128`, `range_ok`, `skip`.
- **`base64`**: `encode`, `decode`, `encode_url`, `decode_url` (`simd fn`).
- **`csv`**: Zero-copy RFC 4180 `csv::each_record<F>(text, sep = ',')`, `csv::format_field`.
- **`json`**: Streaming `Writer`, single-loop self-relative DOM `parse(text, doc, decoded)`, zero-alloc pull `reader(text)`.
- **`regex`**: Ahead-of-time forward+reverse DFAs with SIMD `ByteSet` prefilters (`compile`, `find`, `matches`, `count`, `each_match`, `each_split`, `each_captures`, `format_replaced`, `group`).
- **`exception`**: Typed compile-time-checked non-local return via `return ... from`: `exception::try<E>(body[, catch[, finally]])`, `exception::throw(val)`.
- **Media packages**: `gfx` (SDL3 GPU), `audio`, `physics`, `ui`.
