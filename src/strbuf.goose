// Arena-backed compact string slices (`Sym`) for Goose AnTT ASTs and manifests.
//
// Storing `(off, len)` into a single grow-only `u8[>..]` arena lets every AST
// node, token, and manifest entry remain fixed-size (indexable, copyable, zero
// per-string allocation overhead).

import std;

struct Sym {
    off: i64,
    len: i64,
}

const SYM_EMPTY = Sym { off: 0, len: 0 };

fn sym_add(arena: u8[>..]&, s: const u8[:]) -> Sym {
    let off = arena.len;
    for i in 0..s.len {
        arena.push(s[i]);
    }
    return Sym { off: off, len: s.len };
}

fn sym_str(arena: const u8[:], s: Sym) -> const u8[:] {
    if s.len <= 0 { return ""; }
    return arena[s.off..s.off + s.len];
}

fn sym_eq(arena: const u8[:], a: Sym, b: const u8[:]) -> bool {
    return sym_str(arena, a) == b;
}

fn sym_eq2(arena: const u8[:], a: Sym, b: Sym) -> bool {
    return sym_str(arena, a) == sym_str(arena, b);
}

fn sym_is_empty(s: Sym) -> bool {
    return s.len == 0;
}
