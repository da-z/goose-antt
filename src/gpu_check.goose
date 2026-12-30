// Static GPU safety verifier for `goose-antt compile-gpu`.
//
// Mechanically checks every pure-Goose Vulkan compute kernel before GLSL/SPIR-V emission:
//   1. Workgroup-uniform & subgroup-uniform barrier placement: rejects `gpu_barrier()` and
//      `gpu_mem_barrier()` inside thread-divergent `if`/`while`/`for`/`par for` blocks or
//      after a divergent `return`/`break`/`continue` (2-pass loop fixed-point catches
//      back-edge `break`/`continue` and loop-carried divergence). `gpu_subgroup_barrier()`
//      treats `gpu_ly()` as subgroup-uniform only when `wg_x >= 32 && (wg_x % 32) == 0`.
//   2. Portable workgroup & shared-memory budget: verifies constant `gpu_workgroup(...)`
//      invocations in [1, 1024] and total hoisted shared memory <= 49,152 bytes (48 KB).
//   3. Static constant shared-memory bounds: rejects any constant index `s_arr[K]` with
//      `K < 0 || K >= len(s_arr)`.
//   4. Static barrier-epoch shared-memory RAW/WAR data-race verification: tracks per-array
//      uniform/divergent reads and writes between workgroup barriers (including across
//      `for`/`while` loop back-edges and `coop_load_*`/`coop_store_*` calls) and rejects
//      unsynchronized write-then-broadcast-read (RAW) and broadcast-read-then-write (WAR) races.
//   5. Unique buffer parameter names.

import ast;

const GPU_MAX_SMEM_BYTES: i64 = 49152;
const GPU_MAX_WG_INVOCATIONS: i64 = 1024;

struct SmemDecl {
    name: Sym,
    len: i64,
    elem_bytes: i64,
}

fn sym_in_list(list: const Sym[:], pool: const AstPool&, target: const u8[:]) -> bool {
    for i in 0..list.len {
        if sym_str(pool.arena, list[i]) == target { return true; }
    }
    return false;
}

fn add_div_sym(div_vars: Sym[>..]&, pool: const AstPool&, s: Sym) {
    let name = sym_str(pool.arena, s);
    if name.len > 0 && name != "_" && !sym_in_list(div_vars, pool, name) {
        div_vars.push(s);
    }
}

fn is_smem_sym(smems: const SmemDecl[:], pool: const AstPool&, s: Sym) -> bool {
    let name = sym_str(pool.arena, s);
    for i in 0..smems.len {
        if sym_str(pool.arena, smems[i].name) == name { return true; }
    }
    return false;
}

// Extract root variable symbol from an assignment LHS (`x`, `x.f`, `x[i]`).
recursive fn lhs_root_sym(pool: const AstPool&, eid: i64) -> Sym, bool {
    if eid == NO_ID || eid >= pool.exprs.len { return SYM_EMPTY, false; }
    let e = pool.exprs[eid];
    if e.kind == EX_IDENT { return e.sym, true; }
    if e.kind == EX_FIELD || e.kind == EX_INDEX { return lhs_root_sym(pool, e.a); }
    return SYM_EMPTY, false;
}

fn smem_elem_bytes(pool: const AstPool&, ty_id: i64) -> i64 {
    if ty_id == NO_ID || ty_id >= pool.types.len { return 4; }
    let t = pool.types[ty_id];
    if t.kind != TY_NAMED { return 4; }
    let name = sym_str(pool.arena, t.name);
    if name == "f16" || name == "F16" { return 2; }
    if name == "f64" || name == "i64" || name == "u64" { return 8; }
    if name == "Vec4" { return 16; }
    if name == "UVec4" { return 16; }
    return 4;
}

// Evaluate simple constant integer expressions (EX_INT, unary +/-, binary +/-/*).
recursive fn eval_const_int(pool: const AstPool&, eid: i64) -> i64, bool {
    if eid == NO_ID || eid >= pool.exprs.len { return 0, false; }
    let e = pool.exprs[eid];
    if e.kind == EX_INT { return e.int_val, true; }
    if e.kind == EX_UNARY {
        let op = sym_str(pool.arena, e.sym);
        let v, ok = eval_const_int(pool, e.a);
        if !ok { return 0, false; }
        if op == "-" { return -v, true; }
        if op == "+" { return v, true; }
        return 0, false;
    }
    if e.kind == EX_BINARY {
        let lv, lok = eval_const_int(pool, e.a);
        let rv, rok = eval_const_int(pool, e.b);
        if !(lok && rok) { return 0, false; }
        let op = sym_str(pool.arena, e.sym);
        if op == "+" { return lv + rv, true; }
        if op == "-" { return lv - rv, true; }
        if op == "*" { return lv * rv, true; }
        return 0, false;
    }
    return 0, false;
}

// Returns true iff expression depends on a thread-local invocation coordinate.
// When `ly_is_uniform` is true (used for `gpu_subgroup_barrier()` when `wg_x >= 32 && wg_x % 32 == 0`),
// `gpu_ly()` is the subgroup/warp ID (subgroup-uniform), while `gpu_lx()` is lane-divergent.
recursive fn expr_is_divergent(pool: const AstPool&, eid: i64, div_vars: const Sym[:], ly_is_uniform: bool) -> bool {
    if eid == NO_ID || eid >= pool.exprs.len { return false; }
    let e = pool.exprs[eid];
    if e.kind == EX_IDENT {
        return sym_in_list(div_vars, pool, sym_str(pool.arena, e.sym));
    }
    if e.kind == EX_CALL {
        if e.a != NO_ID && e.a < pool.exprs.len && pool.exprs[e.a].kind == EX_IDENT {
            let cname = sym_str(pool.arena, pool.exprs[e.a].sym);
            if cname == "gpu_lx" || cname == "gpu_gid_x" || cname == "gpu_gid_y" {
                return true;
            }
            if cname == "gpu_ly" {
                return !ly_is_uniform;
            }
            if cname == "gpu_wg_x" || cname == "gpu_wg_y" || cname == "gpu_wg_z" {
                return false;
            }
        }
        for i in 0..e.list_len {
            if expr_is_divergent(pool, pool.expr_ids[e.list_off + i], div_vars, ly_is_uniform) { return true; }
        }
        return false;
    }
    if e.kind == EX_UNARY || e.kind == EX_CAST || e.kind == EX_FIELD {
        return expr_is_divergent(pool, e.a, div_vars, ly_is_uniform);
    }
    if e.kind == EX_BINARY || e.kind == EX_INDEX {
        return expr_is_divergent(pool, e.a, div_vars, ly_is_uniform)
            || expr_is_divergent(pool, e.b, div_vars, ly_is_uniform);
    }
    if e.kind == EX_IF {
        return expr_is_divergent(pool, e.a, div_vars, ly_is_uniform)
            || expr_is_divergent(pool, e.b, div_vars, ly_is_uniform)
            || expr_is_divergent(pool, e.c, div_vars, ly_is_uniform);
    }
    if e.kind == EX_BLOCK {
        for si in 0..e.b {
            let st = pool.stmts[pool.stmt_ids[e.a + si]];
            if expr_is_divergent(pool, st.a, div_vars, ly_is_uniform)
                || expr_is_divergent(pool, st.b, div_vars, ly_is_uniform)
                || expr_is_divergent(pool, st.c, div_vars, ly_is_uniform) {
                return true;
            }
        }
        return expr_is_divergent(pool, e.c, div_vars, ly_is_uniform);
    }
    return false;
}

// Check constant SMEM array indices inside any expression.
recursive fn check_expr_smem_bounds(
    pool: const AstPool&,
    eid: i64,
    smems: const SmemDecl[:],
    fname: const u8[:],
    err: u8[>..]&,
) -> bool {
    if eid == NO_ID || eid >= pool.exprs.len { return true; }
    let e = pool.exprs[eid];
    if e.kind == EX_INDEX {
        if e.a != NO_ID && e.a < pool.exprs.len && pool.exprs[e.a].kind == EX_IDENT {
            let aname = sym_str(pool.arena, pool.exprs[e.a].sym);
            for si in 0..smems.len {
                if sym_str(pool.arena, smems[si].name) == aname {
                    let idx_v, is_c = eval_const_int(pool, e.b);
                    if is_c && (idx_v < 0 || idx_v >= smems[si].len) {
                        format(err, "gpu-check: shared array '", aname, "' constant index ", idx_v,
                               " out of bounds [0, ", smems[si].len, ") in ", fname, " at line ", e.line);
                        return false;
                    }
                    break;
                }
            }
        }
        return check_expr_smem_bounds(pool, e.a, smems, fname, err)
            && check_expr_smem_bounds(pool, e.b, smems, fname, err);
    }
    if e.kind == EX_UNARY || e.kind == EX_CAST || e.kind == EX_FIELD {
        return check_expr_smem_bounds(pool, e.a, smems, fname, err);
    }
    if e.kind == EX_BINARY {
        return check_expr_smem_bounds(pool, e.a, smems, fname, err)
            && check_expr_smem_bounds(pool, e.b, smems, fname, err);
    }
    if e.kind == EX_CALL {
        for i in 0..e.list_len {
            if !check_expr_smem_bounds(pool, pool.expr_ids[e.list_off + i], smems, fname, err) {
                return false;
            }
        }
        return true;
    }
    if e.kind == EX_IF {
        return check_expr_smem_bounds(pool, e.a, smems, fname, err)
            && check_expr_smem_bounds(pool, e.b, smems, fname, err)
            && check_expr_smem_bounds(pool, e.c, smems, fname, err);
    }
    if e.kind == EX_BLOCK {
        for si in 0..e.b {
            let st = pool.stmts[pool.stmt_ids[e.a + si]];
            if !check_expr_smem_bounds(pool, st.a, smems, fname, err) { return false; }
            if !check_expr_smem_bounds(pool, st.b, smems, fname, err) { return false; }
            if !check_expr_smem_bounds(pool, st.c, smems, fname, err) { return false; }
        }
        return check_expr_smem_bounds(pool, e.c, smems, fname, err);
    }
    return true;
}

fn is_wg_barrier_name(cname: const u8[:]) -> bool {
    return cname == "gpu_barrier" || cname == "gpu_mem_barrier";
}

recursive fn check_if_safety(
    pool: const AstPool&,
    if_eid: i64,
    in_div: bool,
    div_ret: bool&,
    div_ctrl: bool&,
    div_vars: Sym[>..]&,
    subgroup_mode: bool,
    ly_is_uniform: bool,
    smems: const SmemDecl[:],
    ep: SmemSlot[16]&,
    fname: const u8[:],
    err: u8[>..]&,
) -> bool {
    let ex = pool.exprs[if_eid];
    if ex.kind != EX_IF { return true; }
    if !subgroup_mode {
        if !check_expr_smem_bounds(pool, ex.a, smems, fname, err) { return false; }
        if !check_expr_smem_reads(pool, ex.a, in_div, div_vars, smems, ep, fname, err) { return false; }
    }
    let cond_div = in_div || expr_is_divergent(pool, ex.a, div_vars, ly_is_uniform);

    var then_ret = div_ret;
    var then_ctrl = div_ctrl;
    var then_ep = ep;
    if ex.b != NO_ID && ex.b < pool.exprs.len {
        if pool.exprs[ex.b].kind == EX_BLOCK {
            if !check_block_safety(pool, ex.b, cond_div, then_ret, then_ctrl, div_vars, subgroup_mode, ly_is_uniform, smems, then_ep, fname, err) { return false; }
        } else if !subgroup_mode {
            if !check_expr_smem_bounds(pool, ex.b, smems, fname, err) { return false; }
            if !check_expr_smem_reads(pool, ex.b, cond_div, div_vars, smems, then_ep, fname, err) { return false; }
        }
    }
    var else_ret = div_ret;
    var else_ctrl = div_ctrl;
    var else_ep = ep;
    if ex.c != NO_ID && ex.c < pool.exprs.len {
        let ee = pool.exprs[ex.c];
        if ee.kind == EX_BLOCK {
            if !check_block_safety(pool, ex.c, cond_div, else_ret, else_ctrl, div_vars, subgroup_mode, ly_is_uniform, smems, else_ep, fname, err) { return false; }
        } else if ee.kind == EX_IF {
            if !check_if_safety(pool, ex.c, cond_div, else_ret, else_ctrl, div_vars, subgroup_mode, ly_is_uniform, smems, else_ep, fname, err) { return false; }
        } else if !subgroup_mode {
            if !check_expr_smem_bounds(pool, ex.c, smems, fname, err) { return false; }
            if !check_expr_smem_reads(pool, ex.c, cond_div, div_vars, smems, else_ep, fname, err) { return false; }
        }
    }
    if then_ret || else_ret { div_ret = true; }
    if then_ctrl || else_ctrl { div_ctrl = true; }
    if !subgroup_mode {
        ep = then_ep;
        smem_epoch_merge(ep, else_ep, smems.len);
    }
    return true;
}

recursive fn check_block_safety(
    pool: const AstPool&,
    block_eid: i64,
    in_div: bool,
    div_ret: bool&,
    div_ctrl: bool&,
    div_vars: Sym[>..]&,
    subgroup_mode: bool,
    ly_is_uniform: bool,
    smems: const SmemDecl[:],
    ep: SmemSlot[16]&,
    fname: const u8[:],
    err: u8[>..]&,
) -> bool {
    if block_eid == NO_ID || block_eid >= pool.exprs.len { return true; }
    let body = pool.exprs[block_eid];
    if body.kind != EX_BLOCK { return true; }

    for si in 0..body.b {
        let st = pool.stmts[pool.stmt_ids[body.a + si]];
        if st.kind == ST_LET {
            if !subgroup_mode {
                if !check_expr_smem_bounds(pool, st.a, smems, fname, err) { return false; }
                if !check_expr_smem_reads(pool, st.a, in_div, div_vars, smems, ep, fname, err) { return false; }
            }
            if st.list_len == 1 {
                if in_div || expr_is_divergent(pool, st.a, div_vars, ly_is_uniform) {
                    add_div_sym(div_vars, pool, pool.syms[st.list_off]);
                }
            }
        } else if st.kind == ST_ASSIGN {
            if !subgroup_mode {
                if !check_expr_smem_bounds(pool, st.b, smems, fname, err) { return false; }
                if !check_expr_smem_bounds(pool, st.a, smems, fname, err) { return false; }
                if !check_expr_smem_reads(pool, st.a, in_div, div_vars, smems, ep, fname, err) { return false; }
                if st.b != NO_ID && st.b < pool.exprs.len && pool.exprs[st.b].kind == EX_INDEX {
                    if !check_expr_smem_reads(pool, pool.exprs[st.b].b, in_div, div_vars, smems, ep, fname, err) { return false; }
                }
            }
            let rsym, rok = lhs_root_sym(pool, st.b);
            if rok {
                if !subgroup_mode {
                    let sidx = find_smem_idx(smems, pool, sym_str(pool.arena, rsym));
                    if sidx >= 0 {
                        if !smem_record_write(pool, smems, ep, sidx, st.line, fname, err) { return false; }
                    }
                }
                if !is_smem_sym(smems, pool, rsym) && (in_div || expr_is_divergent(pool, st.a, div_vars, ly_is_uniform) || expr_is_divergent(pool, st.b, div_vars, ly_is_uniform)) {
                    add_div_sym(div_vars, pool, rsym);
                }
            }
        } else if st.kind == ST_RETURN {
            if !subgroup_mode {
                for ri in 0..st.list_len {
                    let re = pool.expr_ids[st.list_off + ri];
                    if !check_expr_smem_bounds(pool, re, smems, fname, err) { return false; }
                    if !check_expr_smem_reads(pool, re, in_div, div_vars, smems, ep, fname, err) { return false; }
                }
            }
            if in_div { div_ret = true; }
        } else if st.kind == ST_CONTROL {
            if in_div { div_ctrl = true; }
        } else if st.kind == ST_FOR {
            if !subgroup_mode {
                if !check_expr_smem_bounds(pool, st.a, smems, fname, err) { return false; }
                if !check_expr_smem_bounds(pool, st.b, smems, fname, err) { return false; }
                if !check_expr_smem_reads(pool, st.a, in_div, div_vars, smems, ep, fname, err) { return false; }
                if !check_expr_smem_reads(pool, st.b, in_div, div_vars, smems, ep, fname, err) { return false; }
            }
            // `par for` (st.flag1) lowers to a per-thread gid + divergent `if (idx >= hi) return;`.
            let is_par = st.flag1;
            var loop_ctrl = false;
            // 2-pass loop check: pass 1 collects back-edge `break`/`continue`, loop-carried divergence,
            // and end-of-iteration SMEM epoch state; pass 2 verifies barriers & back-edge SMEM RAW/WAR races.
            for _ in 0..2 {
                let loop_div = in_div || is_par
                    || expr_is_divergent(pool, st.a, div_vars, ly_is_uniform)
                    || expr_is_divergent(pool, st.b, div_vars, ly_is_uniform);
                if loop_div {
                    add_div_sym(div_vars, pool, st.sym);
                }
                if !check_block_safety(pool, st.c, loop_div, div_ret, loop_ctrl, div_vars, subgroup_mode, ly_is_uniform, smems, ep, fname, err) { return false; }
            }
        } else if st.kind == ST_WHILE {
            if !subgroup_mode {
                if !check_expr_smem_bounds(pool, st.a, smems, fname, err) { return false; }
                if !check_expr_smem_reads(pool, st.a, in_div, div_vars, smems, ep, fname, err) { return false; }
            }
            var loop_ctrl = false;
            for _ in 0..2 {
                let loop_div = in_div || expr_is_divergent(pool, st.a, div_vars, ly_is_uniform);
                if !check_block_safety(pool, st.b, loop_div, div_ret, loop_ctrl, div_vars, subgroup_mode, ly_is_uniform, smems, ep, fname, err) { return false; }
            }
        } else if st.kind == ST_EXPR {
            if st.a != NO_ID && st.a < pool.exprs.len {
                let ex = pool.exprs[st.a];
                if ex.kind == EX_CALL && ex.a != NO_ID && ex.a < pool.exprs.len && pool.exprs[ex.a].kind == EX_IDENT {
                    let cname = sym_str(pool.arena, pool.exprs[ex.a].sym);
                    let hit = if subgroup_mode { cname == "gpu_subgroup_barrier" } else { is_wg_barrier_name(cname) };
                    if hit {
                        if in_div || div_ret || div_ctrl {
                            format(err, "gpu-check: non-uniform barrier '", cname, "()' in ", fname,
                                   " at line ", st.line, " (inside thread-divergent control flow or after divergent exit)");
                            return false;
                        }
                        if !subgroup_mode {
                            smem_epoch_reset(ep, smems.len);
                        }
                    }
                }
                if ex.kind == EX_IF {
                    if !check_if_safety(pool, st.a, in_div, div_ret, div_ctrl, div_vars, subgroup_mode, ly_is_uniform, smems, ep, fname, err) { return false; }
                } else if !subgroup_mode {
                    if !check_expr_smem_bounds(pool, st.a, smems, fname, err) { return false; }
                    if !check_expr_smem_reads(pool, st.a, in_div, div_vars, smems, ep, fname, err) { return false; }
                }
            }
        }
    }
    if body.c != NO_ID && body.c < pool.exprs.len {
        let tail = pool.exprs[body.c];
        if tail.kind == EX_IF {
            if !check_if_safety(pool, body.c, in_div, div_ret, div_ctrl, div_vars, subgroup_mode, ly_is_uniform, smems, ep, fname, err) { return false; }
        } else if !subgroup_mode {
            if !check_expr_smem_bounds(pool, body.c, smems, fname, err) { return false; }
            if !check_expr_smem_reads(pool, body.c, in_div, div_vars, smems, ep, fname, err) { return false; }
        }
    }
    return true;
}

fn find_smem_idx(smems: const SmemDecl[:], pool: const AstPool&, name: const u8[:]) -> i64 {
    for i in 0..smems.len {
        if sym_str(pool.arena, smems[i].name) == name { return i; }
    }
    return -1;
}

// Per-shared-array access state within the current workgroup barrier epoch (up to 16 SMEM arrays/kernel).
// Reset on every workgroup-uniform `gpu_barrier()` or `gpu_mem_barrier()`.
const GPU_MAX_SMEM_ARRAYS: i64 = 16;

struct SmemSlot {
    rd_unif: bool,  // read at uniform index (or coop_load) in !in_div
    wr_any: bool,   // written at any index in current epoch
    rd_line: i64,
    wr_line: i64,
}

fn smem_epoch_new() -> SmemSlot[16] {
    var ep: SmemSlot[16] = [SmemSlot { rd_unif: false, wr_any: false, rd_line: 0, wr_line: 0 }; 16];
    return ep;
}

fn smem_epoch_reset(ep: SmemSlot[16]&, n: i64) {
    let lim = if n < GPU_MAX_SMEM_ARRAYS { n } else { GPU_MAX_SMEM_ARRAYS };
    for i in 0..lim {
        ep[i].rd_unif = false;
        ep[i].wr_any = false;
        ep[i].rd_line = 0;
        ep[i].wr_line = 0;
    }
}

fn smem_epoch_merge(dst: SmemSlot[16]&, src: const SmemSlot[16]&, n: i64) {
    let lim = if n < GPU_MAX_SMEM_ARRAYS { n } else { GPU_MAX_SMEM_ARRAYS };
    for i in 0..lim {
        if src[i].rd_unif && !dst[i].rd_unif {
            dst[i].rd_unif = true;
            dst[i].rd_line = src[i].rd_line;
        }
        if src[i].wr_any && !dst[i].wr_any {
            dst[i].wr_any = true;
            dst[i].wr_line = src[i].wr_line;
        }
    }
}

fn smem_record_read(
    pool: const AstPool&,
    smems: const SmemDecl[:],
    ep: SmemSlot[16]&,
    si: i64,
    is_unif_read: bool,
    line: i64,
    fname: const u8[:],
    err: u8[>..]&,
) -> bool {
    if si < 0 || si >= smems.len || si >= GPU_MAX_SMEM_ARRAYS { return true; }
    if is_unif_read {
        if ep[si].wr_any {
            format(err, "gpu-check: shared-memory RAW data race on '", sym_str(pool.arena, smems[si].name),
                   "' in ", fname, " at line ", line, " (written at line ", ep[si].wr_line,
                   " without intervening gpu_barrier())");
            return false;
        }
        if !ep[si].rd_unif {
            ep[si].rd_unif = true;
            ep[si].rd_line = line;
        }
    }
    return true;
}

fn smem_record_write(
    pool: const AstPool&,
    smems: const SmemDecl[:],
    ep: SmemSlot[16]&,
    si: i64,
    line: i64,
    fname: const u8[:],
    err: u8[>..]&,
) -> bool {
    if si < 0 || si >= smems.len || si >= GPU_MAX_SMEM_ARRAYS { return true; }
    if ep[si].rd_unif {
        format(err, "gpu-check: shared-memory WAR data race on '", sym_str(pool.arena, smems[si].name),
               "' in ", fname, " at line ", line, " (read at line ", ep[si].rd_line,
               " without intervening gpu_barrier())");
        return false;
    }
    if !ep[si].wr_any {
        ep[si].wr_any = true;
        ep[si].wr_line = line;
    }
    return true;
}

// Scan an RHS expression for SMEM reads (and coop_load / coop_store calls).
recursive fn check_expr_smem_reads(
    pool: const AstPool&,
    eid: i64,
    in_div: bool,
    div_vars: const Sym[:],
    smems: const SmemDecl[:],
    ep: SmemSlot[16]&,
    fname: const u8[:],
    err: u8[>..]&,
) -> bool {
    if eid == NO_ID || eid >= pool.exprs.len { return true; }
    let e = pool.exprs[eid];
    if e.kind == EX_INDEX {
        if !check_expr_smem_reads(pool, e.b, in_div, div_vars, smems, ep, fname, err) { return false; }
        if e.a != NO_ID && e.a < pool.exprs.len && pool.exprs[e.a].kind == EX_IDENT {
            let si = find_smem_idx(smems, pool, sym_str(pool.arena, pool.exprs[e.a].sym));
            if si >= 0 {
                let idx_unif = !in_div && !expr_is_divergent(pool, e.b, div_vars, false);
                return smem_record_read(pool, smems, ep, si, idx_unif, e.line, fname, err);
            }
        }
        return check_expr_smem_reads(pool, e.a, in_div, div_vars, smems, ep, fname, err);
    }
    if e.kind == EX_UNARY || e.kind == EX_CAST || e.kind == EX_FIELD {
        return check_expr_smem_reads(pool, e.a, in_div, div_vars, smems, ep, fname, err);
    }
    if e.kind == EX_BINARY {
        return check_expr_smem_reads(pool, e.a, in_div, div_vars, smems, ep, fname, err)
            && check_expr_smem_reads(pool, e.b, in_div, div_vars, smems, ep, fname, err);
    }
    if e.kind == EX_CALL {
        if e.a != NO_ID && e.a < pool.exprs.len && pool.exprs[e.a].kind == EX_IDENT {
            let cname = sym_str(pool.arena, pool.exprs[e.a].sym);
            if (cname == "coop_load_a_row" || cname == "coop_load_b_row") && e.list_len >= 2 {
                let arg1 = pool.expr_ids[e.list_off + 1];
                if arg1 != NO_ID && arg1 < pool.exprs.len && pool.exprs[arg1].kind == EX_IDENT {
                    let si = find_smem_idx(smems, pool, sym_str(pool.arena, pool.exprs[arg1].sym));
                    if !smem_record_read(pool, smems, ep, si, !in_div, e.line, fname, err) { return false; }
                }
            } else if cname == "coop_store_c_row" && e.list_len >= 2 {
                let arg1 = pool.expr_ids[e.list_off + 1];
                if arg1 != NO_ID && arg1 < pool.exprs.len && pool.exprs[arg1].kind == EX_IDENT {
                    let si = find_smem_idx(smems, pool, sym_str(pool.arena, pool.exprs[arg1].sym));
                    if !smem_record_write(pool, smems, ep, si, e.line, fname, err) { return false; }
                }
            }
        }
        for i in 0..e.list_len {
            if !check_expr_smem_reads(pool, pool.expr_ids[e.list_off + i], in_div, div_vars, smems, ep, fname, err) {
                return false;
            }
        }
        return true;
    }
    if e.kind == EX_IF {
        if !check_expr_smem_reads(pool, e.a, in_div, div_vars, smems, ep, fname, err) { return false; }
        let cdiv = in_div || expr_is_divergent(pool, e.a, div_vars, false);
        return check_expr_smem_reads(pool, e.b, cdiv, div_vars, smems, ep, fname, err)
            && check_expr_smem_reads(pool, e.c, cdiv, div_vars, smems, ep, fname, err);
    }
    return true;
}

// Entry point: statically verifies one GPU kernel declaration.
// Returns (smem_bytes, ok).
fn check_gpu_kernel_safety(
    pool: const AstPool&,
    fd: const FnDecl&,
    err: u8[>..]&,
) -> i64, bool {
    let fname = sym_str(pool.arena, fd.name);
    let body = pool.exprs[fd.body_expr];
    if body.kind != EX_BLOCK {
        format(err, "gpu-check: kernel ", fname, " must have a block body");
        return 0, false;
    }

    // 1. Check unique parameter names
    for i in 0..fd.params_len {
        let ni = sym_str(pool.arena, pool.params[fd.params_off + i].name);
        for j in (i + 1)..fd.params_len {
            if ni == sym_str(pool.arena, pool.params[fd.params_off + j].name) {
                format(err, "gpu-check: duplicate buffer parameter '", ni, "' in ", fname);
                return 0, false;
            }
        }
    }

    // 2. Collect workgroup dimensions (default 256,1,1 matching emit_gpu.goose) & hoisted SMEM arrays
    var wg_x: i64 = 256;
    var wg_y: i64 = 1;
    var wg_z: i64 = 1;
    var smems: SmemDecl[>..] = [];
    var total_smem: i64 = 0;

    for si in 0..body.b {
        let st = pool.stmts[pool.stmt_ids[body.a + si]];
        if st.kind == ST_EXPR && st.a != NO_ID && st.a < pool.exprs.len {
            let ex = pool.exprs[st.a];
            if ex.kind == EX_CALL && ex.a != NO_ID && ex.a < pool.exprs.len && pool.exprs[ex.a].kind == EX_IDENT {
                if sym_str(pool.arena, pool.exprs[ex.a].sym) == "gpu_workgroup" {
                    if ex.list_len != 3 {
                        format(err, "gpu-check: gpu_workgroup expects 3 constant integer arguments in ", fname);
                        return 0, false;
                    }
                    let x, xok = eval_const_int(pool, pool.expr_ids[ex.list_off]);
                    let y, yok = eval_const_int(pool, pool.expr_ids[ex.list_off + 1]);
                    let z, zok = eval_const_int(pool, pool.expr_ids[ex.list_off + 2]);
                    if !(xok && yok && zok) {
                        format(err, "gpu-check: gpu_workgroup dimensions must be constant integers in ", fname);
                        return 0, false;
                    }
                    wg_x = x; wg_y = y; wg_z = z;
                }
            }
        } else if st.kind == ST_LET && st.list_len == 1 && st.ty != NO_ID && pool.types[st.ty].kind == TY_FIXED_ARR {
            let vsym = pool.syms[st.list_off];
            let vname = sym_str(pool.arena, vsym);
            if vname.len > 0 && vname[0] == 's' {
                let arr_t = pool.types[st.ty];
                if arr_t.length <= 0 {
                    format(err, "gpu-check: shared array '", vname, "' must have positive length in ", fname);
                    return total_smem, false;
                }
                let eb = smem_elem_bytes(pool, arr_t.inner);
                smems.push(SmemDecl { name: vsym, len: arr_t.length, elem_bytes: eb });
                total_smem = total_smem + arr_t.length * eb;
            }
        }
    }

    let wg_inv = wg_x * wg_y * wg_z;
    if wg_x <= 0 || wg_y <= 0 || wg_z <= 0 || wg_inv > GPU_MAX_WG_INVOCATIONS {
        format(err, "gpu-check: workgroup size (", wg_x, ", ", wg_y, ", ", wg_z, ") = ", wg_inv,
               " invocations exceeds portable Vulkan limit [1, ", GPU_MAX_WG_INVOCATIONS, "] in ", fname);
        return total_smem, false;
    }
    if total_smem > GPU_MAX_SMEM_BYTES {
        format(err, "gpu-check: shared memory ", total_smem, " bytes exceeds portable 48 KB (",
               GPU_MAX_SMEM_BYTES, " B) limit in ", fname);
        return total_smem, false;
    }

    // 3. Check workgroup-uniform barrier placement, static SMEM bounds, and barrier-epoch SMEM RAW/WAR races
    var wg_div_vars: Sym[>..] = [];
    var wg_div_ret = false;
    var wg_div_ctrl = false;
    var wg_ep = smem_epoch_new();
    if !check_block_safety(pool, fd.body_expr, false, wg_div_ret, wg_div_ctrl, wg_div_vars, false, false, smems, wg_ep, fname, err) {
        return total_smem, false;
    }
    // 4. Check subgroup-uniform barrier placement (`gpu_ly()` is subgroup-uniform iff wg_x >= 32 && wg_x % 32 == 0)
    let ly_sg_uniform = wg_x >= 32 && (wg_x % 32) == 0;
    var sg_div_vars: Sym[>..] = [];
    var sg_div_ret = false;
    var sg_div_ctrl = false;
    var sg_ep = smem_epoch_new();
    if !check_block_safety(pool, fd.body_expr, false, sg_div_ret, sg_div_ctrl, sg_div_vars, true, ly_sg_uniform, smems, sg_ep, fname, err) {
        return total_smem, false;
    }

    return total_smem, true;
}
