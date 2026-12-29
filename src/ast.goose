// Arena-allocated AST definitions for Goose source files.
//
// All nodes live in a single `root struct AstPool` with flat integer handles
// (`-1` means none) and contiguous `(first, count)` child ranges.

import std;
import strbuf;

const NO_ID: i64 = -1;

// TypeExpr kinds
const TY_NAMED: i64 = 0;
const TY_FIXED_ARR: i64 = 1;
const TY_DYN_ARR: i64 = 2;
const TY_SLICE: i64 = 3;
const TY_REF: i64 = 4;

struct TypeNode {
    kind: i64,
    name: Sym,
    inner: i64,       // elem or inner TypeId
    length: i64,      // FixedArrayType length
    args_off: i64,    // NamedType generic args in `type_ids`
    args_len: i64,
    is_const: bool,
    is_distinct: bool,
}

// Expr kinds
const EX_INT: i64 = 0;
const EX_FLOAT: i64 = 1;
const EX_BOOL: i64 = 2;
const EX_STR: i64 = 3;
const EX_IDENT: i64 = 4;
const EX_UNARY: i64 = 5;
const EX_BINARY: i64 = 6;
const EX_CAST: i64 = 7;
const EX_FIELD: i64 = 8;
const EX_INDEX: i64 = 9;
const EX_SLICE: i64 = 10;
const EX_CALL: i64 = 11;
const EX_STRUCT_LIT: i64 = 12;
const EX_ARRAY_LIT: i64 = 13;
const EX_IF: i64 = 14;
const EX_MATCH: i64 = 15;
const EX_BLOCK: i64 = 16;

struct ExprNode {
    kind: i64,
    line: i64,
    sym: Sym,         // raw int/float, str value, ident, op, field_name, type_name
    int_val: i64,     // IntLit value (or 1/0 for BoolLit)
    a: i64,           // operand / lhs / expr / base / callee / cond / scrutinee / stmts_off
    b: i64,           // rhs / target(TypeId) / index / start / then_block / stmts_len
    c: i64,           // end / else_branch / repeat_count / tail_expr
    list_off: i64,    // call args (expr_ids), struct fields (field_inits), array elems (expr_ids), match arms
    list_len: i64,
    flag: bool,       // wrapping (as!), has_rest (StructLit)
}

struct FieldInit {
    name: Sym,        // SYM_EMPTY for positional
    expr: i64,
}

struct MatchPatItem {
    variant: Sym,
    has_lo: bool,
    lo: i64,
    has_hi: bool,
    hi: i64,
}

struct MatchArmNode {
    items_off: i64,
    items_len: i64,
    binding: Sym,     // SYM_EMPTY if none
    body: i64,        // ExprId
    line: i64,
}

// Stmt kinds
const ST_LET: i64 = 0;
const ST_ASSIGN: i64 = 1;
const ST_RETURN: i64 = 2;
const ST_SIMD_FOR: i64 = 3;
const ST_FOR: i64 = 4;
const ST_WHILE: i64 = 5;
const ST_CONTROL: i64 = 6;
const ST_EXPR: i64 = 7;

struct StmtNode {
    kind: i64,
    line: i64,
    sym: Sym,         // op (Assign), var (For/SimdFor), kind ("break"/"continue")
    ty: i64,          // optional TypeId (LetStmt)
    a: i64,           // value (Let/Assign), target (Assign->b), count (SimdFor), start (For), cond (While), expr (Expr)
    b: i64,           // target (Assign), body (SimdFor/For/While), end (For)
    c: i64,           // body (For)
    list_off: i64,    // names (syms) for LetStmt, values (expr_ids) for ReturnStmt
    list_len: i64,
    flag1: bool,      // is_var (Let), is_par (SimdFor/For)
    flag2: bool,      // inclusive (For)
}

struct FieldDef {
    name: Sym,
    ty: i64,
    default_expr: i64,
    line: i64,
}

struct StructDecl {
    name: Sym,
    fields_off: i64,
    fields_len: i64,
    tparams_off: i64,
    tparams_len: i64,
    is_root: bool,
    line: i64,
}

const VK_UNIT: i64 = 0;
const VK_TUPLE: i64 = 1;
const VK_NAMED: i64 = 2;

struct VariantDef {
    name: Sym,
    kind: i64,
    tuple_off: i64,
    tuple_len: i64,
    fields_off: i64,
    fields_len: i64,
    line: i64,
}

struct EnumDecl {
    name: Sym,
    variants_off: i64,
    variants_len: i64,
    line: i64,
}

struct TypeAliasDecl {
    name: Sym,
    target: i64,
    line: i64,
}

struct ConstDecl {
    name: Sym,
    ty: i64,
    value: i64,
    is_const: bool,
    line: i64,
}

struct ParamDef {
    name: Sym,
    ty: i64,
    line: i64,
}

struct FnDecl {
    name: Sym,
    params_off: i64,
    params_len: i64,
    rets_off: i64,
    rets_len: i64,
    mods_off: i64,
    mods_len: i64,
    tparams_off: i64,
    tparams_len: i64,
    requires_expr: i64,
    ensures_expr: i64,
    body_expr: i64,       // EX_BLOCK or NO_ID
    extern_sym: Sym,      // SYM_EMPTY if none
    is_extern: bool,
    line: i64,
}

struct SourceFile {
    path: Sym,
    rel_path: Sym,
    imports_off: i64,
    imports_len: i64,
    structs_off: i64,
    structs_len: i64,
    enums_off: i64,
    enums_len: i64,
    aliases_off: i64,
    aliases_len: i64,
    consts_off: i64,
    consts_len: i64,
    fns_off: i64,
    fns_len: i64,
}

root struct AstPool {
    arena: u8[>..] = [],
    types: TypeNode[>..] = [],
    type_ids: i64[>..] = [],
    exprs: ExprNode[>..] = [],
    expr_ids: i64[>..] = [],
    stmts: StmtNode[>..] = [],
    stmt_ids: i64[>..] = [],
    syms: Sym[>..] = [],
    field_inits: FieldInit[>..] = [],
    pat_items: MatchPatItem[>..] = [],
    match_arms: MatchArmNode[>..] = [],
    fields: FieldDef[>..] = [],
    variants: VariantDef[>..] = [],
    params: ParamDef[>..] = [],
    structs: StructDecl[>..] = [],
    enums: EnumDecl[>..] = [],
    aliases: TypeAliasDecl[>..] = [],
    consts: ConstDecl[>..] = [],
    fns: FnDecl[>..] = [],
    files: SourceFile[>..] = [],
}

fn ast_add_type(p: AstPool&, node: TypeNode) -> i64 {
    let id = p.types.len;
    p.types.push(node);
    return id;
}

fn ast_add_expr(p: AstPool&, node: ExprNode) -> i64 {
    let id = p.exprs.len;
    p.exprs.push(node);
    return id;
}

fn ast_add_stmt(p: AstPool&, node: StmtNode) -> i64 {
    let id = p.stmts.len;
    p.stmts.push(node);
    return id;
}
