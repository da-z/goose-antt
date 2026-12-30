// Manifest schema and strict JSON validation for `goose-antt.json`.

import std;
import os;
import json;
import strbuf;

struct KvPair {
    key: Sym,
    val: Sym,
}

struct ContractDecl {
    func: Sym,
    file: Sym,
    requires_antt: Sym,
    ensures_antt: Sym,
    level: i64,
}

root struct ProjectManifest {
    arena: u8[>..] = [],
    name: Sym = SYM_EMPTY,
    entry: Sym = SYM_EMPTY,
    types_mount: Sym = SYM_EMPTY,
    proofs_dir: Sym = SYM_EMPTY,
    use_floats: bool = false,
    check_non_vacuity: bool = false,
    sources: Sym[>..] = [],
    type_prefixes: KvPair[>..] = [],
    spec_mounts: KvPair[>..] = [],
    native_extensions: Sym[>..] = [],
    axioms: Sym[>..] = [],
    spec_imports: Sym[>..] = [],
    model_fns: Sym[>..] = [],
    allow_ffi: Sym[>..] = [],
    contracts: ContractDecl[>..] = [],
}

fn manifest_read_str_list(
    r: json::Reader&,
    arena: u8[>..]&,
    out: Sym[>..]&,
    field_name: const u8[:],
    err: u8[>..]&,
) -> bool {
    if json::peek(r) == 'n' {
        json::skip_value(r);
        return true;
    }
    if json::peek(r) != '[' {
        format(err, "manifest field '", field_name, "' must be a list of strings");
        return false;
    }
    var ok = true;
    var scratch: u8[>..] = [];
    json::each_element(r) {
        if json::peek(r) != '"' {
            ok = false;
            format(err, "manifest field '", field_name, "' must be a list of strings");
            json::skip_value(r);
        } else {
            let s = json::read_string(r, scratch);
            out.push(sym_add(arena, s));
        }
    };
    return ok && r.error.len == 0;
}

fn manifest_read_kv_list(
    r: json::Reader&,
    arena: u8[>..]&,
    out: KvPair[>..]&,
    field_name: const u8[:],
    err: u8[>..]&,
) -> bool {
    let ch = json::peek(r);
    if ch == 'n' {
        json::skip_value(r);
        return true;
    }
    var ok = true;
    var scratch: u8[>..] = [];
    if ch == '{' {
        json::each_member(r) { key =>
            if json::peek(r) != '"' {
                ok = false;
                format(err, "manifest field '", field_name, "' must map strings to strings");
                json::skip_value(r);
            } else {
                let k = sym_add(arena, key);
                let v = sym_add(arena, json::read_string(r, scratch));
                out.push(KvPair { key: k, val: v });
            }
        };
        return ok && r.error.len == 0;
    }
    if ch == '[' {
        json::each_element(r) {
            if json::peek(r) != '{' {
                ok = false;
                format(err, "manifest field '", field_name, "' entries must have string 'key' and 'value'");
                json::skip_value(r);
            } else {
                var k = SYM_EMPTY;
                var v = SYM_EMPTY;
                var has_k = false;
                var has_v = false;
                json::each_member(r) { mk =>
                    if mk == "key" && json::peek(r) == '"' {
                        k = sym_add(arena, json::read_string(r, scratch));
                        has_k = true;
                    } else if mk == "value" && json::peek(r) == '"' {
                        v = sym_add(arena, json::read_string(r, scratch));
                        has_v = true;
                    } else {
                        json::skip_value(r);
                    }
                };
                if !(has_k && has_v) {
                    ok = false;
                    format(err, "manifest field '", field_name, "' entries must have string 'key' and 'value'");
                } else {
                    out.push(KvPair { key: k, val: v });
                }
            }
        };
        return ok && r.error.len == 0;
    }
    format(err, "manifest field '", field_name, "' must be an object or list of key/value pairs");
    return false;
}

fn manifest_read_contract(
    r: json::Reader&,
    arena: u8[>..]&,
    out: ContractDecl[>..]&,
    err: u8[>..]&,
) -> bool {
    if json::peek(r) != '{' {
        format(err, "each contract entry must be a JSON object");
        return false;
    }
    var func = SYM_EMPTY;
    var file = SYM_EMPTY;
    var req = sym_add(arena, "⊤");
    var ens = SYM_EMPTY;
    var level: i64 = 0;
    var ok = true;
    var scratch: u8[>..] = [];

    json::each_member(r) { mk =>
        if mk == "func" {
            if json::peek(r) != '"' {
                ok = false;
                format(err, "contract 'func' must be a string");
                json::skip_value(r);
            } else {
                func = sym_add(arena, trim(json::read_string(r, scratch)));
            }
        } else if mk == "file" {
            if json::peek(r) != '"' {
                ok = false;
                format(err, "contract 'file' must be a string");
                json::skip_value(r);
            } else {
                file = sym_add(arena, trim(json::read_string(r, scratch)));
            }
        } else if mk == "requires-antt" {
            if json::peek(r) != '"' {
                ok = false;
                format(err, "contract 'requires-antt' must be a string");
                json::skip_value(r);
            } else {
                let s = trim(json::read_string(r, scratch));
                if s.len > 0 { req = sym_add(arena, s); }
            }
        } else if mk == "ensures-antt" {
            if json::peek(r) != '"' {
                ok = false;
                format(err, "contract 'ensures-antt' must be a string");
                json::skip_value(r);
            } else {
                ens = sym_add(arena, trim(json::read_string(r, scratch)));
            }
        } else if mk == "level" {
            let lv = json::read_int(r);
            if lv < 0 {
                ok = false;
                format(err, "contract level must be >= 0");
            } else {
                level = lv;
            }
        } else {
            json::skip_value(r);
        }
    };
    if !ok || r.error.len > 0 { return false; }
    if sym_is_empty(func) {
        format(err, "each contract entry must have a non-empty string 'func'");
        return false;
    }
    out.push(ContractDecl {
        func: func,
        file: file,
        requires_antt: req,
        ensures_antt: ens,
        level: level,
    });
    return true;
}

fn load_manifest_text(text: const u8[:], m: ProjectManifest&, err: u8[>..]&) -> bool {
    var r = json::reader(text);
    if json::peek(r) != '{' {
        format(err, "goose-antt.json root must be a JSON object");
        return false;
    }

    var raw_exts: Sym[>..] = [];
    var has_entry = false;
    var has_proofs_dir = false;
    var ok = true;
    var scratch: u8[>..] = [];

    json::each_member(r) { key =>
        if !ok {
            json::skip_value(r);
        } else if key == "name" {
            if json::peek(r) != '"' {
                ok = false; format(err, "manifest field 'name' must be a string"); json::skip_value(r);
            } else {
                m.name = sym_add(m.arena, trim(json::read_string(r, scratch)));
            }
        } else if key == "entry" {
            if json::peek(r) != '"' {
                ok = false; format(err, "manifest field 'entry' must be a string"); json::skip_value(r);
            } else {
                m.entry = sym_add(m.arena, trim(json::read_string(r, scratch)));
                has_entry = true;
            }
        } else if key == "types-mount" {
            if json::peek(r) != '"' {
                ok = false; format(err, "manifest field 'types-mount' must be a string"); json::skip_value(r);
            } else {
                m.types_mount = sym_add(m.arena, trim(json::read_string(r, scratch)));
            }
        } else if key == "proofs-dir" {
            if json::peek(r) != '"' {
                ok = false; format(err, "manifest field 'proofs-dir' must be a string"); json::skip_value(r);
            } else {
                let s = trim(json::read_string(r, scratch));
                if s.len > 0 { m.proofs_dir = sym_add(m.arena, s); has_proofs_dir = true; }
            }
        } else if key == "use-floats" {
            let ch = json::peek(r);
            if ch != 't' && ch != 'f' {
                ok = false; format(err, "manifest field 'use-floats' must be a boolean"); json::skip_value(r);
            } else {
                m.use_floats = json::read_bool(r);
            }
        } else if key == "check-non-vacuity" {
            let ch = json::peek(r);
            if ch != 't' && ch != 'f' {
                ok = false; format(err, "manifest field 'check-non-vacuity' must be a boolean"); json::skip_value(r);
            } else {
                m.check_non_vacuity = json::read_bool(r);
            }
        } else if key == "sources" {
            ok = manifest_read_str_list(r, m.arena, m.sources, "sources", err);
        } else if key == "type-prefixes" {
            ok = manifest_read_kv_list(r, m.arena, m.type_prefixes, "type-prefixes", err);
        } else if key == "spec-mounts" {
            ok = manifest_read_kv_list(r, m.arena, m.spec_mounts, "spec-mounts", err);
        } else if key == "native-extensions" {
            ok = manifest_read_str_list(r, m.arena, raw_exts, "native-extensions", err);
        } else if key == "axioms" {
            ok = manifest_read_str_list(r, m.arena, m.axioms, "axioms", err);
        } else if key == "spec-imports" {
            ok = manifest_read_str_list(r, m.arena, m.spec_imports, "spec-imports", err);
        } else if key == "model-fns" {
            ok = manifest_read_str_list(r, m.arena, m.model_fns, "model-fns", err);
        } else if key == "allow-ffi" {
            ok = manifest_read_str_list(r, m.arena, m.allow_ffi, "allow-ffi", err);
        } else if key == "contracts" {
            if json::peek(r) != '[' {
                ok = false; format(err, "manifest must declare a list in 'contracts'"); json::skip_value(r);
            } else {
                json::each_element(r) {
                    if ok {
                        ok = manifest_read_contract(r, m.arena, m.contracts, err);
                    } else {
                        json::skip_value(r);
                    }
                };
            }
        } else {
            json::skip_value(r);
        }
    };

    if !ok { return false; }
    if !json::finish(r) {
        format(err, "invalid JSON in goose-antt.json: ", json::message(r));
        return false;
    }
    if sym_is_empty(m.name) {
        format(err, "manifest must declare a non-empty string 'name'");
        return false;
    }
    if m.sources.len == 0 {
        format(err, "manifest must list at least one Goose file in 'sources'");
        return false;
    }
    if !has_entry {
        m.entry = m.sources[0];
    } else if sym_is_empty(m.entry) {
        format(err, "manifest field 'entry' must be a non-empty string");
        return false;
    }
    if !has_proofs_dir {
        m.proofs_dir = sym_add(m.arena, "proofs");
    }
    if m.contracts.len == 0 {
        format(err, "manifest must declare at least one contract in 'contracts'");
        return false;
    }

    // Ensure "nat" is always first in native_extensions.
    m.native_extensions.push(sym_add(m.arena, "nat"));
    for ext in raw_exts {
        if !sym_eq(m.arena, ext, "nat") {
            m.native_extensions.push(ext);
        }
    }
    return true;
}

fn load_manifest_file(pkg_dir: const u8[:], m: ProjectManifest&, err: u8[>..]&) -> bool {
    var path: u8[>..] = [];
    format(path, pkg_dir, "/goose-antt.json");
    if !file_exists(path) {
        format(err, "manifest not found: ", path);
        return false;
    }
    var text: u8[>..] = [];
    if !read_file(path, text) {
        format(err, "could not read manifest: ", path);
        return false;
    }
    return load_manifest_text(text, m, err);
}
