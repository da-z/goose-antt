// Command-line interface for goose-antt (100% pure Goose implementation).

import std;
import os;
import manifest;
import runner;
import fuzz;
import emit_gpu;

const USAGE = "usage:\n  goose-antt emit <pkg-dir>\n  goose-antt verify <pkg-dir> [--no-cache] [--core|--no-core]\n  goose-antt audit <pkg-dir>\n  goose-antt fuzz <pkg-dir> [--max-mutants N] [--strict]\n  goose-antt emit-gpu <pkg-dir> <out.glsl>\n  goose-antt compile-gpu <kernels.goose> <out_shaders.goose> [verified-pkg]\n  goose-antt --help\n";

fn main() {
    let av = args();
    if av.len < 2 {
        write_stdout(USAGE);
        exit(2);
    }
    let cmd = av[1];
    if cmd == "--help" || cmd == "-h" || cmd == "help" {
        write_stdout(USAGE);
        return;
    }

    var report: u8[>..] = [];
    var err: u8[>..] = [];

    if cmd == "emit" || cmd == "audit" {
        if av.len == 3 && (av[2] == "--help" || av[2] == "-h") {
            write_stdout(USAGE);
            return;
        }
        if av.len != 3 || starts_with(av[2], "-") {
            var msg: u8[>..] = [];
            format(msg, "goose-antt: ", cmd, " expects exactly one package directory\n");
            write_stderr(msg);
            exit(2);
        }
        let ok = if cmd == "emit" {
            emit_package(av[2], report, err)
        } else {
            audit_package(av[2], report, err)
        };
        if !ok {
            var msg: u8[>..] = [];
            format(msg, "goose-antt: ", err, "\n");
            write_stderr(msg);
            exit(1);
        }
        if cmd == "audit" {
            var pkg_abs: u8[>..] = [];
            var m = ProjectManifest {};
            var lerr: u8[>..] = [];
            if resolve_abs_dir(av[2], pkg_abs, lerr) && load_manifest_file(pkg_abs, m, lerr) {
                var lint_out: u8[>..] = [];
                var warns: i64 = 0;
                let _ = lint_package_specs(pkg_abs, m, lint_out, warns);
                format(report, "spec warnings: ", warns, "\n");
                format(report, lint_out);
            }
        }
        write_stdout(report);
        return;
    }

    if cmd == "emit-gpu" {
        if av.len != 4 {
            write_stderr("goose-antt: emit-gpu expects <pkg-dir> <out.glsl>\n");
            exit(2);
        }
        if !emit_gpu_package(av[2], av[3], report, err) {
            var msg: u8[>..] = [];
            format(msg, "goose-antt: ", err, "\n");
            write_stderr(msg);
            exit(1);
        }
        write_stdout(report);
        return;
    }

    if cmd == "compile-gpu" {
        var gpu_target: i64 = GPU_TGT_VULKAN;
        var pos_args: i64[>..] = [];
        var ai: i64 = 2;
        while ai < av.len {
            if av[ai] == "--metal" {
                gpu_target = GPU_TGT_METAL;
            } else if av[ai] == "--cuda" {
                gpu_target = GPU_TGT_CUDA;
            } else if av[ai] == "--hip" {
                gpu_target = GPU_TGT_HIP;
            } else if av[ai] == "--target" {
                if ai + 1 >= av.len {
                    write_stderr("goose-antt: --target requires a value (vulkan|metal|cuda|hip)\n");
                    exit(2);
                }
                ai += 1;
                if av[ai] == "metal" { gpu_target = GPU_TGT_METAL; }
                else if av[ai] == "cuda" { gpu_target = GPU_TGT_CUDA; }
                else if av[ai] == "hip" { gpu_target = GPU_TGT_HIP; }
                else if av[ai] == "vulkan" { gpu_target = GPU_TGT_VULKAN; }
                else {
                    write_stderr("goose-antt: unknown --target (expected vulkan, metal, cuda, or hip)\n");
                    exit(2);
                }
            } else {
                pos_args.push(ai);
            }
            ai += 1;
        }
        if pos_args.len != 2 && pos_args.len != 3 {
            write_stderr("goose-antt: compile-gpu expects [--target vulkan|metal|cuda] <kernels.goose> <out_shaders.goose> [verified-pkg]\n");
            exit(2);
        }
        let opt_pkg: const u8[:] = if pos_args.len == 3 { av[pos_args[2]] } else { "" };
        if !compile_gpu_kernels_target(av[pos_args[0]], av[pos_args[1]], opt_pkg, gpu_target, report, err) {
            var msg: u8[>..] = [];
            format(msg, "goose-antt: ", err, "\n");
            write_stderr(msg);
            exit(1);
        }
        write_stdout(report);
        return;
    }

    if cmd == "fuzz" {
        var pkg: u8[>..] = [];
        var max_mutants: i64 = 24;
        var strict = false;
        var i: i64 = 2;
        while i < av.len {
            let a = av[i];
            if a == "--help" || a == "-h" {
                write_stdout(USAGE);
                return;
            } else if a == "--strict" {
                strict = true;
            } else if a == "--max-mutants" && i + 1 < av.len {
                let n, ok = parse_int(av[i + 1]);
                if ok && n >= 0 { max_mutants = n; }
                i += 2;
                continue;
            } else if starts_with(a, "-") {
                var msg: u8[>..] = [];
                format(msg, "goose-antt: unknown option '", a, "'\n");
                write_stderr(msg);
                exit(2);
            } else if pkg.len == 0 {
                format(pkg, a);
            } else {
                write_stderr("goose-antt: fuzz expects one package directory\n");
                exit(2);
            }
            i += 1;
        }
        if pkg.len == 0 {
            write_stderr("goose-antt: fuzz expects a package directory\n");
            exit(2);
        }
        if !fuzz_package(pkg, max_mutants, strict, report, err) {
            var msg: u8[>..] = [];
            format(msg, "goose-antt: ", err, "\n");
            write_stderr(msg);
            exit(1);
        }
        write_stdout(report);
        return;
    }

    if cmd == "verify" {
        var pkg: u8[>..] = [];
        var no_cache = false;
        var use_core = true;
        for i in 2..av.len {
            let a = av[i];
            if a == "--no-cache" {
                no_cache = true;
            } else if a == "--core" {
                use_core = true;
            } else if a == "--no-core" {
                use_core = false;
            } else if a == "--help" || a == "-h" {
                write_stdout(USAGE);
                return;
            } else if starts_with(a, "-") {
                var msg: u8[>..] = [];
                format(msg, "goose-antt: unknown option '", a, "'\n");
                write_stderr(msg);
                exit(2);
            } else if pkg.len == 0 {
                format(pkg, a);
            } else {
                write_stderr("goose-antt: verify expects one package directory\n");
                exit(2);
            }
        }
        if pkg.len == 0 {
            write_stderr("goose-antt: verify expects a package directory\n");
            exit(2);
        }
        let opts = VerifyOptions { no_cache: no_cache, use_core: use_core };
        if !verify_package(pkg, opts, report, err) {
            var msg: u8[>..] = [];
            format(msg, "goose-antt: ", err, "\n");
            write_stderr(msg);
            exit(1);
        }
        write_stdout(report);
        return;
    }

    var msg: u8[>..] = [];
    format(msg, "goose-antt: unknown command '", cmd, "'\n", USAGE);
    write_stderr(msg);
    exit(2);
}
