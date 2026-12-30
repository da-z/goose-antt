// Idiomatic Goose GPU kernel intrinsics (`gpu_lang`).
//
// Imported by `.goose` GPU kernel files so every kernel is 100% valid,
// type-checked Goose (`goose check`) AND transpiled directly to GLSL 450 /
// Vulkan 1.4 SPIR-V by `goose-antt compile-gpu`.

import math;

struct Vec4 {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

fn vec4(x: f32, y: f32, z: f32, w: f32) -> Vec4 {
    return Vec4 { x: x, y: y, z: z, w: w };
}

fn vec4_splat(v: f32) -> Vec4 {
    return Vec4 { x: v, y: v, z: v, w: v };
}

fn vec4_add(a: Vec4, b: Vec4) -> Vec4 {
    return Vec4 { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z, w: a.w + b.w };
}

fn vec4_sub(a: Vec4, b: Vec4) -> Vec4 {
    return Vec4 { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z, w: a.w - b.w };
}

fn vec4_mul(a: Vec4, b: Vec4) -> Vec4 {
    return Vec4 { x: a.x * b.x, y: a.y * b.y, z: a.z * b.z, w: a.w * b.w };
}

fn vec4_div(a: Vec4, b: Vec4) -> Vec4 {
    return Vec4 { x: a.x / b.x, y: a.y / b.y, z: a.z / b.z, w: a.w / b.w };
}

fn vec4_scale(s: f32, a: Vec4) -> Vec4 {
    return Vec4 { x: s * a.x, y: s * a.y, z: s * a.z, w: s * a.w };
}

fn vec4_fma(s: f32, a: Vec4, acc: Vec4) -> Vec4 {
    return Vec4 { x: acc.x + s * a.x, y: acc.y + s * a.y, z: acc.z + s * a.z, w: acc.w + s * a.w };
}

fn vec4_abs(a: Vec4) -> Vec4 {
    return Vec4 {
        x: if a.x < 0.0 { -a.x } else { a.x },
        y: if a.y < 0.0 { -a.y } else { a.y },
        z: if a.z < 0.0 { -a.z } else { a.z },
        w: if a.w < 0.0 { -a.w } else { a.w },
    };
}

fn vec4_sqrt(a: Vec4) -> Vec4 {
    return Vec4 {
        x: sqrt(a.x),
        y: sqrt(a.y),
        z: sqrt(a.z),
        w: sqrt(a.w),
    };
}

fn vec4_dot(a: Vec4, b: Vec4) -> f32 {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// Workgroup / thread intrinsics (lowered to GLSL layout / gl_* / barrier())
fn gpu_workgroup(x: u32, y: u32, z: u32) {
    let _ = x + y + z;
}
fn gpu_wg_x() -> u32 { return 0; }
fn gpu_wg_y() -> u32 { return 0; }
fn gpu_wg_z() -> u32 { return 0; }
fn gpu_lx() -> u32 { return 0; }
fn gpu_ly() -> u32 { return 0; }
fn gpu_gid_x() -> u32 { return 0; }
fn gpu_gid_y() -> u32 { return 0; }
fn gpu_barrier() {}

// Scalar GPU math intrinsics (lowered to GLSL 450 built-ins)
fn gpu_rsqrt(x: f32) -> f32 { return 1.0 / sqrt(x); }
fn gpu_sqrt(x: f32) -> f32 { return sqrt(x); }
fn gpu_exp(x: f32) -> f32 { return exp(x); }
fn gpu_log(x: f32) -> f32 { return log(x); }
fn gpu_pow(x: f32, y: f32) -> f32 { return pow(x, y); }
fn gpu_max(a: f32, b: f32) -> f32 { return if a > b { a } else { b }; }
fn gpu_min(a: f32, b: f32) -> f32 { return if a < b { a } else { b }; }
fn gpu_abs(x: f32) -> f32 { return if x < 0.0 { -x } else { x }; }
