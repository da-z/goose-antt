// Goose headless native Apple Silicon Metal compute runtime (pure C via libobjc + dlopen).
//
// Implements the exact same `goose_vk_*` ABI as `vk_compute.h` on macOS (arm64 / x86_64):
//   - Zero-copy unified memory (`MTLResourceStorageModeShared`)
//   - Runtime MSL compilation (`newLibraryWithSource:options:error:`)
//   - Native `simdgroup_half8x8` / `simdgroup_float8x8` matrix cores
//   - Single-encoder reusable command replay (`cmd_begin_reusable` / `cmd_resubmit_timed`)
//   - Zero extra linker flags (`dlopen` loads libobjc, Metal.framework & Foundation.framework)

#ifndef GOOSE_METAL_COMPUTE_H
#define GOOSE_METAL_COMPUTE_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>

typedef void* mtl_id;
typedef void* mtl_cls;
typedef void* mtl_sel;

static void* g_objc_lib = NULL;
static mtl_cls (*p_objc_getClass)(const char*) = NULL;
static mtl_sel (*p_sel_registerName)(const char*) = NULL;
static void*   p_objc_msgSend = NULL;
static void*   (*p_objc_autoreleasePoolPush)(void) = NULL;
static void    (*p_objc_autoreleasePoolPop)(void*) = NULL;

#define MTL_MAX_BUFS  8192
#define MTL_MAX_PIPES 4096
#define MTL_MAX_BIND  31
#define MTL_MAX_CMDS  128

typedef struct {
    unsigned long width;
    unsigned long height;
    unsigned long depth;
} MTLSize_t;

typedef struct {
    mtl_id   buf;
    void*    ptr;
    size_t   size;
    int      in_use;
} MtlBufSlot;

typedef struct {
    mtl_id   pso;
    uint32_t wg_x, wg_y, wg_z;
    int      n_ro, n_rw;
    int64_t  bufs[MTL_MAX_BIND];
    int      n_bufs;
    int      in_use;
} MtlPipeSlot;

typedef struct {
    int      is_barrier; // 0 = dispatch, 1 = barrier, 2 = blit buffer copy
    int      pipe_id;    // or src_id when is_barrier == 2
    uint32_t gx, gy, gz; // or dst_id in gx when is_barrier == 2
    int64_t  src_off, dst_off, copy_sz;
} MtlCmdOp;

typedef struct {
    MtlCmdOp* ops;
    int       len;
    int       cap;
} MtlCmdList;

#define MTL_MAX_PSO_CACHE 256

typedef struct {
    const uint8_t* ptr;
    int64_t        len;
    mtl_id         pso;
    uint32_t       wg_x, wg_y, wg_z;
} MtlPsoCacheEntry;

static void*             g_mtl_lib   = NULL;
static void*             g_fnd_lib   = NULL;
static mtl_id            g_mtl_dev   = NULL;
static mtl_id            g_mtl_queue = NULL;
static MtlBufSlot        g_mtl_bufs[MTL_MAX_BUFS];
static MtlPipeSlot       g_mtl_pipes[MTL_MAX_PIPES];
static MtlCmdList        g_mtl_cmds[MTL_MAX_CMDS];
static MtlPsoCacheEntry  g_mtl_pso_cache[MTL_MAX_PSO_CACHE];
static int               g_mtl_pso_cnt = 0;
static int               g_mtl_slot  = 0;
static mtl_id            g_mtl_async_cb = NULL;
static uint64_t          g_mtl_async_t0 = 0;

static uint64_t mtl_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline mtl_id mtl_msg0(mtl_id o, const char* s) {
    return ((mtl_id(*)(mtl_id, mtl_sel))p_objc_msgSend)(o, p_sel_registerName(s));
}
static inline void mtl_msg0_v(mtl_id o, const char* s) {
    ((void(*)(mtl_id, mtl_sel))p_objc_msgSend)(o, p_sel_registerName(s));
}
static inline void* mtl_msg0_p(mtl_id o, const char* s) {
    return ((void*(*)(mtl_id, mtl_sel))p_objc_msgSend)(o, p_sel_registerName(s));
}
static inline mtl_id mtl_nsstr(const char* s, size_t len) {
    mtl_cls cls = p_objc_getClass("NSString");
    mtl_id alloc = ((mtl_id(*)(mtl_cls, mtl_sel))p_objc_msgSend)(cls, p_sel_registerName("alloc"));
    // NSUTF8StringEncoding = 4
    return ((mtl_id(*)(mtl_id, mtl_sel, const void*, unsigned long, unsigned long))p_objc_msgSend)(
        alloc, p_sel_registerName("initWithBytes:length:encoding:"), s, (unsigned long)len, 4UL);
}
static inline const char* mtl_utf8(mtl_id nsstr) {
    if (!nsstr) return "";
    return ((const char*(*)(mtl_id, mtl_sel))p_objc_msgSend)(nsstr, p_sel_registerName("UTF8String"));
}

static inline int64_t goose_vk_init(void) {
    if (g_mtl_dev) return 0;
    g_objc_lib = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY);
    if (!g_objc_lib) return -10;
    p_objc_getClass            = (mtl_cls (*)(const char*))dlsym(g_objc_lib, "objc_getClass");
    p_sel_registerName         = (mtl_sel (*)(const char*))dlsym(g_objc_lib, "sel_registerName");
    p_objc_msgSend             = dlsym(g_objc_lib, "objc_msgSend");
    p_objc_autoreleasePoolPush = (void* (*)(void))dlsym(g_objc_lib, "objc_autoreleasePoolPush");
    p_objc_autoreleasePoolPop  = (void (*)(void*))dlsym(g_objc_lib, "objc_autoreleasePoolPop");
    if (!p_objc_getClass || !p_sel_registerName || !p_objc_msgSend ||
        !p_objc_autoreleasePoolPush || !p_objc_autoreleasePoolPop) return -11;
    g_fnd_lib = dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", RTLD_LAZY);
    g_mtl_lib = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY);
    if (!g_mtl_lib) {
        fprintf(stderr, "metal_compute: failed to load Metal.framework\n");
        return -1;
    }
    typedef mtl_id (*PFN_MTLCreateSystemDefaultDevice)(void);
    PFN_MTLCreateSystemDefaultDevice fn_create =
        (PFN_MTLCreateSystemDefaultDevice)dlsym(g_mtl_lib, "MTLCreateSystemDefaultDevice");
    if (!fn_create) return -2;
    g_mtl_dev = fn_create();
    if (!g_mtl_dev) {
        fprintf(stderr, "metal_compute: MTLCreateSystemDefaultDevice returned NULL\n");
        return -3;
    }
    g_mtl_queue = mtl_msg0(g_mtl_dev, "newCommandQueue");
    if (!g_mtl_queue) return -4;
    memset(g_mtl_bufs, 0, sizeof(g_mtl_bufs));
    memset(g_mtl_pipes, 0, sizeof(g_mtl_pipes));
    memset(g_mtl_cmds, 0, sizeof(g_mtl_cmds));
    g_mtl_pso_cnt = 0;
    g_mtl_slot = 0;
    return 0;
}

static inline void goose_vk_print_device(void) {
    if (!g_mtl_dev) return;
    void* pool = p_objc_autoreleasePoolPush();
    mtl_id name = mtl_msg0(g_mtl_dev, "name");
    printf("Metal GPU: %s\n", mtl_utf8(name));
    fflush(stdout);
    p_objc_autoreleasePoolPop(pool);
}

static inline int64_t goose_vk_buf_create(int64_t size_bytes) {
    if (!g_mtl_dev || size_bytes <= 0) return -1;
    int slot = -1;
    for (int i = 0; i < MTL_MAX_BUFS; i++) {
        if (!g_mtl_bufs[i].in_use) { slot = i; break; }
    }
    if (slot < 0) return -2;
    // MTLResourceStorageModeShared = 0 (unified Apple Silicon memory!)
    mtl_id buf = ((mtl_id(*)(mtl_id, mtl_sel, unsigned long, unsigned long))p_objc_msgSend)(
        g_mtl_dev, p_sel_registerName("newBufferWithLength:options:"),
        (unsigned long)size_bytes, 0UL);
    if (!buf) return -3;
    void* ptr = mtl_msg0_p(buf, "contents");
    g_mtl_bufs[slot].buf    = buf;
    g_mtl_bufs[slot].ptr    = ptr;
    g_mtl_bufs[slot].size   = (size_t)size_bytes;
    g_mtl_bufs[slot].in_use = 1;
    return (int64_t)slot;
}

static inline int64_t goose_vk_buf_create_host(int64_t size_bytes) {
    return goose_vk_buf_create(size_bytes);
}

static inline int64_t mtl_copy_in(int64_t id_buf, int64_t off_bytes, const void* src, int64_t count, size_t elem_sz) {
    if (id_buf < 0 || id_buf >= MTL_MAX_BUFS || !g_mtl_bufs[id_buf].in_use) return -1;
    if (off_bytes < 0 || count < 0) return -2;
    if (count == 0) return 0;
    if (!src) return -3;
    size_t off = (size_t)off_bytes;
    size_t nbytes = (size_t)count * elem_sz;
    if (off > g_mtl_bufs[id_buf].size || nbytes > g_mtl_bufs[id_buf].size - off) return -2;
    memcpy((uint8_t*)g_mtl_bufs[id_buf].ptr + off, src, nbytes);
    return 0;
}

static inline int64_t mtl_copy_out_at(int64_t id_buf, int64_t off_bytes, void* dst, int64_t count, size_t elem_sz) {
    if (id_buf < 0 || id_buf >= MTL_MAX_BUFS || !g_mtl_bufs[id_buf].in_use) return -1;
    if (off_bytes < 0 || count < 0) return -2;
    if (count == 0) return 0;
    if (!dst) return -3;
    size_t off = (size_t)off_bytes;
    size_t nbytes = (size_t)count * elem_sz;
    if (off > g_mtl_bufs[id_buf].size || nbytes > g_mtl_bufs[id_buf].size - off) return -2;
    memcpy(dst, (uint8_t*)g_mtl_bufs[id_buf].ptr + off, nbytes);
    return 0;
}

static inline int64_t goose_vk_upload_f32(int64_t id_buf, sl_f32 data) {
    return mtl_copy_in(id_buf, 0, data.data, data.len, sizeof(float));
}
static inline int64_t goose_vk_upload_f32_at(int64_t id_buf, int64_t off_bytes, sl_f32 data) {
    return mtl_copy_in(id_buf, off_bytes, data.data, data.len, sizeof(float));
}
static inline int64_t goose_vk_download_f32(int64_t id_buf, sl_f32 data) {
    return mtl_copy_out_at(id_buf, 0, data.data, data.len, sizeof(float));
}
static inline int64_t goose_vk_download_f32_at(int64_t id_buf, int64_t off_bytes, sl_f32 data) {
    return mtl_copy_out_at(id_buf, off_bytes, data.data, data.len, sizeof(float));
}
static inline int64_t goose_vk_upload_u32(int64_t id_buf, sl_u32 data) {
    return mtl_copy_in(id_buf, 0, data.data, data.len, sizeof(uint32_t));
}
static inline int64_t goose_vk_upload_u32_at(int64_t id_buf, int64_t off_bytes, sl_u32 data) {
    return mtl_copy_in(id_buf, off_bytes, data.data, data.len, sizeof(uint32_t));
}
static inline int64_t goose_vk_download_u32(int64_t id_buf, sl_u32 data) {
    return mtl_copy_out_at(id_buf, 0, data.data, data.len, sizeof(uint32_t));
}
static inline int64_t goose_vk_download_u32_at(int64_t id_buf, int64_t off_bytes, sl_u32 data) {
    return mtl_copy_out_at(id_buf, off_bytes, data.data, data.len, sizeof(uint32_t));
}

static inline int64_t goose_vk_pipe_create(sl_u8 blob, int64_t n_ro, int64_t n_rw) {
    if (!g_mtl_dev || blob.len <= 0 || !blob.data || n_ro < 0 || n_rw < 0 || n_ro + n_rw > MTL_MAX_BIND) return -1;
    int slot = -1;
    for (int i = 0; i < MTL_MAX_PIPES; i++) {
        if (!g_mtl_pipes[i].in_use) { slot = i; break; }
    }
    if (slot < 0) return -2;

    // Fast path: reuse cached PSO for identical shader blob (avoids 2400x MSL recompiles!)
    for (int c = 0; c < g_mtl_pso_cnt; c++) {
        if (g_mtl_pso_cache[c].ptr == blob.data && g_mtl_pso_cache[c].len == blob.len) {
            g_mtl_pipes[slot].pso    = g_mtl_pso_cache[c].pso;
            g_mtl_pipes[slot].wg_x   = g_mtl_pso_cache[c].wg_x;
            g_mtl_pipes[slot].wg_y   = g_mtl_pso_cache[c].wg_y;
            g_mtl_pipes[slot].wg_z   = g_mtl_pso_cache[c].wg_z;
            g_mtl_pipes[slot].n_ro   = (int)n_ro;
            g_mtl_pipes[slot].n_rw   = (int)n_rw;
            g_mtl_pipes[slot].n_bufs = 0;
            g_mtl_pipes[slot].in_use = 1;
            return (int64_t)slot;
        }
    }

    uint32_t wx = 256, wy = 1, wz = 1;
    const char* src = (const char*)blob.data;
    int64_t pos = 0;
    while (pos < blob.len && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) pos++;
    if (blob.len - pos > 6 && strncmp(src + pos, "// WG:", 6) == 0) {
        char hdr[64];
        int64_t hlen = 0;
        int64_t p2 = pos + 6;
        while (p2 < blob.len && src[p2] != '\n' && hlen < 63) hdr[hlen++] = src[p2++];
        hdr[hlen] = '\0';
        uint32_t tx = 0, ty = 0, tz = 0;
        if (sscanf(hdr, "%u %u %u", &tx, &ty, &tz) == 3 && tx > 0 && ty > 0 && tz > 0) {
            wx = tx; wy = ty; wz = tz;
        }
    }

    void* pool = p_objc_autoreleasePoolPush();
    mtl_id ns_src = mtl_nsstr(src, (size_t)blob.len);
    mtl_id err = NULL;
    mtl_id lib = ((mtl_id(*)(mtl_id, mtl_sel, mtl_id, mtl_id, mtl_id*))p_objc_msgSend)(
        g_mtl_dev, p_sel_registerName("newLibraryWithSource:options:error:"),
        ns_src, NULL, &err);
    mtl_msg0_v(ns_src, "release");
    if (!lib) {
        if (err) {
            mtl_id desc = mtl_msg0(err, "localizedDescription");
            fprintf(stderr, "metal_compute: MSL compile error:\n%s\n", mtl_utf8(desc));
        }
        p_objc_autoreleasePoolPop(pool);
        return -3;
    }

    mtl_id fn_name = mtl_nsstr("goose_main", 10);
    mtl_id fn = ((mtl_id(*)(mtl_id, mtl_sel, mtl_id))p_objc_msgSend)(
        lib, p_sel_registerName("newFunctionWithName:"), fn_name);
    mtl_msg0_v(fn_name, "release");
    mtl_msg0_v(lib, "release");
    if (!fn) {
        fprintf(stderr, "metal_compute: missing kernel function 'goose_main'\n");
        p_objc_autoreleasePoolPop(pool);
        return -4;
    }

    err = NULL;
    mtl_id pso = ((mtl_id(*)(mtl_id, mtl_sel, mtl_id, mtl_id*))p_objc_msgSend)(
        g_mtl_dev, p_sel_registerName("newComputePipelineStateWithFunction:error:"),
        fn, &err);
    mtl_msg0_v(fn, "release");
    if (!pso) {
        if (err) {
            mtl_id desc = mtl_msg0(err, "localizedDescription");
            fprintf(stderr, "metal_compute: PSO error: %s\n", mtl_utf8(desc));
        }
        p_objc_autoreleasePoolPop(pool);
        return -5;
    }
    p_objc_autoreleasePoolPop(pool);

    if (g_mtl_pso_cnt < MTL_MAX_PSO_CACHE) {
        g_mtl_pso_cache[g_mtl_pso_cnt++] = (MtlPsoCacheEntry){ blob.data, blob.len, pso, wx, wy, wz };
    }
    g_mtl_pipes[slot].pso    = pso;
    g_mtl_pipes[slot].wg_x   = wx;
    g_mtl_pipes[slot].wg_y   = wy;
    g_mtl_pipes[slot].wg_z   = wz;
    g_mtl_pipes[slot].n_ro   = (int)n_ro;
    g_mtl_pipes[slot].n_rw   = (int)n_rw;
    g_mtl_pipes[slot].n_bufs = 0;
    g_mtl_pipes[slot].in_use = 1;
    return (int64_t)slot;
}

static inline int64_t goose_vk_pipe_bind(int64_t pipe_id, sl_i64 ro_ids, sl_i64 rw_ids) {
    if (pipe_id < 0 || pipe_id >= MTL_MAX_PIPES || !g_mtl_pipes[pipe_id].in_use) return -1;
    MtlPipeSlot* p = &g_mtl_pipes[pipe_id];
    if (ro_ids.len != p->n_ro || rw_ids.len != p->n_rw) return -2;
    int tot = p->n_ro + p->n_rw;
    if (tot > MTL_MAX_BIND) return -2;
    for (int i = 0; i < p->n_ro; i++) {
        int64_t bid = ro_ids.data[i];
        if (bid < 0 || bid >= MTL_MAX_BUFS || !g_mtl_bufs[bid].in_use) return -3;
        p->bufs[i] = bid;
    }
    for (int i = 0; i < p->n_rw; i++) {
        int64_t bid = rw_ids.data[i];
        if (bid < 0 || bid >= MTL_MAX_BUFS || !g_mtl_bufs[bid].in_use) return -3;
        p->bufs[p->n_ro + i] = bid;
    }
    p->n_bufs = tot;
    return 0;
}

static inline int64_t goose_vk_cmd_select(int64_t slot) {
    if (slot < 0 || slot >= MTL_MAX_CMDS) return -1;
    g_mtl_slot = (int)slot;
    return 0;
}

static inline int64_t goose_vk_cmd_begin(void) {
    g_mtl_cmds[g_mtl_slot].len = 0;
    return 0;
}

static inline int64_t goose_vk_cmd_begin_reusable(void) {
    g_mtl_cmds[g_mtl_slot].len = 0;
    return 0;
}

static inline int mtl_cmd_push(MtlCmdList* cl, MtlCmdOp op) {
    if (cl->len >= cl->cap) {
        int ncap = cl->cap ? cl->cap * 2 : 256;
        MtlCmdOp* nops = (MtlCmdOp*)realloc(cl->ops, (size_t)ncap * sizeof(MtlCmdOp));
        if (!nops) return -1;
        cl->ops = nops;
        cl->cap = ncap;
    }
    cl->ops[cl->len++] = op;
    return 0;
}

static inline int64_t goose_vk_cmd_dispatch(int64_t pipe_id, int64_t gx, int64_t gy, int64_t gz) {
    if (pipe_id < 0 || pipe_id >= MTL_MAX_PIPES || !g_mtl_pipes[pipe_id].in_use) return -1;
    if (gx <= 0 || gy <= 0 || gz <= 0) return -2;
    return mtl_cmd_push(&g_mtl_cmds[g_mtl_slot], (MtlCmdOp){ 0, (int)pipe_id, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz, 0, 0, 0 });
}

static inline int64_t goose_vk_cmd_copy_buffer(int64_t src_id, int64_t src_off, int64_t dst_id, int64_t dst_off, int64_t size_bytes) {
    if (size_bytes <= 0 || src_off < 0 || dst_off < 0) return -1;
    if (src_id < 0 || src_id >= MTL_MAX_BUFS || !g_mtl_bufs[src_id].in_use) return -1;
    if (dst_id < 0 || dst_id >= MTL_MAX_BUFS || !g_mtl_bufs[dst_id].in_use) return -1;
    if ((size_t)(src_off + size_bytes) > g_mtl_bufs[src_id].size) return -1;
    if ((size_t)(dst_off + size_bytes) > g_mtl_bufs[dst_id].size) return -1;
    return mtl_cmd_push(&g_mtl_cmds[g_mtl_slot], (MtlCmdOp){ 2, (int)src_id, (uint32_t)dst_id, 0, 0, src_off, dst_off, size_bytes });
}

static inline void goose_vk_cmd_barrier(void) {
    (void)mtl_cmd_push(&g_mtl_cmds[g_mtl_slot], (MtlCmdOp){ 1, -1, 0, 0, 0, 0, 0, 0 });
}

static inline int64_t goose_vk_cmd_copy_buffer_raw(int64_t src_id, int64_t src_off, int64_t dst_id, int64_t dst_off, int64_t size_bytes) {
    return goose_vk_cmd_copy_buffer(src_id, src_off, dst_id, dst_off, size_bytes);
}

static inline void goose_vk_cmd_transfer_barrier(void) {
    goose_vk_cmd_barrier();
}

static inline int64_t goose_vk_cmd_end(void) {
    return 0;
}

static inline mtl_id mtl_encode_and_commit(const MtlCmdOp* ops, int len) {
    if (!g_mtl_queue) return NULL;
    mtl_id cb = mtl_msg0(g_mtl_queue, "commandBuffer");
    if (!cb) return NULL;
    mtl_id enc = mtl_msg0(cb, "computeCommandEncoder");
    if (!enc) return NULL;
    mtl_sel sel_pso = p_sel_registerName("setComputePipelineState:");
    mtl_sel sel_buf = p_sel_registerName("setBuffer:offset:atIndex:");
    mtl_sel sel_dsp = p_sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:");
    mtl_sel sel_bar = p_sel_registerName("memoryBarrierWithScope:");
    mtl_sel sel_cp  = p_sel_registerName("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:");
    for (int i = 0; i < len; i++) {
        MtlCmdOp op = ops[i];
        if (op.is_barrier == 1) {
            ((void(*)(mtl_id, mtl_sel, unsigned long))p_objc_msgSend)(enc, sel_bar, 1UL);
            continue;
        }
        if (op.is_barrier == 2) {
            mtl_msg0_v(enc, "endEncoding");
            mtl_id blit = mtl_msg0(cb, "blitCommandEncoder");
            if (blit) {
                ((void(*)(mtl_id, mtl_sel, mtl_id, unsigned long, mtl_id, unsigned long, unsigned long))p_objc_msgSend)(
                    blit, sel_cp, g_mtl_bufs[op.pipe_id].buf, (unsigned long)op.src_off,
                    g_mtl_bufs[op.gx].buf, (unsigned long)op.dst_off, (unsigned long)op.copy_sz);
                mtl_msg0_v(blit, "endEncoding");
            }
            enc = mtl_msg0(cb, "computeCommandEncoder");
            if (!enc) return NULL;
            continue;
        }
        MtlPipeSlot* p = &g_mtl_pipes[op.pipe_id];
        ((void(*)(mtl_id, mtl_sel, mtl_id))p_objc_msgSend)(enc, sel_pso, p->pso);
        for (int b = 0; b < p->n_bufs; b++) {
            int64_t bid = p->bufs[b];
            mtl_id mbuf = g_mtl_bufs[bid].buf;
            ((void(*)(mtl_id, mtl_sel, mtl_id, unsigned long, unsigned long))p_objc_msgSend)(
                enc, sel_buf, mbuf, 0UL, (unsigned long)b);
        }
        MTLSize_t tg   = { op.gx, op.gy, op.gz };
        MTLSize_t tptg = { p->wg_x, p->wg_y, p->wg_z };
        ((void(*)(mtl_id, mtl_sel, MTLSize_t, MTLSize_t))p_objc_msgSend)(enc, sel_dsp, tg, tptg);
    }
    mtl_msg0_v(enc, "endEncoding");
    mtl_msg0_v(cb, "commit");
    return cb;
}

static inline double mtl_exec_ops_timed(const MtlCmdOp* ops, int len) {
    if (!g_mtl_queue) return -1.0;
    void* pool = p_objc_autoreleasePoolPush();
    uint64_t t0 = mtl_now_ns();
    mtl_id cb = mtl_encode_and_commit(ops, len);
    if (!cb) { p_objc_autoreleasePoolPop(pool); return -1.0; }
    mtl_msg0_v(cb, "waitUntilCompleted");
    uint64_t dt = mtl_now_ns() - t0;
    mtl_id cb_err = mtl_msg0(cb, "error");
    if (cb_err) {
        mtl_id desc = mtl_msg0(cb_err, "localizedDescription");
        fprintf(stderr, "metal_compute: command buffer error: %s\n", mtl_utf8(desc));
        p_objc_autoreleasePoolPop(pool);
        return -1.0;
    }
    p_objc_autoreleasePoolPop(pool);
    return (double)dt;
}

static inline double goose_vk_cmd_resubmit_timed(void) {
    MtlCmdList* cl = &g_mtl_cmds[g_mtl_slot];
    return mtl_exec_ops_timed(cl->ops, cl->len);
}

static inline double goose_vk_cmd_submit_timed(void) {
    return goose_vk_cmd_resubmit_timed();
}

static inline int64_t goose_vk_cmd_submit_async(void) {
    if (!g_mtl_queue) return -1;
    if (g_mtl_async_cb) {
        mtl_msg0_v(g_mtl_async_cb, "waitUntilCompleted");
        mtl_msg0_v(g_mtl_async_cb, "release");
        g_mtl_async_cb = NULL;
    }
    void* pool = p_objc_autoreleasePoolPush();
    MtlCmdList* cl = &g_mtl_cmds[g_mtl_slot];
    g_mtl_async_t0 = mtl_now_ns();
    mtl_id cb = mtl_encode_and_commit(cl->ops, cl->len);
    if (cb) {
        mtl_msg0(cb, "retain");
        g_mtl_async_cb = cb;
    }
    p_objc_autoreleasePoolPop(pool);
    return cb ? 0 : -1;
}

static inline double goose_vk_cmd_wait(void) {
    if (!g_mtl_async_cb) return 0.0;
    void* pool = p_objc_autoreleasePoolPush();
    mtl_msg0_v(g_mtl_async_cb, "waitUntilCompleted");
    uint64_t dt = mtl_now_ns() - g_mtl_async_t0;
    mtl_id cb_err = mtl_msg0(g_mtl_async_cb, "error");
    mtl_msg0_v(g_mtl_async_cb, "release");
    g_mtl_async_cb = NULL;
    if (cb_err) {
        mtl_id desc = mtl_msg0(cb_err, "localizedDescription");
        fprintf(stderr, "metal_compute: async command buffer error: %s\n", mtl_utf8(desc));
        p_objc_autoreleasePoolPop(pool);
        return -1.0;
    }
    p_objc_autoreleasePoolPop(pool);
    return (double)dt;
}

static inline double goose_vk_dispatch_timed(int64_t pipe_id, int64_t gx, int64_t gy, int64_t gz, int64_t iters) {
    if (pipe_id < 0 || pipe_id >= MTL_MAX_PIPES || !g_mtl_pipes[pipe_id].in_use) return -1.0;
    if (gx <= 0 || gy <= 0 || gz <= 0 || iters <= 0) return -1.0;
    int n_ops = (int)(iters * 2 - 1);
    MtlCmdOp* tmp = (MtlCmdOp*)malloc((size_t)n_ops * sizeof(MtlCmdOp));
    if (!tmp) return -1.0;
    int k = 0;
    for (int64_t i = 0; i < iters; i++) {
        tmp[k++] = (MtlCmdOp){ 0, (int)pipe_id, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz, 0, 0, 0 };
        if (i + 1 < iters) tmp[k++] = (MtlCmdOp){ 1, -1, 0, 0, 0, 0, 0, 0 };
    }
    double dt = mtl_exec_ops_timed(tmp, k);
    free(tmp);
    return dt;
}

static MtlCmdList g_mtl_dma_cmds[2];

static inline int64_t goose_vk_dma_has_queue(void) {
    return 0;
}

static inline int64_t goose_vk_dma_begin(int64_t slot) {
    if (!g_mtl_queue || slot < 0 || slot > 1) return -1;
    (void)goose_vk_cmd_wait();
    g_mtl_dma_cmds[slot].len = 0;
    return 0;
}

static inline int64_t goose_vk_dma_copy(int64_t slot, int64_t src_id, int64_t src_off, int64_t dst_id, int64_t dst_off, int64_t size_bytes) {
    if (!g_mtl_queue || slot < 0 || slot > 1 || size_bytes <= 0 || src_off < 0 || dst_off < 0) return -1;
    if (src_id < 0 || src_id >= MTL_MAX_BUFS || !g_mtl_bufs[src_id].in_use) return -1;
    if (dst_id < 0 || dst_id >= MTL_MAX_BUFS || !g_mtl_bufs[dst_id].in_use) return -1;
    if ((size_t)(src_off + size_bytes) > g_mtl_bufs[src_id].size) return -1;
    if ((size_t)(dst_off + size_bytes) > g_mtl_bufs[dst_id].size) return -1;
    MtlCmdOp op = { 2, (int)src_id, (uint32_t)dst_id, 0, 0, (size_t)src_off, (size_t)dst_off, (size_t)size_bytes };
    return mtl_cmd_push(&g_mtl_dma_cmds[slot], op);
}

static inline int64_t goose_vk_dma_submit_signal(int64_t slot) {
    if (!g_mtl_queue || slot < 0 || slot > 1) return -1;
    if (g_mtl_dma_cmds[slot].len == 0) return 0;
    void* pool = p_objc_autoreleasePoolPush();
    mtl_id cb = mtl_encode_and_commit(g_mtl_dma_cmds[slot].ops, g_mtl_dma_cmds[slot].len);
    p_objc_autoreleasePoolPop(pool);
    return cb ? 0 : -1;
}

static inline int64_t goose_vk_cmd_submit_wait_dma(int64_t slot) {
    (void)slot;
    return goose_vk_cmd_submit_async();
}

static inline void goose_vk_shutdown(void) {
    for (int i = 0; i < 2; i++) {
        if (g_mtl_dma_cmds[i].ops) { free(g_mtl_dma_cmds[i].ops); g_mtl_dma_cmds[i].ops = NULL; }
        g_mtl_dma_cmds[i].len = g_mtl_dma_cmds[i].cap = 0;
    }
    if (g_mtl_async_cb) {
        mtl_msg0_v(g_mtl_async_cb, "waitUntilCompleted");
        mtl_msg0_v(g_mtl_async_cb, "release");
        g_mtl_async_cb = NULL;
    }
    for (int i = 0; i < MTL_MAX_CMDS; i++) {
        if (g_mtl_cmds[i].ops) { free(g_mtl_cmds[i].ops); g_mtl_cmds[i].ops = NULL; }
        g_mtl_cmds[i].len = g_mtl_cmds[i].cap = 0;
    }
    for (int i = 0; i < MTL_MAX_PIPES; i++) {
        g_mtl_pipes[i].pso = NULL;
        g_mtl_pipes[i].in_use = 0;
    }
    for (int c = 0; c < g_mtl_pso_cnt; c++) {
        if (g_mtl_pso_cache[c].pso) mtl_msg0_v(g_mtl_pso_cache[c].pso, "release");
        g_mtl_pso_cache[c].pso = NULL;
    }
    g_mtl_pso_cnt = 0;
    for (int i = 0; i < MTL_MAX_BUFS; i++) {
        if (g_mtl_bufs[i].in_use && g_mtl_bufs[i].buf) {
            mtl_msg0_v(g_mtl_bufs[i].buf, "release");
        }
        g_mtl_bufs[i].in_use = 0;
    }
    if (g_mtl_queue) { mtl_msg0_v(g_mtl_queue, "release"); g_mtl_queue = NULL; }
    if (g_mtl_dev)   { mtl_msg0_v(g_mtl_dev, "release");   g_mtl_dev   = NULL; }
}

#endif // GOOSE_METAL_COMPUTE_H
