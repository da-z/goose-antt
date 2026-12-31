// Goose headless Vulkan 1.4 compute wrapper (audited FFI boundary).
//
// Lets Goose programs dispatch `embed_shader("comp", ...)` SPIR-V compute
// shaders directly on any Vulkan-capable GPU (AMD, NVIDIA, Intel) with zero windows/UI.

extern fn vk_init() -> i64 = "goose_vk_init";
extern fn vk_print_device() = "goose_vk_print_device";
extern fn vk_buf_create(size_bytes: i64) -> i64 = "goose_vk_buf_create";
extern fn vk_buf_create_host(size_bytes: i64) -> i64 = "goose_vk_buf_create_host";
extern fn vk_upload_f32(id: i64, data: const f32[:]) -> i64 = "goose_vk_upload_f32";
extern fn vk_upload_f32_at(id: i64, off_bytes: i64, data: const f32[:]) -> i64 = "goose_vk_upload_f32_at";
extern fn vk_download_f32(id: i64, data: f32[:]) -> i64 = "goose_vk_download_f32";
extern fn vk_download_f32_at(id: i64, off_bytes: i64, data: f32[:]) -> i64 = "goose_vk_download_f32_at";
extern fn vk_upload_u32(id: i64, data: const u32[:]) -> i64 = "goose_vk_upload_u32";
extern fn vk_upload_u32_at(id: i64, off_bytes: i64, data: const u32[:]) -> i64 = "goose_vk_upload_u32_at";
extern fn vk_download_u32(id: i64, data: u32[:]) -> i64 = "goose_vk_download_u32";
extern fn vk_download_u32_at(id: i64, off_bytes: i64, data: u32[:]) -> i64 = "goose_vk_download_u32_at";
extern fn vk_pipe_create(blob: const u8[:], n_ro: i64, n_rw: i64) -> i64 = "goose_vk_pipe_create";
extern fn vk_pipe_bind(pipe_id: i64, ro_ids: const i64[:], rw_ids: const i64[:]) -> i64 = "goose_vk_pipe_bind";
extern fn vk_dispatch_timed(pipe_id: i64, gx: i64, gy: i64, gz: i64, iters: i64) -> f64 = "goose_vk_dispatch_timed";
extern fn vk_cmd_select(slot: i64) -> i64 = "goose_vk_cmd_select";
extern fn vk_cmd_begin() -> i64 = "goose_vk_cmd_begin";
extern fn vk_cmd_begin_reusable() -> i64 = "goose_vk_cmd_begin_reusable";
extern fn vk_cmd_dispatch(pipe_id: i64, gx: i64, gy: i64, gz: i64) -> i64 = "goose_vk_cmd_dispatch";
extern fn vk_cmd_copy_buffer(src_id: i64, src_off: i64, dst_id: i64, dst_off: i64, size_bytes: i64) -> i64 = "goose_vk_cmd_copy_buffer";
extern fn vk_cmd_copy_buffer_raw(src_id: i64, src_off: i64, dst_id: i64, dst_off: i64, size_bytes: i64) -> i64 = "goose_vk_cmd_copy_buffer_raw";
extern fn vk_cmd_transfer_barrier() = "goose_vk_cmd_transfer_barrier";
extern fn vk_cmd_barrier() = "goose_vk_cmd_barrier";
extern fn vk_cmd_end() -> i64 = "goose_vk_cmd_end";
extern fn vk_cmd_resubmit_timed() -> f64 = "goose_vk_cmd_resubmit_timed";
extern fn vk_cmd_submit_timed() -> f64 = "goose_vk_cmd_submit_timed";
extern fn vk_cmd_submit_async() -> i64 = "goose_vk_cmd_submit_async";
extern fn vk_cmd_wait() -> f64 = "goose_vk_cmd_wait";
extern fn vk_dma_has_queue() -> i64 = "goose_vk_dma_has_queue";
extern fn vk_dma_begin(slot: i64) -> i64 = "goose_vk_dma_begin";
extern fn vk_dma_copy(slot: i64, src_id: i64, src_off: i64, dst_id: i64, dst_off: i64, size_bytes: i64) -> i64 = "goose_vk_dma_copy";
extern fn vk_dma_submit_signal(slot: i64) -> i64 = "goose_vk_dma_submit_signal";
extern fn vk_cmd_submit_wait_dma(slot: i64) -> i64 = "goose_vk_cmd_submit_wait_dma";
extern fn vk_shutdown() = "goose_vk_shutdown";
