# goose-antt Core TODO

Core compiler, verifier, and Vulkan 1.4 GPU runtime backlog.
For verified examples, SOTA benchmarks, and showcase results, see [da-z/goose-antt-examples](https://github.com/da-z/goose-antt-examples).

## Completed

- [x] Goose-to-AnTT frontend, type/model/loop/needs emitters, `antt-core --kernel` verification, `audit`, and `fuzz --strict`.
- [x] Pure-Goose-to-SPIR-V GPU compiler (`src/emit_gpu.goose`) with `gpu_subgroup_add`/`max`, `UVec4`, `gpu_dp4a` (`GL_EXT_integer_dot_product`), `gpu_mem_barrier()`, cooperative matrix (Tensor Core) ops, and AnTT-verified helper inlining.
- [x] Static GPU verifier (`src/gpu_check.goose`) enforcing barrier uniformity, `<= 48 KB` SMEM, invocation limits, static SMEM bounds, and barrier-epoch SMEM RAW/WAR race checking + 18 regression tests in `src/tests.goose`.
- [x] Headless Vulkan 1.4 compute runtime (`gpu/vk_compute.h`, `gpu/vk_compute.goose`) with multi-slot reusable command buffers (`vk_cmd_select`), host-visible coherent buffers (`vk_buf_create_host`), and dedicated transfer command buffer (`g_xfer_cmd`).
- [x] Split examples, benchmarks, renders, and showcase docs into [da-z/goose-antt-examples](https://github.com/da-z/goose-antt-examples).

## Next

- [ ] Add `f32x4` (`Vec4`) vector loads/stores in `src/emit_gpu.goose` for 128-bit FP32 memory coalescing.
- [ ] Support explicit `const` SMEM lookup tables in `src/emit_gpu.goose` without per-thread initialization boilerplate.
- [ ] Extend `src/gpu_check.goose` with inter-workgroup storage-buffer alias warnings.
