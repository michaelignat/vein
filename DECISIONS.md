# Vein Decisions

> Keep this file short and plain. One bullet per settled decision. Replace or delete old bullets instead of appending history.

- **Language:** Blood (`v0.0.19+`). Pure Blood with zero `unsafe` for engine logic; hot paths enforce `@budget(max_heap_allocs: 0)` and use `@derive(std.SoA)` + `std.simd`.
- **GPU backends:** Metal 3 (Apple Silicon first) and Vulkan 1.3 (NVIDIA/AMD parity), behind one GPU-driven contract: mesh shaders, bindless resources, compute indirect draw, Hi-Z culling, and GPU timestamps. Hardware drivers live in minimal per-OS C/Obj-C FFI shims.
- **Shaders:** Single-source Slang compiling to Metal 3 MSL and Vulkan 1.3 SPIR-V.
- **Agent surface:** No scripting VM and no GUI editor. Agents write small Blood modules directly against engine primitives, verified in milliseconds via `blood test` (`Gpu.Sim`), and visually/perf-checked via a headless `vein` CLI (`frame.png`, diagnostic views, `metrics.json`).
- **North Star:** Dense procedural forest beating 130 fps avg / 80 fps dense forest at 1440p (RTX 3080 class, no hardware RT), using clustered LOD meshlets, distance voxels, horizon proxies, and hybrid screen-space + voxel GI.
- **Build order:** Primitives first — M0 toolchain → M1 CPU data/SIMD/spatial → M2 GPU HAL & telemetry → M3 meshlets/culling/voxels/GI → M4 procedural forest.
