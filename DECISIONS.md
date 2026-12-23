# Vein Decisions

> Keep this file short and plain. One bullet per settled decision. Replace or delete old bullets instead of appending history.

- **Language:** Blood (`v0.0.19+`). Pure Blood with zero `unsafe` for engine logic; hot paths enforce `@budget(max_heap_allocs: 0)` and use `@derive(std.SoA)` + `std.simd`.
- **Coordinates & Depth:** Right-handed, `+Y` up, `-Z` forward, infinite Reverse-Z `[0, 1]` (`D32F`, clear `0`, `GREATER`, Hi-Z min reduction).
- **GPU backends:** Metal 3 (Apple Silicon first) and Vulkan 1.3 (NVIDIA/AMD parity), behind one GPU-driven contract: mesh shaders (with compute-culling + indexed-indirect fallback), bindless resources, Hi-Z culling, subgroup-width-agnostic shaders (32/64 lanes), and GPU timestamps. Drivers live in thin per-OS C/Obj-C FFI shims.
- **Shaders:** Single-source Slang compiling to Metal 3 MSL and Vulkan 1.3 SPIR-V.
- **Shared GPU ABI:** Scalar 4-byte-aligned fields only (no `float3`, `bool`, or implicit padding), 16-byte buffer alignment, explicit `column_major` matrices. `InstanceGpu` 48B (TRS + SNORM16 quat), `ClusterHeader` 48B (64 verts / 124 tris shared target), `ClusterGroup` 32B (atomic DAG cut), `ClusterVertex` 24B (FP32 pos + oct SNORM16×2 normal + R8G8B8AO8 tint + Material12:Sub4:Bend8:Flutter8), `VoxelBrickHeader` 32B (4³ sparse occupancy + popcount attribute indirection), `HorizonProxyGpu` 16B (stripped far-horizon proxy).
- **Agent surface:** No scripting VM and no GUI editor. Agents write small Blood modules directly against engine primitives, verified in milliseconds via `blood test` (`Gpu.Sim`), and visually/perf-checked via a headless `vein` CLI (`frame.png`, diagnostic views, `metrics.json`).
- **North Star:** Dense procedural forest beating 130 fps avg / 80 fps dense forest at 1440p (RTX 3080 class, no hardware RT), using clustered LOD meshlets, distance voxels, horizon proxies, and hybrid screen-space + voxel GI.
- **Assets & Materials (Hybrid):** 100% procedural terrain/biomes/scattering + GPU-synthesized 6-layer PBR texture arrays (`albedo_ao` linear modulation + `normal_rh`) AND native glTF 2.0 `.glb` + RFC 1951 DEFLATE PNG import (`pkg/asset`) feeding directly into CLOD meshlets + 4³ voxels.
- **Lighting & Display:** 3-cascade Reverse-Z CSM (20/90/400 m, texel-snapped, 8-tap rotated Poisson PCF) + 6-step screen-space contact shadows, energy-conserving GGX + backlit foliage SSS, Henyey-Greenstein Mie height fog, and Troy Sobotka AgX filmic tonemapping.
- **Build order:** Primitives first — M0–M6 core/HAL/CLOD/voxels/Metal+Vulkan → M7 CSM/2K PBR/AgX/GLB/FFI → M8 sub-pixel hero foliage/GPU groundcover/TAA → M9 voxel GI/physical sky/god rays/bloom.
