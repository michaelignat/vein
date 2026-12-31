# Vein

A fast, agent-native game engine written in [Blood](https://blood-lang.org/).

Built from base primitives up for extreme frame rates and fast agent iteration—not as a human GUI editor.

## Goal

Render a dense procedural forest faster than [Toni Macaroni's showcase](https://www.youtube.com/watch?v=uR5EvBWxN14) (130 fps avg / 80 fps dense forest at 1440p on RTX 3080, no hardware ray tracing), running natively on **Apple Silicon (Metal 3)** and **NVIDIA/AMD (Vulkan 1.3)**.

## Quickstart

Requires [Blood](https://github.com/anomalyco/blood) (`v0.0.19`) and `nix develop` (provides Clang 21, Slang, and Vulkan headers/loader on Linux and macOS).

```sh
blood check
blood lint
blood test
blood bench
./shaders/check-shaders.sh
./shaders/compile-shaders.sh build/shaders
./native/gpu/check-native.sh
blood build --opt 3 cli.main -o ./vein
./vein gpu-info
./vein view --preset clearing --mood golden --width 1280 --height 720
./vein render-gpu /tmp/vein-gpu-forest.png --preset clearing --mood overcast --width 1920 --height 1080
./vein bench-gpu --preset dense --width 2560 --height 1440 --frames 20
./vein sim-forest
./vein bake-forest
./vein sim-frame
./vein agent-scene
./vein bench-parallel 1m
./vein export-glb douglas-fir /tmp/vein-fir.glb
./vein import-glb /tmp/vein-fir.glb /tmp/vein-fir.png
./vein preview-assets /tmp/vein-assets.png
./vein preview-flora /tmp/vein-flora.png
./vein preview-forest /tmp/vein-forest.png --mood golden
./vein preview-pbr /tmp/vein-pbr.png --size 128
./vein write-test-png /tmp/vein.png
```

## Layout

- `pkg/core` — zero-alloc CPU primitives (handles, pools, byte arena, SIMD8 math & multi-core `PoolTasks` culling, GPU-aligned 48B/32B/24B ABI, SoA store, 32B-node Morton BVH, hashes, zero-dep PNG encoder, fixed clock, JSON telemetry)
- `pkg/gpu` — GPU-driven HAL types, zero-alloc multi-reader barrier frame render graph (including 10-pass M9 photoreal graph), deterministic `GpuSim`
- `pkg/gpu_native` — Blood `@repr(C)` FFI bridge + zero-`unsafe` GPU forest packer (`clearing`/`dense`/`aerial`) linking `native/gpu/vein_metal.m` (macOS Metal 3 headless + live `CAMetalLayer` fly-cam viewport) and `native/gpu/vein_vulkan.c` (Linux Vulkan 1.3 via lazy `dlopen`)
- `pkg/geom` — 64v/124t meshlet builder, material-preserving CLOD DAG simplifier, multi-color 4³ sparse voxelizer, SIMD8 biome terrain with analytic alpine creek, bitwise-stitched 1.84 km 3-ridge Cascade/Olympic alpine mountain horizon (`horizon.blood`), PNW botanical assets (28k-tri Hero Douglas Fir, 26k-tri Hero Blue Spruce, Western Red Cedar, riparian Red Alder, Salal shrubs, wet mossy river boulders, Golden Chanterelles, mossy stumps, nurse logs, and 5 single-cluster micro-groundcover species), and shadow-mapped RGSS-AA software previewer with physical sky, canopy bounce GI, volumetric god rays, alpine aerial perspective, crevice moss/wetness, Karis bloom, lens vignette, and AgX
- `pkg/asset` — zero-`unsafe` glTF 2.0 `.glb` importer/exporter, 4K-capable RFC 1951 DEFLATE RGBA8/RGB8 PNG decoder, and 6-layer external photogrammetry PBR pack loader (`--pbr-dir`) + CPU swatch synthesizer
- `pkg/agent` — zero-alloc flat skeletal rig + biped crowd skinning, zero-alloc world queries (`WorldCollider`, analytical BVH raycast, substepped sliding capsule collision, 2-bone sloped-terrain biped foot-IK, deterministic wind field), 16B `HorizonProxyGpu` + 3-tier distance classifier, deterministic weather & forest scene builder
- `shaders` — 16 single-source Slang entrypoints (Hi-Z min-reduce, 409k-candidate wave-compacted GPU groundcover scatter, wave-compacted cluster culling, GPU-synthesized 6-layer PBR texture arrays, 3-cascade Reverse-Z CSM meshlets, wind-animated visibility meshlets, 4³ voxel raymarch, 2-cascade 64³ Voxel Radiance Clipmap GI + 3-cone IGN VCT, physical Rayleigh/Mie/Ozone sky + 160×90×64 froxel volumetric god rays, linear `RGBA16F` visibility shading with 4-tap Vogel CSM + 3-step contact shadows + slope-gated wetness/crevice moss + wind-aware `RG16F` motion vectors, 4-mip Karis Dual-Kawase bloom with zero-pass 256-sample auto-exposure, and 5-tap Catmull-Rom YCoCg TAA + lens vignette + AgX resolve) compiling to both Metal 3 MSL and Vulkan 1.3 SPIR-V with automated ABI + slot reflection checks
- `native/gpu` — C23 ABI header (`_Static_assert` verified, 96B 10-pass timings, 368B `VeinViewerConfig`, custom PBR upload) + shared CSM/fly-cam/uniform/upload-validation helpers + Vulkan 1.3 headless and Metal 3 headless + live AppKit/`CAMetalLayer` fly-cam viewport backends
- `cli` — `vein` runner for live macOS fly-cam viewport (`view` with `WASD/QE`+drag, `1–6` debug views, `T` cycle mood, `P` pause/resume wind & water, `V` toggle VSync), headless GPU renders (`render-gpu --mood golden|overcast|noon|dusk`), 1440p GPU benchmarks (`bench-gpu`), JSON metrics, and software PNG previews
- `DECISIONS.md` — short list of settled architecture choices
