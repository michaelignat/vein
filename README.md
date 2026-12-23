# Vein

A fast, agent-native game engine written in [Blood](https://blood-lang.org/).

Built from base primitives up for extreme frame rates and fast agent iteration—not as a human GUI editor.

## Goal

Render a dense procedural forest faster than [Toni Macaroni's showcase](https://www.youtube.com/watch?v=uR5EvBWxN14) (130 fps avg / 80 fps dense forest at 1440p on RTX 3080, no hardware ray tracing), running natively on **Apple Silicon (Metal 3)** and **NVIDIA/AMD (Vulkan 1.3)**.

## Quickstart

Requires [Blood](https://github.com/anomalyco/blood) (`v0.0.19`) and Clang 16+ / Slang (or `nix develop`).

```sh
blood check
blood lint
blood test
blood bench
./shaders/check-shaders.sh
./native/gpu/check-native.sh
blood build --opt 3 cli.main -o ./vein
./vein sim-forest
./vein bake-forest
./vein sim-frame
./vein agent-scene
./vein bench-parallel 1m
./vein preview-assets /tmp/vein-assets.png
./vein preview-forest /tmp/vein-forest.png
./vein write-test-png /tmp/vein.png
```

## Layout

- `pkg/core` — zero-alloc CPU primitives (handles, pools, byte arena, SIMD8 math & multi-core `PoolTasks` culling, GPU-aligned 48B/32B/24B ABI, SoA store, 32B-node Morton BVH, hashes, zero-dep PNG encoder, fixed clock, JSON telemetry)
- `pkg/gpu` — GPU-driven HAL types, frame render graph + barrier planner, deterministic `GpuSim`
- `pkg/geom` — 64v/124t meshlet builder, material-preserving CLOD DAG simplifier, multi-color 4³ sparse voxelizer, SIMD8 biome terrain, PNW botanical assets (Douglas Fir, Blue Spruce, Mossy Boulder, Sword Fern, Fallen Log with shelf fungi), and shadow-mapped GGX/Mie software previewer
- `pkg/agent` — zero-alloc flat skeletal rig + biped crowd skinning, 16B `HorizonProxyGpu` + 3-tier distance classifier, deterministic weather & forest scene builder
- `shaders` — single-source Slang (Hi-Z min-reduce, wave-compacted cluster culling, wind-animated meshlet visibility, 4³ voxel raymarch, perspective-correct visibility shading with 6-step Reverse-Z contact shadows + GGX + backlit SSS + Mie height fog + ACES) compiling to both Metal 3 MSL and Vulkan 1.3 SPIR-V with automated ABI + slot reflection checks
- `native/gpu` — C23 ABI header (`_Static_assert` verified) + shared uniform/work-item helpers + headless 4-pass Vulkan 1.3 and Metal 3 backends
- `cli` — headless `vein` runner emitting JSON metrics and PNG previews
- `DECISIONS.md` — short list of settled architecture choices
