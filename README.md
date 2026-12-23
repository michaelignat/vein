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
```

## Layout

- `pkg/core` — zero-alloc CPU primitives (handles, pools, byte arena, SIMD8 math/culling, GPU-aligned 48B/32B ABI, SoA store, 32B-node Morton BVH, hashes, fixed clock, JSON telemetry)
- `pkg/gpu` — GPU-driven HAL types, frame render graph + barrier planner, deterministic `GpuSim`
- `pkg/geom` — 64v/124t meshlet builder, crack-free CLOD DAG simplifier, 4³ sparse foliage voxelizer, procedural terrain & forest generator
- `shaders` — single-source Slang (Hi-Z min-reduce, 2-pass cluster culling, meshlet visibility, sparse voxel raymarch, visibility shading) compiling to both Metal 3 MSL and Vulkan 1.3 SPIR-V with automated ABI reflection checks
- `native/gpu` — C23 ABI header (`_Static_assert` verified) + thin Vulkan 1.3 and Metal 3 driver shims
- `cli` — headless `vein` runner emitting JSON metrics
- `DECISIONS.md` — short list of settled architecture choices
