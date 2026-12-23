# Vein

A fast, agent-native game engine written in [Blood](https://blood-lang.org/).

Built from base primitives up for extreme frame rates and fast agent iteration—not as a human GUI editor.

## Goal

Render a dense procedural forest faster than [Toni Macaroni's showcase](https://www.youtube.com/watch?v=uR5EvBWxN14) (130 fps avg / 80 fps dense forest at 1440p on RTX 3080, no hardware ray tracing), running natively on **Apple Silicon (Metal 3)** and **NVIDIA/AMD (Vulkan 1.3)**.

## Quickstart

Requires [Blood](https://github.com/anomalyco/blood) (`v0.0.19`) and Clang 16+ (or `nix develop`).

```sh
blood check
blood test
blood bench
blood build --opt 3 cli.main -o ./vein
./vein sim-forest
```

## Layout

- `pkg/core` — zero-alloc CPU primitives (handles, pools, byte arena, SIMD8 math/culling, GPU-aligned 48B/32B layouts, SoA world store, 32B-node Morton BVH, fixed clock, JSON telemetry)
- `cli` — headless `vein` runner, profiler, and viewport
- `DECISIONS.md` — short list of settled architecture choices
