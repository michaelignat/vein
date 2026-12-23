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
blood build cli.main -o ./vein
./vein
```

## Layout

- `pkg/core` — zero-alloc CPU primitives (handles, arenas, SoA storage, math, spatial)
- `cli` — headless `vein` runner, profiler, and viewport
- `DECISIONS.md` — short list of settled architecture choices
