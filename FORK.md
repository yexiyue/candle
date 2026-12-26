# Talechime candle fork

This repository is a fork of [huggingface/candle](https://github.com/huggingface/candle)
used by [yexiyue/talechime](https://github.com/yexiyue/talechime) through a workspace
`[patch.crates-io]` entry.

## Base

- Branch: `talechime-perf-0.11.1`. Pin the same Git revision for
  `candle-core`, `candle-nn`, `candle-transformers` and `candle-metal-kernels`
  in each consuming workspace root. All four retain version 0.11.1.
- Upstream repository: `https://github.com/huggingface/candle`
- Base commit: `59f8e903ca80a32ea7f8514b39748fc979e69e82` (0.11.1 release).
- Active Metal patches from `884b359895a16c8fbd3647789b1f7c7974894708`.
  The disabled dense conv1d experiment is omitted. Historical measurements
  below refer to the 0.11.0 fork.

## Patches

### `candle-metal-kernels`: 32-row GEMM tile for M up to 32

- Upstream: huggingface/candle#3313 (Metal GEMM Dynamic Tile Selection) added
  `select_tile_config` with a `if m < 16 { return TILE_32_32_16_2_2 }` guard.
- Change: raise the guard to `m <= 32`. For `16 <= m <= 32` both `bm = 32` and
  `bm = 64` need a single M tile, so the 64-row tile computed 32..42 padding rows
  for free but for nothing.
- Effect: VoxCPM LocDiT (`m = 22` per CFM step) on Apple M4 Pro, 21.71 -> 18.99
  ms per frame (-12.5%) with bit-identical WAV output. Shapes with `m < 16`
  (LocEnc `m = 5`, BaseLM decode `m = 1`) are unchanged.
- Behaviour-only, no public API change.

Each patch must be listed here with its upstream issue/PR, and should be kept
small enough to upstream. Prefer behaviour-only changes that do not add, remove
or alter public API: Talechime still publishes the candle-consuming crates to
crates.io, where `[patch]` is stripped and downstream builds resolve the
registry release. If a change ever requires new candle API, the affected
Talechime crates must be marked `publish = false` until the change lands
upstream.

### `candle-core` + `candle-metal-kernels`: fused shared-tap single-channel conv1d (Metal)

- Motivation: anti-aliased FIR filters (BigVGAN vocoder) issue conv1d as a
  batch of `(b*c, 1, L)` rows against one `(1, 1, k <= 12)` shared kernel.
  The generic Metal path materializes a k-times-larger im2col buffer and then
  runs `b*c` tiny GEMMs, which is pure overhead for K-tap dot products.
- Change: when `padding == 0`, dtype `F32`, `c_in == c_out == 1`,
  `k <= 64` and both layouts are contiguous, dispatch to a fused
  one-thread-per-output kernel (`conv1d_shared_f32`); every other shape keeps
  the generic path.
- Effect: IndexTTS BigVGAN FIR stages on Apple M4 Pro, offline probe:
  fir_down ~6.6x, fir_up ~4x faster; fixed-input deviation vs the generic
  path <= 9.5e-7. Behaviour-only, no public API change.

### `candle-core` + `candle-metal-kernels`: row-chunk copy for rank-4 transpose(1,2) views (Metal)

- Motivation: contiguous-izing a `transpose(1, 2)` view — dims
  `(b, x1, x2, d)` with strides `(x1*x2*d, d, x1*d, 1)`, the attention
  `(B,T,H,D) <-> (B,H,T,D)` materializations — falls through
  `copy_strided_src` to the element-wise strided gather because
  `strided_blocks()` yields `MultipleBlocks` (the wrap stride between `x1`
  rows breaks uniformity). Measured 11.6 GB/s effective bandwidth on M4 Pro
  (~4% of available) for a 4 MB copy.
- Change: when the stride signature above matches exactly and dtype is F32
  with `d % 4 == 0` and both offsets 16B aligned, dispatch to
  `transpose2_contiguous_f32`: grid `(d/4, rows)`, one thread moves one
  float4 chunk of a contiguous d-row. The kernel reads exactly the offsets
  the checked strides imply, so any matching layout is handled correctly;
  every other shape keeps the existing path. Pure copy, bit-identical by
  construction (unit-tested against the CPU contiguous path).
- Effect: CosyVoice3/IndexTTS attention split + output transposes.
  Behaviour-only, no public API change in `candle-core` (the launcher lives
  in `candle-metal-kernels`, an internal dependency).

### `candle-core` + `candle-metal-kernels`: broadcast fast path for binary ops (Metal)

- Motivation: a binary op with a contiguous lhs and a broadcast rhs —
  `(B,1,D)->(B,T,D)` gating/modulation or `(D,)->(B,T,D)` bias — dispatches
  to the generic strided kernel, which computes a multi-dim div/mod index
  chain per element for the rhs. Measured ~0.9 GB/s effective bandwidth on
  M4 Pro for the CosyVoice3 DiT gate chain.
- Change: when the lhs is contiguous, both are f32 3-D with matching
  broadcast shapes, and the rhs strides are `[s, 0, 1]` / `[0, 0, s]` with
  `s` a multiple of `D` (covers narrow views of modulation tensors), dispatch to `binary_<op>_f32_rbcast`: the rhs index collapses
  to `(i / group_len) * src_stride + i % block_len`, matching the checked
  strides by construction. Every other shape keeps the existing path.
  Elementwise, so bit-identical by construction (unit-tested against the
  CPU broadcast path for both shapes).
- Effect: CosyVoice3 DiT gate broadcasts. Behaviour-only, no public API
  change in `candle-core` (launcher lives in `candle-metal-kernels`).

## Metal verification

On macOS with a Metal device, run:

```sh
cargo test -p candle-core --features metal --lib metal_backend -- --include-ignored --test-threads=1
cargo test -p candle-core --features metal --test matmul_tests -- --test-threads=1
```

The broadcast timing probe has no speed threshold. Recheck end-to-end
performance separately before drawing conclusions about this release.

## Removing the fork

Once the optimizations are upstream or no longer needed, remove the four
Candle overrides from each workspace root and refresh its lockfile.
