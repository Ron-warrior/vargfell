# Vargfell file formats

All integers little-endian. Every file starts with an 8-byte magic, a u64 header length and a
JSON header; tensor data follows at 64-byte alignment, grouped in 64 KiB-aligned regions so a
whole region (one decoder layer, one layer's routed experts) can be read in one pass.

| File | Extension | Magic (bytes 0-7) | Header `format` | Holds |
|---|---|---|---|---|
| vgf/1 | `.vgf` | `GLINT001` | `glint/1` | Muse Glimmer 1.5 30B: Meta's QAT INT4 codes re-laid out per layer |
| vgf/2 | `.vgf` | `GLINT002` | `glint/2` | Qwen4-35B-A3B (stock or dsq163): mixed-precision tensors, MTP head |
| PLE sidecar | `.ple` | `GLINTPLE` | `glint-ple/1` | Qwen4 per-layer n-gram embedding table (21.8 GB at q8) |
| vgfz/1 | any | `GLINTZ01` | `glintz/1` | lossless rANS container for a `.vgf` or `.ple`, decoded on read |

## Compatibility decision: on-disk tags unchanged

Vargfell started from the author's earlier engine, Glint, whose files use the extension
`.glint` and the magics above. Vargfell **keeps the on-disk magic bytes and header `format`
tags byte-for-byte** and changes only the file extension (`.glint` → `.vgf`) and every name in
the code and the app.

Why this is the least risky option:

- Files already converted (the d16 conversion took 41 minutes on a 2-core machine, plus the
  70 GB download) open in Vargfell with no re-conversion and no migration code.
- There is exactly one reader path and one writer path, so a Vargfell-written file and a
  Glint-written file are the same format; nothing can drift between a "new" and an "old" magic.
- The engine never looks at the extension: it identifies a file by its magic (`GLINT002` →
  Qwen4, otherwise Glimmer). The app accepts `*.vgf` and `*.glint` in its `vargfell` folder,
  preferring `.vgf`.
- The `.ple` extension stays, because a vgf/2 header names its sidecar file
  (`tensors["ple.table"].file`); renaming the sidecar would break that link.

The remaining `GLINT…` / `glint…` strings in the source are exactly these on-disk tags
(`crates/vargfell-core/src/format.rs`, `qwen4/convert.rs`, `zfile.rs`, `tools/qwen4_ref.py`)
and the app's `.glint` compatibility filter. Changing them would need a dual-magic reader and
is not planned.

## vgf/2 (Qwen4-35B-A3B)

`magic "GLINT002" | u64 n | JSON[n] | regions...`

The JSON holds the HF `config`, `quant` (formats used), `regions` (`core`, `L{i}.experts`,
`MTP.experts`, optionally `ple`) and `tensors`: for each tensor `dtype`, `shape`, `off`, `len`,
optional `stride` (routed experts: bytes per expert) and optional `file` (tensor lives in a
sidecar next to the model).

Weight types (`crates/vargfell-core/src/qwen4/quant.rs`), blocks of 32 weights:

| dtype | bits/weight | block layout |
|---|---|---|
| `q8` | 8.5 | `[f16 d][32 x i8]`, w = d·q (absmax scale) |
| `q6s` | 6.5 | `[f16 d][16 B low nibbles][8 B high 2-bit pairs]`, w = d·(q−32) |
| `q5a` | 6.0 | `[f16 d][f16 m][16 B nibbles][u32 high bits]` |
| `q4a` / `q4s` | 5.0 / 4.5 | asymmetric / symmetric 4-bit |
| `bf16` | 16 | plain |
| `f32` | 32 | norms, small gates |

### The Vargfell "d16" recipe

- Routed experts (all 40 layers + MTP): `q8`.
- Dense per-layer tensors whose names contain `_proj` (DeltaNet / attention / indexer / shared
  expert / PLE projections) or `input_mix_weight` (hyper-connections): `bf16`
  (`--set _proj=bf16 --set input_mix_weight=bf16`).
- Embeddings and LM head: `q8`. Router, gates, norms, DeltaNet gates: `bf16` / `f32`.
- PLE table: `q8` in the `.ple` sidecar.
- Result for dsq163: `.vgf` 39,884,816,384 B + `.ple` 21.76 GB. Converter totals: q8 54.52 G
  parameters (57.93 GB including the PLE table), bf16 1.85 G parameters (3.70 GB).

### Activations ("x2")

Matmuls quantise activations per 32 values to int8. With x2 (default, `VARGFELL_ACT_X2=0` to
disable) the rounding residual is quantised again and added as a second int8 pass, which brought
the Rust engine's gate result to the f32-activation simulation (q8 plan: KL 0.000517 / 99.41%
top-1 vs 0.00179 / 98.73% with single int8). See GATE.md.

## vgfz/1 (lossless container)

`magic "GLINTZ01" | u64 trailer offset | chunk payloads | trailer: u64 json length | json | u64 chunk ends[]`

q8 segments are entropy-coded with static interleaved rANS (8 states, 12-bit probabilities,
three frequency tables: scale low byte, scale high byte, int8 value); everything else is stored
raw. Chunks decode independently and bit-exactly. Ratio on the dsq163 q8 files: 1.0655x. Useful
for archiving and downloads; decoding routed experts at runtime costs more than the 6.8% of
flash reads it saves, so keep the runtime `.vgf` plain. CLI: `vargfell zpack | zverify | zcat`.
