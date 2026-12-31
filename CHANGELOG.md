# Changelog

All notable changes to Vargfell. Versions follow `v<major>.<minor>.<patch>` tags; pushing a tag
builds and publishes a GitHub Release.

## [Unreleased]

### Added
- **NPU check** (phase 0 of the Hexagon NPU backend, [docs/NPU.md](docs/NPU.md)): a screen in the app
  (Home → NPU check, also on the setup screen) that opens an unsigned FastRPC session on the
  compute DSP and runs Vargfell's own HVX code. It reports DSP capabilities (HVX, VTCM, HMX), VTCM
  query/acquire, FastRPC round-trip latency (1,000 calls), the q8 × x2 dot kernel against the CPU
  reference (bit-exact, golden checksum), INT8 and FP16 (qf16) HVX ops, DSP read bandwidth (default
  and turbo votes) and rpcmem/dma-buf buffers of 256 MB to 3.75 GB mapped by the DSP. Each result
  shows its numbers and hex error codes, and **Copy report** copies the plain-text report. It runs in
  a separate `:npu` process, so a failure cannot crash the app.
- `npu/`: the DSP library `libvargfell_skel.so` (Hexagon v73, HVX-128B), built with upstream
  clang/lld with no Qualcomm SDK and no Qualcomm files. Optional DSP runtime symbols are weak imports.
- `crates/vargfell-core/src/npu.rs`: FastRPC host side (dlopen of the phone's `libcdsprpc.so`,
  unsigned-PD session, rpcmem buffers, `fastrpc_mmap`, capability queries) and the check.
  CLI: `vargfell npu-check --skel-dir DIR [--big-mem]`.
- Manifest: `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`.
- CI: new `npu` job (apt clang, lld, qemu-user; no secrets) builds the DSP library, runs its unit
  tests under `qemu-hexagon -cpu v73`, and the APK job packs the library into
  `assets/npu/`.

## [0.1.0] - 2026-12-30

First release as Vargfell, a separate app from the author's earlier engine (Glint).

### Added
- New identity: app **Vargfell** (`dev.vargfell.app`, installs next to Glint), frost / slate
  theme, adaptive launcher icon (wolf head over a fell ridge) with an Android 13 themed icon.
- **Model: dsq163 Qwen4-35B-A3B Uncensored-Abliterated** in the "d16" format
  (q8 routed experts + BF16 dense tensors), residual int8 "x2" activations on by default
  (Home switch; `VARGFELL_ACT_X2=0` disables).
- Setup screen explains where to copy a converted model; "check again" rescans.
- Effort chips match Qwen4's levels: Thinking off / low / high / xhigh.
- GitHub Actions: APK, Android engine, static arm64 Linux CLI and an x86_64 Linux CLI (for
  converting the model on a PC) on every push; GitHub Release on
  `v*` tags; signed APK with zero setup (CI key cached in Actions) or with your own key from
  secrets. Gradle wrapper 8.11.1 included.
- docs/FORMAT.md (file formats, compatibility decision) and docs/GATE.md (quality gates).

### Changed
- Renamed everything from Glint: crates `vargfell` / `vargfell-core`, binary `vargfell`, JNI
  library `libvargfelljni.so`, Kotlin package `dev.vargfell.app`, environment variables
  `VARGFELL_*`, request field `vargfell_session`.
- Model files use the `.vgf` extension. The on-disk format (magic bytes, header tags) is
  unchanged, so `.glint` files converted earlier open as they are.
- Local server port 8377 → **8378**, so Vargfell and Glint can run at the same time.
- On-device model files live in `files/vargfell/`.

### Removed
- Muse Glimmer 1.5 30B support (it stays in Glint, a separate project): its engine path
  (INT4 kernels, layer streaming store, vgf/1 format and converter, fetchplan), the DFlash-2
  drafter, the n-gram drafter, the OpenCL GPU offload and the flash / thread tuner that only
  served it, the in-app download, the model switcher and the Glimmer-only effort chip
  (`medium`). Vargfell runs only dsq163's Qwen4-35B-A3B; speculation uses Qwen4's own MTP head.
