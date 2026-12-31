# Changelog

All notable changes to Vargfell. Versions follow `v<major>.<minor>.<patch>` tags; pushing a tag
builds and publishes a GitHub Release.

## [0.2.0] - 2026-12-31

### Changed
- **NPU check, report v2** (DSP protocol 2): answers whether NPU decode can beat the CPU.
  - DSP read bandwidth on the FastRPC thread and on 1-4 worker threads (`qurt_thread_create`, one HVX
    context each) under four power settings (default, turbo, max, burst), plus `l2fetch` prefetch.
  - FastRPC round trip again after the power votes, and a **persistent doorbell**: a long-running DSP call
    polls a shared rpcmem word, the host spins on the echo (10,000 trips, min / median / p99), with and
    without cache maintenance. The DSP server always exits (stop word, idle timeout, max time).
  - VTCM: acquires what is available (4 MB on the F6) instead of 8 MB; six acquire strategies probed; a
    staging benchmark (DDR vs VTCM-resident vs HVX copy + compute).
  - **Expert matvec benchmark**: one Qwen4 expert (gate_up 1024 × 2048 + down 2048 × 512, q8 × x2) at
    T = 1 and T = 3 tokens over a 1 GB pool of random experts, on 1-4 DSP threads (new HVX kernel
    `vgf_mv_x2`, checked against the CPU kernel first) and on 1/2/4/all big CPU cores with the engine's own
    NEON kernel, with a VERDICT line (µs per expert, GB/s, ms/token cap).
  - Fixed: a failed VTCM acquire was shown as PASS; the FP16 (qf16) test now uses the two-rounding bound
    and reports INFO instead of FAIL when the hardware rounds differently (FP16 is not on the decode path);
    the turbo power request is written with the correct `HAP_power_request_t` byte offsets.
  - Big-memory tests need only buffer + 0.75 GB free (was 1.5 GB) and include 1.5 GB.
  - If the DSP process crashes during a step, the check opens a new session and continues.
- `npu/build.sh` also runs the threaded / mapped / doorbell / VTCM / expert paths under qemu-hexagon against a
  simulated DSP runtime (`npu/test_rt.h`, Linux threads standing in for qurt threads). CI fails on any
  `RESULT FAIL`.
- Build fix: `npu/test_kernels.c` avoids float division (the freestanding test binaries have no
  `__hexagon_divsf3` libcall), so `npu/build.sh` builds with CI's clang 18.1.3.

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
