# Changelog

All notable changes to Vargfell. Versions follow `v<major>.<minor>.<patch>` tags; pushing a tag
builds and publishes a GitHub Release.

## [0.1.0] - 2026-12-30

First release as Vargfell, a separate app from the author's earlier engine (Glint).

### Added
- New identity: app **Vargfell** (`dev.vargfell.app`, installs next to Glint), frost / slate
  theme, adaptive launcher icon (wolf head over a fell ridge) with an Android 13 themed icon.
- **Default model: dsq163 Qwen4-35B-A3B Uncensored-Abliterated** in the "d16" format
  (q8 routed experts + BF16 dense tensors), residual int8 "x2" activations on by default
  (Home switch; `VARGFELL_ACT_X2=0` disables).
- Model switcher: Vargfell (default) or Muse Glimmer 1.5 30B (downloaded in the app).
- Setup screen explains where to copy a converted model; "check again" rescans.
- "Thinking off" is labelled **weaker, unofficial**; effort chips match each model
  (Qwen4: low / high / xhigh).
- GitHub Actions: APK, Android engine, static arm64 Linux CLI and an x86_64 Linux CLI (for
  converting the model on a PC) on every push; GitHub Release on
  `v*` tags; signed APK with zero setup (CI key cached in Actions) or with your own key from
  secrets. Gradle wrapper 8.11.1 included.
- docs/FORMAT.md (file formats, compatibility decision) and docs/GATE.md (quality gates).

### Changed
- Renamed everything from Glint: crates `vargfell` / `vargfell-core`, binary `vargfell`, JNI
  library `libvargfelljni.so`, Kotlin package `dev.vargfell.app`, environment variables
  `VARGFELL_*`, tune file `vargfell-tune.json`, request field `vargfell_session`.
- Model files use the `.vgf` extension. The on-disk format (magic bytes, header tags) is
  unchanged, so `.glint` files converted earlier open as they are.
- Local server port 8377 → **8378**, so Vargfell and Glint can run at the same time.
- On-device data now lives in per-model folders: `files/vargfell/` and `files/glimmer/`.
