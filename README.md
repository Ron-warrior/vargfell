# Vargfell

*Old Norse* **vargr** *(wolf, outlaw)* + **fell** *(wild upland moor).*

An on-device Android LLM app with its own from-scratch Rust inference engine (no llama.cpp),
built for the **Xiaomi Poco F6 (12 GB)** / Redmi Turbo 3 (Snapdragon 8s Gen 3, UFS 4.0).

- **Model: Vargfell** = [`dsq163/Qwen4-35B-A3B-Uncensored-Abliterated`](https://huggingface.co/dsq163/Qwen4-35B-A3B-Uncensored-Abliterated)
  (a 35B-total / 3B-active mixture-of-experts model) in the **"d16" format**: routed experts
  q8, every dense per-layer tensor BF16, residual-int8 **"x2"** activations on by default.
- Everything runs on the phone. The engine listens on `127.0.0.1:8378` only and never goes online.

## Features

- Chat UI in the spirit of a texting thread: saved chats (drawer), live progress card,
  long-press to edit, copy or regenerate, Markdown and code cards, Home panels.
- Reasoning effort chips: **Thinking off / low / high / xhigh** (Qwen4's own effort levels).
- Mixture-of-experts streaming: the resident core (BF16 dense, q8 embeddings / head) stays in
  RAM, routed experts come from UFS through an expert cache, PLE rows are read from the `.ple`
  sidecar on demand. Multi-token prediction (MTP) head for lossless speculative decoding.
- Poco F6 tuning: compute threads pinned to the X4 + A720 cores (the engine runs inside the
  app's own `:engine` process so HyperOS schedules it as top-app), Speed test, HyperOS setup panel (battery, Autostart, Memory extension,
  thermal headroom), keep-screen-on.
- Chat caches are reused across turns and parked on disk when you switch chats.
- **NPU check** (Home → NPU check): tests whether Vargfell can run its own code on the Snapdragon's
  Hexagon NPU (unsigned FastRPC session, HVX kernels, latency, bandwidth, shared memory), with a
  report you can copy. Phase 0 of the NPU backend: see [docs/NPU.md](docs/NPU.md).

## Phone requirements

| | |
|---|---|
| Phone | Xiaomi **Poco F6** / Redmi Turbo 3 (**Snapdragon 8s Gen 3**), arm64, Android 10+ (minSdk 29) |
| RAM | **12 GB** (the engine uses up to ~7–8 GB; close other heavy apps) |
| Storage | **~62 GB free** (`.vgf` 39.9 GB + `.ple` 21.8 GB + tokenizer) |
| Recommended | HyperOS Memory extension **off**, battery **No restrictions**, Autostart **on** (the app's setup panel links to each) |

Other Snapdragon phones with 12 GB+ and fast UFS should work; they are not tuned or tested.

## Install the APK

1. Open the repository's **Actions** tab → the latest green **build** run → download the
   **vargfell-apk** artifact (a zip containing `vargfell-<version>.apk`).
   Or, for tagged versions, download the APK from **Releases**.
2. Copy it to the phone and open it (allow "install unknown apps" for your file manager).
3. Vargfell installs next to Glint: it has its own app id (`dev.vargfell.app`), data folder
   and port.

Builds from the same repository are signed with the same key (see *Signing*), so a new APK
installs over the old one and keeps your chats and model files.

## Get the Vargfell model onto the phone

The phone can't convert the model (that needs the 70 GB BF16 checkpoint and a lot of RAM),
so convert once on a Linux PC or WSL (8 GB RAM was enough here, with ~135 GB free disk for
the download plus the output), then copy the result.

```bash
# 1. the engine for your computer: download the vargfell-linux-x86_64 artifact from Actions
#    (vargfell-linux-arm64-static on an arm64 box), chmod +x it, or build it yourself:
cargo build --release -p vargfell          # binary: target/release/vargfell

# 2. the dsq163 BF16 checkpoint (~70 GB)
huggingface-cli download dsq163/Qwen4-35B-A3B-Uncensored-Abliterated --local-dir qwen4-dsq163

# 3. convert: PLE n-gram table (q8) first, then the model in the d16 format
mkdir -p out
vargfell qwen4-convert-ple qwen4-dsq163 out/vargfell.ple --ple q8
vargfell qwen4-convert qwen4-dsq163 out/vargfell-dsq163-d16.vgf \
    --experts q8 --set _proj=bf16 --set input_mix_weight=bf16 \
    --ple-file out/vargfell.ple
```

`out/` now holds `vargfell-dsq163-d16.vgf` (39.9 GB), `vargfell.ple` (21.8 GB),
`tiktoken.model` and `tokenizer_config.json`. The `.vgf` header names its `.ple` file, so keep
the pair together and don't rename the `.ple`.

Copy the **contents of `out/`** into the app's `vargfell` folder, then tap
**"I've copied it: check again"** on the setup screen:

```bash
adb shell mkdir -p /sdcard/Android/data/dev.vargfell.app/files/vargfell
adb push out/. /sdcard/Android/data/dev.vargfell.app/files/vargfell/
```

(Open the app once first so Android creates its data folder. A USB 3 cable and a file
manager work too.)

**Already converted with Glint?** Copy your existing `qwen4-dsq163.glint` + `qwen4-dsq163.ple`
+ `tiktoken.model` folder as-is: Vargfell reads `.glint` files unchanged (same on-disk format,
see [docs/FORMAT.md](docs/FORMAT.md)). Renaming `.glint` to `.vgf` is optional.

## Quality gates and status

Every format is measured against the dsq163 **BF16** model with fp32 activations on 2,202
evaluation tokens (reference perplexity 2.6372). Full history: [docs/GATE.md](docs/GATE.md).

- **Gate B** (routing replayed from the reference): mean KL ≤ 0.003 and top-1 agreement ≥ 99.0%.
- **Gate A** (free routing): KL ≤ 1.25 × the act16 floor (0.01621 → limit 0.02026) and
  top-1 ≥ floor − 1.0 pp (96.91% → 95.91%).

| Format | Size (.vgf + .ple) | Gate B | Gate A | Status |
|---|---|---|---|---|
| **d16** (q8 experts + BF16 dense), simulation | 61.6 GB | KL 0.00012, top-1 99.64% **PASS** | KL 0.01472, top-1 97.14% **PASS** | default format |
| d16, Rust engine with x2 activations | 61.6 GB | pending | pending | not measured yet |
| q8 (dense q8 too), Rust engine with x2 | 59.9 GB | KL 0.000517, top-1 99.41% PASS | sim: KL 0.02037 FAIL by 0.5% | superseded by d16 |
| q8, Rust engine with plain int8 activations | 59.9 GB | top-1 98.73% FAIL | | why x2 is on by default |
| q6s experts | 51.7 GB | top-1 98.68% FAIL | KL 0.0260 FAIL | rejected |

The x2 run of the q8 format matched its simulation to three digits, so the d16 simulation is
expected to carry over; the d16 Rust gate is the remaining check. `VARGFELL_ACT_X2=0` (or the
switch on Home) turns x2 off.

**Speed** on the phone has not been measured for Vargfell yet; it is storage-bound (routed
experts stream from UFS). Use Home → Speed test and share the report.

## Signing

Zero setup: when the repository has no signing secrets, CI generates a signing key on the first
run and keeps it in the Actions cache, so later builds have the same signature and update in
place. That cache entry is dropped after 7 days without a build; the next build then makes a
new key, and Android asks you to uninstall the old APK first (chats and models are deleted with
it, so back up the `vargfell` folder or re-push it).

For a permanent key, add these repository secrets (Settings → Secrets and variables → Actions):

| Secret | Value |
|---|---|
| `VARGFELL_KEYSTORE_BASE64` | `base64 -w0 release.jks` |
| `VARGFELL_KEYSTORE_PASSWORD` | keystore password |
| `VARGFELL_KEY_ALIAS` | key alias |
| `VARGFELL_KEY_PASSWORD` | key password (optional, defaults to the keystore password) |

Create one with:
`keytool -genkeypair -keystore release.jks -alias vargfell -keyalg RSA -keysize 3072 -validity 10000`

## Build

GitHub Actions ([.github/workflows/build.yml](.github/workflows/build.yml)) runs on every push,
pull request, manual run and `v*` tag. It needs no secrets or settings:

- **vargfell-apk**: the signed, installable APK.
- **vargfell-android-arm64**: the engine for Android (`vargfell-android-arm64`, also runs under
  Termux / `adb shell`) and `libvargfelljni.so`.
- **vargfell-linux-arm64-static**: static musl CLI for any arm64 Linux (best effort).
- **vargfell-linux-x86_64**: CLI for a Linux PC / WSL, for converting the model (best effort).
- **vargfell-npu-skel**: `libvargfell_skel.so`, Vargfell's own Hexagon v73 DSP library (built with
  apt clang/lld, no Qualcomm SDK; unit-tested under `qemu-hexagon -cpu v73`). It is also inside the
  APK as `assets/npu/libvargfell_skel.so`.
- Pushing a tag such as `v0.1.0` also publishes these files as a GitHub Release.

Locally:

```bash
cargo build --release -p vargfell                       # host CLI
# Android engine (NDK r27c): point cargo at the NDK's clang, as CI does
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang
cargo build --release --target aarch64-linux-android -p vargfell
cp target/aarch64-linux-android/release/libvargfelljni.so android/app/src/main/jniLibs/arm64-v8a/
sh npu/build.sh build/npu                               # DSP library + qemu-hexagon tests (apt: clang lld qemu-user)
mkdir -p android/app/src/main/assets/npu && cp build/npu/libvargfell_skel.so android/app/src/main/assets/npu/
cd android && ./gradlew assembleRelease
```

CLI:

```
vargfell chat  out/vargfell-dsq163-d16.vgf --effort high
vargfell serve out/vargfell-dsq163-d16.vgf --port 8378     # OpenAI-compatible /v1/chat/completions (SSE)
vargfell qwen4-eval <model.vgf> <tokens.json> --ref <ref_lp dir> [--routes DIR]   # quality gate
vargfell npu-check --skel-dir DIR [--big-mem]               # Hexagon NPU probe (adb shell), see docs/NPU.md
```

## Layout

- `crates/vargfell-core`: the engine. `qwen4/` (Qwen4-35B-A3B: convert, quant kernels incl.
  x2 activations, store, model, MTP, chat template, tiktoken tokenizer), `zfile.rs` (lossless
  vgfz container), shared helpers (`chat.rs`, `engine.rs`, `sampler.rs`, `pool.rs`, `num.rs`,
  `mmap.rs`, `safetensors.rs`), `cpu.rs`, `diag.rs`, `npu.rs` (Hexagon FastRPC host side + NPU check).
- `npu/`: Vargfell's Hexagon cDSP library (HVX kernels, FastRPC entry point) and its qemu-hexagon tests.
- `crates/vargfell`: CLI, OpenAI-compatible server, and the JNI library the app loads.
- `android/`: Kotlin / Jetpack Compose app.
- `tools/`: Python reference implementations used to validate the engine (NumPy / PyTorch).
- `docs/`: [FORMAT.md](docs/FORMAT.md) (file formats), [GATE.md](docs/GATE.md) (quality gates),
  [NPU.md](docs/NPU.md) (Hexagon NPU plan and the NPU check).

## Not yet

Image and video input (the model's vision encoder). On-phone speed numbers for Vargfell. NPU
compute (the NPU check is phase 0; HVX kernels in the engine are phase 1, HMX phase 3).

## License and credits

Code: Apache-2.0 ([LICENSE](LICENSE)). Model credits and licenses: [NOTICE](NOTICE). The model
weights are not part of this repository. dsq163's model is an abliterated ("uncensored")
derivative: it will follow requests the original refuses, and you are responsible for what
you generate with it.
