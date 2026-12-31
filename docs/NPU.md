# Vargfell on the Hexagon NPU

Status: **phase 0 (NPU check)**. The engine still computes on the CPU. This phase finds out whether the
phone lets Vargfell run its own code on the Snapdragon's compute DSP ("NPU"), and how fast that is. The
code it uses is the base of the real NPU backend.

## Why our own DSP library (not QNN / NNAPI)

The Snapdragon 8s Gen 3 (SM8635) has a **Hexagon v73** compute DSP: scalar cores, **HVX** (128-byte
vector units) and **HMX** (matrix unit), with **4 MB of VTCM** (on-chip scratch memory) on the Poco F6.
Qualcomm's QNN graph runtime needs static graphs and per-tensor quantisation fixed in advance. Vargfell's
mixture-of-experts model picks 8 of 256 experts per token and uses q8 group-32 weights × "x2" int8
activations. QNN would force the experts to be re-quantised, which hurts quality. So Vargfell ships its own
DSP library (`libvargfell_skel.so`). It runs in an **unsigned protection domain** through **FastRPC**,
the same route DroidDeck, hexagon-qwen4 and ggml-hexagon use. DroidDeck reports that an unprivileged
compute-DSP session works on a Poco F6.

* **No Qualcomm SDK and no Qualcomm files.** The DSP library is built with upstream clang/lld
  (`--target=hexagon -mcpu=hexagonv73 -mhvx`). The app uses the phone's own `libcdsprpc.so`, declared in the
  manifest as `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`.
* DSP runtime functions (`HAP_mmap2`, `HAP_power_set`, `qurt_hvx_lock`, VTCM `compute_resource_*`) are
  **weak** imports. If a firmware lacks one, the library still loads and the check names the missing
  symbol. It does not fail to open.

## The NPU check (app: Home → NPU check, or the NPU check chip on the setup screen)

It runs in a separate `:npu` process (`NpuCheckService`). A DSP fault, a driver error, or Android
reclaiming a 3.75 GB buffer can only end that process. If that happens, the screen says the process
stopped and keeps the partial report. The report is written line by line, so the last line names the step
that was running.

| Step | What it does | Pass means |
|---|---|---|
| skel file | the APK's `assets/npu/libvargfell_skel.so`, copied to `files/npu/dsp/` | the CI-built DSP library is in the APK |
| load libcdsprpc.so | `dlopen` + every entry point we use (missing ones listed) | FastRPC is reachable from the app |
| DSP capabilities | `remote_handle_control(DSPRPC_GET_DSP_INFO)`: unsigned-PD support, HVX contexts, VTCM page × count, arch, HMX | (info) |
| open unsigned PD session | `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)` then `remote_handle64_open("file:///libvargfell_skel.so?vargfell_skel_handle_invoke&_modver=1.0&_dom=cdsp")` | **the go/no-go**: HyperOS lets the app run its own DSP code |
| skel info | DSP-side symbol table, `qurt_hvx_lock(128B)`, HVX self-test, VTCM query + an 8 MB VTCM acquire (min 256 KB) | HVX runs, VTCM size known |
| HVX power vote | `HAP_power_set` HVX power-up | (info if refused) |
| FastRPC round trip | 1,000 empty calls: min / median / p99 / mean µs | all calls succeed |
| x2dot | Vargfell's q8 × x2 dot product (64 rows × 2048, HVX `vrmpy`) on a fixed test vector | int32 group checksum = CPU = golden `0x6b264d37`, all 64 f32 rows bit-exact |
| INT8 ops | `vaddb:sat`, `vmaxb`, `vrmpy` on 1,024 lanes | exact |
| FP16 ops | qf16 `a*b+c` and `a+b` on 1,024 lanes (v68+ HVX float) | within 4 fp16 ulp |
| DSP read bandwidth | HVX reads a 256 MB rpcmem buffer 1× and 5× (`fastrpc_mmap` FD_DELAYED + DSP `HAP_mmap2`), at default clocks and after a turbo DCVS/bus vote | checksum right; GB/s host-timed and DSP-timed |
| shared buffers | rpcmem / dma-buf 256 MB, 1 GB, 2 GB, 3 GB, 3.75 GB: alloc, `fastrpc_mmap`, DSP maps it and reads one word per MB | largest size the DSP can map (32-bit DSP address space: about 3.75 GB usable per session) |

Error codes are always shown in hex. Common ones: `0x80000414` = DSP-side `AEE_EUNSUPPORTED` (unsigned PD
or the request is not allowed), `0x80000406` = `AEE_EUNABLETOLOAD` (the DSP could not load the library).
Our own DSP status words are `0xE000000x` (bad arguments, misaligned, missing DSP symbol, `HAP_mmap2`
failed, bad mode).

The big-memory tests are skipped when free RAM is below the buffer size + 1.5 GB, and after the first size
that fails. **Copy report** puts the plain-text report on the clipboard.

From a PC with adb (the same probes, for debugging):

```
adb push libvargfell_skel.so vargfell-android-arm64 /data/local/tmp/
adb shell 'cd /data/local/tmp && ./vargfell-android-arm64 npu-check --skel-dir /data/local/tmp --big-mem'
```

## Code

| Path | Role |
|---|---|
| `npu/vgf_npu.h` | method ids, status codes, HVX kernels (x2dot, bandwidth reader, INT8, FP16 qf16) and scalar references |
| `npu/skel.c` | FastRPC entry point `vargfell_skel_handle_invoke`. Methods 0/1 = open/close (called by the framework), 2 ping, 3 info, 4 power, 5 bandwidth, 6 map, 7 x2dot, 8 int8, 9 fp16. Every method checks argument counts and sizes and writes a status word. |
| `npu/skel.lds` | QuRT shared-object layout for ld.lld |
| `npu/test_kernels.c` | DSP-side unit tests: kernels against scalar references, plus the FastRPC entry point called with the same argument layout the phone uses (open, info, x2dot = golden, short buffer rejected, bandwidth, int8, unknown method). Runs under `qemu-hexagon -cpu v73`. |
| `npu/build.sh` | builds the library and the tests, checks that the entry point is exported and every import is weak, runs the tests |
| `crates/vargfell-core/src/npu.rs` | host side: `Fastrpc` (dlopen + entry points), `Session` (unsigned PD), `RpcBuf` (rpcmem, dma-buf sync, `fastrpc_mmap`), CPU references and `run_check` |
| `android/.../npu/NpuCheck.kt`, `ui/NpuScreen.kt` | `:npu` service, JNI binding, screen |

CI (`npu` job, no secrets): `apt install clang lld qemu-user`, then `npu/build.sh`. The job fails unless
the tests print `RESULT PASS`. The library is copied into the APK as `assets/npu/libvargfell_skel.so`, and
the android job checks it is there. Upstream qemu-hexagon cannot decode the v68+ HVX float (qf16/qf32)
instructions, so under qemu the FP16 kernel is only compiled. It runs for real in the phone check. Upstream
LLVM and QEMU have no HMX at all.

## Roadmap

| Phase | Work |
|---|---|
| **0 (this)** | NPU check on the phone: session, HVX, VTCM, latency, bandwidth, mappable memory |
| 1 | HVX q8 × x2 matvec/matmul and BF16 (qf32) matvec tiled for **4 MB VTCM**, persistent rpcmem expert pool, dspqueue, NPU numerics run through Gate A/B (docs/GATE.md) |
| 2 | fused per-layer dispatch (one message per layer/token), pre-gated expert prefetch, two DSP sessions (address space), DeltaNet/attention/router on HVX |
| 3 | **HMX** int8 kernels for prefill. These need the Hexagon SDK toolchain (downloaded in CI at build time, never committed) and can only be checked on the phone |
| 4 | `/v1/bench` CPU vs GPU vs NPU tok/s and J/token with auto-select |

## Credits

FastRPC ABI constants follow `inc/remote.h` of [quic/fastrpc](https://github.com/quic/fastrpc) (BSD-3-Clause).
The zero-SDK approach, the linker-script layout and the DCVS/bus vote layout follow
[hexagon-qwen4](https://github.com/afsozer/hexagon-qwen4) (MIT). Device evidence for the Poco F6:
[DroidDeck](https://github.com/Droid-Deck/DroidDeck).
