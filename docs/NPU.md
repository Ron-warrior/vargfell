# Vargfell on the Hexagon NPU

Status: **NPU check, report v2**. The engine still computes on the CPU. Report v1 (2026-12-31) showed that
the Poco F6 lets Vargfell open an unsigned DSP session and run its own HVX code bit-exactly, but one DSP
thread read memory at only 5-7.6 GB/s and a FastRPC call took ~0.9 ms (median). Report v2 answers the
decisive question: **can NPU decode be faster than the CPU?** It measures multi-threaded DSP bandwidth,
latency without FastRPC (a shared-memory doorbell), VTCM, and a real Qwen4 expert matvec on the NPU and on
the CPU in the same run.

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
reclaiming a 1 GB expert pool or a 3.75 GB buffer can only end that process. If that happens, the screen says
the process stopped and keeps the partial report. The report is written line by line, so the last line names
the step that was running. If the DSP process itself crashes during a step, the check opens a new session,
votes again and carries on (the report says so). It takes 1-2 minutes; run it unplugged and with the phone
cool. The first line reads `Vargfell NPU check (report v2)`.

| Step | What it does | Pass means |
|---|---|---|
| skel file | the APK's `assets/npu/libvargfell_skel.so`, copied to `files/npu/dsp/` | the CI-built DSP library is in the APK |
| load libcdsprpc.so | `dlopen` + every entry point we use (missing ones listed) | FastRPC is reachable from the app |
| DSP capabilities | `remote_handle_control(DSPRPC_GET_DSP_INFO)`: unsigned-PD support, HVX contexts, VTCM page × count, arch, HMX | (info) |
| open unsigned PD session | `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)` then `remote_handle64_open(...)` | the app may run its own DSP code |
| skel info | protocol 2, DSP-side symbols (incl. `qurt_thread_create`), HVX self-test, worker threads, FastRPC thread priority | library and app match |
| VTCM (DSP side) | `compute_resource_query_VTCM`, then acquire **what is available** (4 MB on the F6) as one page (`compute_resource` v2: size = min page = min size) | **PASS only if acquired** (v1 asked for 8 MB and wrongly showed PASS on failure) |
| HVX power vote | `HAP_power_set` HVX power-up | (info if refused) |
| FastRPC round trip | 1,000 empty calls at default clocks: min / median / p99 / mean µs | all calls succeed |
| x2dot | the report-v1 q8 × x2 dot (64 × 2048) on the fixed test vector | golden checksums, 64/64 rows bit-exact |
| INT8 ops | `vaddb:sat`, `vmaxb`, `vrmpy` on 1,024 lanes | exact |
| FP16 ops | qf16 `a*b+c` and `a+b` on 1,024 lanes | within the **two-rounding bound** (one fp16 ulp for the product + one for the sum). v1 used a single-rounding 4-ulp tolerance, which cancellation breaks. Out-of-bound results are INFO, not FAIL: FP16 is not on the decode path |
| power votes | four settings in order: default; **turbo** (DCVS off, core + bus TURBO_PLUS, sleep off, 60 GB/s bus vote); **max** (compute app type, DCVS off, sleep latency 10 µs, core NOM_PLUS..TURBO_PLUS, bus MAX, mips vote); **burst** (core + bus MAX) | (info, with every `HAP_power_set` rc) |
| DSP read bandwidth | HVX reads a 256 MB `fastrpc_mmap`-ed buffer twice, on the FastRPC thread and on **1, 2, 3 and 4 worker threads** (`qurt_thread_create`, one HVX context each, buffer split in slices), under each power setting; then 1/2/4 threads with `l2fetch` prefetch | checksums right; GB/s DSP-timed (19.2 MHz ticks), per-thread GB/s at 4 threads |
| FastRPC round trip (after the votes) | the same 1,000 calls under the burst vote | all calls succeed |
| doorbell round trip | one long FastRPC call keeps a DSP thread polling a shared rpcmem word; the host writes a sequence number and spins until the DSP echoes it. 10,000 trips with cache maintenance (DSP `dccleaninva`/`dccleana`, host `dc civac`): min / median / p99 µs. The server exits on a stop word, after 0.5 s idle, or after 30 s | every trip answered |
| doorbell without cache maintenance | 1,000 trips with no cache operations on either side | INFO: says whether the shared buffer is coherent by itself (timeouts = not coherent) |
| expert matvec, CPU | one Qwen4 expert = gate_up 1024 × 2048 + down 2048 × 512, q8 weights × x2 activations, in the engine's own format and NEON kernel (`rows_kernel`); a **1 GB pool** of random experts (~320) so caches don't help; 1, 2, 4 and all big cores (fastest first, pinned), T = 1 token and T = 3 (MTP verify) | µs per expert and GB/s |
| expert matvec, NPU | the same experts in the DSP layout (below) in a 1 GB `fastrpc_mmap`-ed pool; first checked against the CPU kernel on one expert (T = 3, both combine paths; rel. L2 error < 1e-5), then 1-4 HVX threads (one thread owns a whole expert, no sync inside an expert) at T = 1 and T = 3, plus `l2fetch` and the other combine path at 4 threads | verification PASS; µs per expert, GB/s (DSP-timed) |
| VTCM strategies | six ways to acquire the available VTCM (v2 single page, v2 any page, v1 single page, v1, v2 ≥ 256 KB, legacy `HAP_request_VTCM`) | at least one works |
| VTCM staging | one HVX thread, gate_up matrix (2.25 MB): straight from DDR, resident in VTCM (compute ceiling), HVX copy to VTCM + compute | DDR and VTCM outputs bit-identical |
| VERDICT | best NPU vs best CPU µs/expert at T = 1 and T = 3, and the cap that alone puts on decode (40 layers × 9 expert-sized matvecs per token) | (info) |
| shared buffers | rpcmem 256 MB, 1 GB, **1.5 GB**, 2 GB, 3 GB, 3.75 GB: alloc, `fastrpc_mmap`, DSP maps it and reads one word per MB | largest size the DSP can map |

Error codes are always shown in hex. Common ones: `0x80000414` = DSP-side `AEE_EUNSUPPORTED`,
`0x80000406` = `AEE_EUNABLETOLOAD`. Our own DSP status words are `0xE000000x` (bad arguments, misaligned,
missing DSP symbol, `HAP_mmap2` failed, bad mode, workers busy, `qurt_thread_create` failed, VTCM not
acquired, timeout).

The big-memory tests (above 1 GB) are skipped when free RAM is below the buffer size + 0.75 GB, and after the
first size that fails. The expert pools shrink below 1 GB when RAM is short (the report says so). **Copy
report** puts the plain-text report on the clipboard.

### The DSP expert kernel (`vgf_mv_x2` in `npu/vgf_npu.h`)

Weights are repacked for HVX: per 32-row block and 32-column group, one 1,152-byte block = 8 vectors where
byte `4r + c` of vector `j` is `W[row r][4j + c] + 128`, then the 32 rows' f32 scales. One
`vrmpy(vector.ub, 4 activation bytes)` then gives the partial dot product of 32 rows at once (lane = row).
Per group the two x2 activation passes give `a1`, `a2`; the +128 offset is removed with a per-token
correction (`128 × Σq`), and the row adds `scale × (254·xd2·(a1 − c1) + xd2·(a2 − c2))`. The integer
sums are converted to float exactly (1.5·2²³ trick; |sum| < 2²²) and combined in HVX **qf32**; a scalar f32
combine path exists for checking (it is bit-exact against a scalar reference under qemu). The DSP format
holds 3.375 MB per expert vs 3.19 MB in the CPU format (f32 instead of f16 scales; phase 1 can convert f16
scales on the DSP).

From a PC with adb (the same probes, for debugging):

```
adb push libvargfell_skel.so vargfell-android-arm64 /data/local/tmp/
adb shell 'cd /data/local/tmp && ./vargfell-android-arm64 npu-check --skel-dir /data/local/tmp --big-mem'
```

## Code

| Path | Role |
|---|---|
| `npu/vgf_npu.h` | protocol 2: method ids, status codes, power-request byte offsets, layouts; HVX kernels (x2dot, bandwidth readers, x2 matvec, copy, INT8, FP16 qf16) and scalar references |
| `npu/skel.c` | FastRPC entry point `vargfell_skel_handle_invoke`. Methods 0/1 = open/close, 2 ping, 3 info, 4 power, 5 bandwidth (0-4 threads), 6 map, 7 x2dot, 8 int8, 9 fp16, 10 doorbell, 11 VTCM, 12 expert. Worker threads (`qurt_thread_create`, static stacks in two banks, start barrier, join + done flags), VTCM acquire strategies, power requests. Every method checks argument counts and sizes and writes a status word. |
| `npu/skel.lds` | QuRT shared-object layout for ld.lld |
| `npu/test_kernels.c` | DSP-side unit tests: kernels against scalar references and the FastRPC entry point called with the phone's argument layout. Built twice: without a DSP runtime (every weak symbol NULL: missing-symbol paths) and with `npu/test_rt.h` |
| `npu/test_rt.h` | simulated DSP runtime for qemu: worker threads are Linux `clone()` threads on the stacks the skel passes, `HAP_mmap2` maps test buffers, a 4 MB static "VTCM", `HAP_power_set` records request bytes. Tests: threaded bandwidth (1-4 threads, l2fetch), doorbell with a simulated host thread (2,000 trips + idle exit), expert matvec bit-exact vs reference on 1-4 threads, VTCM probe + staging, power request byte images |
| `npu/build.sh` | builds the library and both test binaries, checks the entry point is exported and every import is weak (no compiler-runtime imports: the skel has its own divide), runs the tests |
| `crates/vargfell-core/src/npu.rs` | host side: `Fastrpc`, `Session` (+ `Invoker` for the doorbell thread), `RpcBuf`, synthetic expert generators (CPU and DSP layouts from one generator), CPU expert benchmark (`rows_kernel`, pinned big cores), `run_check` |
| `android/.../npu/NpuCheck.kt`, `ui/NpuScreen.kt` | `:npu` service, JNI binding, screen |

CI (`npu` job, no secrets): `apt install clang lld qemu-user`, then `npu/build.sh`. The job fails unless
the tests print `RESULT PASS` and none prints `RESULT FAIL`. The library is copied into the APK as `assets/npu/libvargfell_skel.so`, and
the android job checks it is there. Upstream qemu-hexagon cannot decode the v68+ HVX float (qf16/qf32)
instructions, so under qemu the FP16 kernel is only compiled. It runs for real in the phone check. Upstream
LLVM and QEMU have no HMX at all.

## Roadmap

| Phase | Work |
|---|---|
| **0 (this)** | NPU check on the phone: session, HVX, VTCM, latency, bandwidth, mappable memory; report v2: multi-thread bandwidth, power votes, doorbell latency, VTCM staging, expert matvec NPU vs CPU |
| 1 | HVX q8 × x2 matvec/matmul and BF16 (qf32) matvec tiled for **4 MB VTCM**, persistent rpcmem expert pool, dspqueue, NPU numerics run through Gate A/B (docs/GATE.md) |
| 2 | fused per-layer dispatch (one message per layer/token), pre-gated expert prefetch, two DSP sessions (address space), DeltaNet/attention/router on HVX |
| 3 | **HMX** int8 kernels for prefill. These need the Hexagon SDK toolchain (downloaded in CI at build time, never committed) and can only be checked on the phone |
| 4 | `/v1/bench` CPU vs GPU vs NPU tok/s and J/token with auto-select |

## Credits

FastRPC ABI constants follow `inc/remote.h` of [quic/fastrpc](https://github.com/quic/fastrpc) (BSD-3-Clause).
The zero-SDK approach and the linker-script layout follow [hexagon-qwen4](https://github.com/afsozer/hexagon-qwen4)
(MIT). Power-request fields follow the public Hexagon SDK documentation (HAP_power); the power profiles are
modelled on llama.cpp's Hexagon backend (MIT). Device evidence for the Poco F6:
[DroidDeck](https://github.com/Droid-Deck/DroidDeck).
