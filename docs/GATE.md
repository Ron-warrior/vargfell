# Quality gates: history

Copied from the development notes of the engine (it began life as the author's earlier
project; all names were changed to Vargfell, including inside paths). Paths such as `notes/...`,
`work/...` and `weights/...` refer to that development workspace and are not part of this
repository. Environment variables are shown with their current `VARGFELL_` names.
Summary and current status: README.md, "Quality gates and status".

Pending at the time of this copy: Rust Gate B / Gate A for the d16 format with x2 activations.

# Qwen4-35B-A3B 4-bit quality gate (2026-12-29)

Gate: mean KL(BF16 ref || 4-bit) <= 0.01 nats/token, top-1 agreement >= 98%, 2,202 eval tokens.

## Run 1: default plan (experts q4a gs32 + imatrix, dense q8, PLE q8), file 23.73 GB + 21.76 GB .ple
| stream | KL mean | KL p99 | KL max | top-1 | ppl (ref 2.6218) |
|---|---|---|---|---|---|
| Rust `qwen4-eval` (notes/qwen4/eval/rust_q4a.json) | 0.0412 | 0.521 | 3.41 | 93.87% | 2.680 |
| Python dequantised vargfell (`qwen4_ref.py eval --vargfell`, notes/qwen4/eval_pyvargfell/) | 0.0374 | 0.515 | 2.76 | 94.60% | 2.647 |

-> FAIL. Rust tracks the Python dequantised stream (gap ~10% KL, consistent with Rust's int8 block-32
activation quantisation, which Python does not do) -> not a Rust forward bug; the quantisation plan itself fails.
KL thirds (Rust): 0.0137 / 0.0582 / 0.0516; Python: 0.0108 / 0.0534 / 0.0480.
KL is heavy-tailed: median 0.0014, top 1% of positions = 31% of total KL, top 10% = 75%.
Worst positions (Python): 1731 (after <|im_end|>, 2.76), 1371, 1406, 1373, 1372, 1369 (chat-template
special-token region), 1167, 1737, 1402, 1396, 1319, 1474, 745.
Per-layer residual drift (Python, accumulated): 1.7% after L0, 6% L11, 9.7% L13, 13% L20, 21% L24, 19% at L39
(max per-position > 100% from L17 on).

## Sensitivity (local per-layer, per-category): notes/qwen4/sens/ (sens.json, sens_pos.pt)
(see below once finished)

## Component isolation (2026-12-30): which 8-bit part costs the KL? notes/qwen4/sim2/ (sim.json, run.log, kl_*.npy, drift_pos.pt)
`qwen4_ref.py sim` now takes `q=<components>` per stream (everything not listed is BF16 from the safetensors;
routed experts BF16 unless `experts` is listed). One pass, 8 streams, 2,202 eval tokens, same KL/top-1 code as before.
Note: in the earlier sim (notes/qwen4/sim/) the PLE table was BF16 in *every* stream (plecache), so "allx" there =
all8 here (both 0.01861 - consistent).

| stream | 8-bit from .vgf/.ple (rest BF16) | drift L0 | drift L39 | KL mean | KL p99 | median | top-1 |
|---|---|---|---|---|---|---|---|
| none | nothing | 0 | 0 | **0.00000** | 0 | 0 | 100% |
| ple8 | PLE n-gram table only | 0 (L1: 0.0007) | 0.102 | **0.0108** | 0.170 | 0.0002 | 96.87% |
| emb8 | embed + lm_head | 0.0022 | 0.112 | **0.0146** | 0.254 | 0.0003 | 96.68% |
| dense8 | mix+hc+sh+pleproj+final mixer | 0.0056 | 0.130 | **0.0177** | 0.276 | 0.0005 | 96.59% |
| mix8 | DeltaNet/attn/indexer proj | 0.0033 | 0.120 | 0.0155 | 0.291 | 0.0004 | 96.55% |
| hc8 | hyper-connection mix (+final) | 0.0042 | 0.132 | 0.0196 | 0.329 | 0.0004 | 96.32% |
| sh8 | shared expert + PLE proj | 0.0019 | 0.110 | 0.0135 | 0.195 | 0.0003 | 96.55% |
| all8 | everything but experts & PLE table | 0.0060 | 0.133 | 0.0186 | 0.304 | 0.0005 | 96.28% |
| (old) base | + experts q4a | 0.0172 | 0.193 | 0.0368 | 0.501 | 0.0015 | 94.28% |

Findings:
- "none" = 0 exactly -> no ref/sim mismatch in the harness.
- **No single culprit.** Every component on its own gives KL 0.011-0.020, and they do not add up (hc8 alone >= all8).
  Even the PLE table alone - which moves the residual by only 0.07% at L1 - ends at the same ~10% drift by L20
  and KL 0.011. The drift of every stream converges to ~0.10-0.13 by L22 regardless of the starting size
  (ple8 x150 amplification, all8 x22): the forward pass amplifies *any* small perturbation until it saturates.
- The KL is carried by a handful of positions: median KL is 0.0002-0.0005 (normal for 8-bit), but the top 1% of
  positions hold ~40% and the top 10% ~80% of the mean, and they are the same positions for every component
  (the system/user chat-template header at 1359-1406, 1167, 1731/1737, 754). Third-of-sequence KL: ~0.003 / 0.02-0.035 / 0.014-0.022.
- Static check of the q8 format (layer 0, `work/q8err.py`): every q8 tensor has rel. error 0.63-0.78% = the
  textbook value for symmetric int8 g32 (absmax/rms in group ~2.7 -> 2.7/(127*sqrt(12))); no outlier-ridden
  tensor, no wrong scale rounding; DeltaNet gates (in_proj_a/b, A_log, dt_bias), conv1d, norms, router,
  shared_expert_gate and block_inject_weight are already BF16/f32 in the .vgf. -> the 8-bit format is not broken.

## Routing-frozen + noise-floor sim (2026-12-30): notes/qwen4/sim3/ (sim.json, analysis.json, kl_*.npy, run.log; analysis script work/sim3_analyze.py)
Flags (qwen4_ref.py `SIM_FLAGS`): `frz` = MoE router top-8 replaced by the BF16 reference's recorded expert indices for
that layer (gate weights still recomputed from the stream's own softmax); `act16` = all weights exact BF16, residual
stream rounded to BF16 after every layer (= what a BF16-activation engine does; the reference keeps fp32 activations).
The indexer top-k is NOT frozen by `frz`. Reference ppl 2.6218.

| stream | what | drift L39 | KL mean | p99 | median | KL <2048 / >=2048 | top-1 | ppl |
|---|---|---|---|---|---|---|---|---|
| act16 | **BF16 weights, BF16 activations (noise floor)** | 0.113 | **0.0166** | 0.341 | 0.0003 | 0.0175 / 0.0053 | **96.87%** | 2.644 |
| act16frz | same, routing frozen | 0.007 | 0.00003 | 0.0003 | 0 | 0.00003 / 0.00001 | 99.82% | 2.622 |
| ple8frz | PLE table q8, routing frozen | 0.003 | 0.000005 | 0.0001 | 0 | - | 100% | 2.622 |
| all8frz | all dense+emb+head q8, routing frozen | 0.021 | 0.00039 | 0.0047 | 0.00002 | 0.0004 / 0.0002 | 99.50% | 2.621 |
| basefrz | + experts q4a, routing frozen | 0.109 | **0.0118** | 0.137 | 0.0006 | 0.0124 / 0.0044 | 96.59% | 2.645 |
| (sim2) ple8 / all8 / (sim) base, routing free | | 0.10-0.19 | 0.0108 / 0.0186 / 0.0368 | | | | 96.87 / 96.28 / 94.28% | |
Block-bootstrap 90% CI (64-token blocks): act16 0.0074-0.0299, basefrz 0.0076-0.0174, all8frz 0.00026-0.00055.

Interpretation:
- **Routing flips are the mechanism.** Freezing the expert choice removes 99.8% of act16's KL (0.0166 -> 0.00003) and
  98% of all8's (0.0186 -> 0.0004); drift stays < 1-2% instead of saturating at 10-13%. Any perturbation, even BF16
  rounding of the residual, flips some near-tied top-8 choices, the flips cascade, and end-to-end KL lands at
  0.011-0.019 regardless of the perturbation's size. That is chaos, not quantisation damage.
- **Indexer top-k: negligible at this length.** Budget = 2,048 tokens (512 groups of 4), so only positions 2,048-2,201
  (7%) select; frz streams leave it free yet act16frz/ple8frz are ~0, and every stream's KL is lower at >=2048 than
  before. Untested beyond 2.2k tokens.
- **Continuous error**: 8-bit dense/emb/head/PLE = 0.0004 (negligible, 40x below the floor). q4a experts = 0.0114
  continuous on their own (basefrz - all8frz) - the only real quantisation cost, ~30x the rest combined, and with free
  routing it compounds to 0.037.
- **The 0.01 gate is below the noise floor**: exact BF16 weights run with BF16 activations score KL 0.0166 / 96.87%
  against the fp32-activation reference (Heabsy's two BF16 GPU passes: 0.0094 / 97.28%; stock vs heabsy finetune:
  0.0148 / 96.3%). No engine with BF16 or int8 activations can pass 0.01/98%, whatever the weights. The end-to-end
  number on 2,202 tokens also has a ~4x-wide CI (heavy tail: top 1% of positions = 30-45% of KL).

## Recommended plan and revised gate (applies to dsq163)
Plan: **routed experts q6s (6.5 bit) + imatrix, dense/emb/head q8, PLE table q8, router/gates/norms/DeltaNet gates
BF16/f32 as now.** (BF16 router buys nothing: it is already BF16; flips come from input drift, not router precision.)
- Size: experts 33.02 G params -> 26.83 GB (q4a 20.64, q5a 24.76); dense+emb+head 3.09 GB -> .vgf ~29.9 GB
  (q5a variant ~27.9 GB; today 23.73 GB); .ple 21.76 GB unchanged. Per-token reads: active experts 8/256 x 40 layers =
  1.01 G params -> 0.82 GB (q4a 0.63) on top of ~2 GB dense q8 -> ~+7% bytes/token vs today.
- Predicted (error^2 ~ 4x per bit from the q4a 0.0114): routing frozen KL ~0.001-0.002, top-1 ~99.4%
  (q5a: ~0.003-0.004, borderline); free routing ~0.016-0.020 / ~96.5-96.9%, i.e. at the act16 floor; Rust's int8
  activations added ~10% at q4a, so expect Rust ~0.018-0.022.
Revised gate (vs the dsq163 BF16 fp32-activation reference, same 2,202 tokens):
- **Gate B (primary, quantisation error) - routing replayed from the reference: KL <= 0.003, top-1 >= 99.0%.**
  Well conditioned (no chaos); passes all-q8 (0.0004), fails q4a (0.0118).
- **Gate A (end-to-end) - free routing: KL <= 1.25 x floor and top-1 >= floor - 1.0 pp**, floor = the act16 stream
  measured on dsq163 (stock: 0.0166 / 96.87% -> KL <= 0.021, top-1 >= 95.9%). Report the bootstrap CI with it.
- To apply Gate B to the Rust engine, qwen4-eval needs route replay (reference dumps per-layer top-8 indices).
dsq163 transfer: same architecture and tensor set, abliteration edits only layers 8-34 (several shards are byte-identical
to stock), so the format/plan carries over unchanged. Redo on dsq163: reference + imatrix calib (run_refs.sh does this),
convert with q6s experts, then one sim with streams act16 (its own floor), act16frz, and the q6s plan frz/free.
plecache.npz (notes/qwen4/) is stock's PLE rows - reuse only if dsq163's PLE shards are identical to stock.

## dsq163, q6s plan, sim (2026-12-30): notes/qwen4-dsq163/sim/ (sim.json, analysis.json/.txt, flips.json, kl_*/top1_*.npy, run.log, cmd.sh)
Target model is now dsq163 (weights/qwen4-dsq163). Plan as approved: routed experts **q6s** (6.5 bit, imatrix
notes/qwen4-dsq163/calib/imatrix), dense/emb/head q8, PLE table q8, router/gates/norms/DeltaNet gates BF16/f32.
The sim reads the q8/q6s tensors from the real converted file (weights/vargfell/qwen4-dsq163/qwen4-dsq163.vgf), so it
tests the exact bits the Rust engine loads. Reference = the sim's own BF16 fp32-activation stream (ref ppl 2.6372 =
eval/eval_result.json, consistent). 2,202 eval tokens; 90% range = 64-token block bootstrap (work/sim4_analyze.py).

| stream | what | drift L39 | KL mean [90%] | p99 | median | top-1 [90%] | ppl (ref 2.6372) |
|---|---|---|---|---|---|---|---|
| act16 | BF16 weights, BF16 activations = **dsq163 noise floor** | 0.113 | **0.01621** [0.0075-0.0285] | 0.217 | 0.00026 | **96.91%** [95.67-98.00] | 2.6692 |
| act16frz | same, routing replayed | 0.007 | 0.00003 [0.00002-0.00005] | 0.0003 | 0.000002 | 99.86% | 2.6373 |
| q6frz | **q6s plan, routing replayed (Gate B)** | 0.039 | **0.00161** [0.00091-0.00259] | 0.0158 | 0.00007 | **98.68%** [98.17-99.15] | 2.6368 |
| q6free | **q6s plan, free routing (Gate A)** | 0.144 | **0.02604** [0.0125-0.0452] | 0.373 | 0.00063 | **96.09%** [94.59-97.41] | 2.6647 |

Gate verdicts (point estimates, as the gate is written):
- **Gate B: FAIL on top-1.** KL 0.00161 <= 0.003 passes (2x margin); top-1 98.68% < 99.0% (29 flips; 99.0% allows 22).
- **Gate A: FAIL on KL.** KL 0.0260 > 1.25 x 0.01621 = 0.0203; top-1 96.09% >= 95.91% passes.
- Both misses are inside the bootstrap ranges (Gate B top-1 range reaches 99.15%, Gate A KL range starts at 0.0125).

What the flips are (notes/qwen4-dsq163/sim/flips.json, work/sim4_flips.py; margin = reference log p(top1) - log p(top2)):
- q6frz: all 29 flips are at near-ties: reference margin median 0.072 nats, max 0.47, 21 of 29 < 0.1. Only 1% of all
  positions have margin < 0.048 and 10% < 0.46, so these are the coin-flip positions. act16frz flips 3 (all < 0.02).
- q6free: 86 flips (margin median 0.22, max 3.3); act16 floor: 68 flips (median 0.18, max 1.8).
- Continuous error vs stock q4a: q6frz 0.0016 vs stock basefrz (q4a) 0.0118 -> 7.3x lower (prediction was 4-16x:
  0.001-0.002 KL, ~99.4% top-1; the KL landed in range, top-1 did not). Drift at L39 0.039 vs 0.109.
- Free routing: q6free = 1.61x the act16 floor (stock q4a free was 2.2x its floor). Still no plan can go below the
  floor; the 1.25x allowance is what fails.

Not run, because the sim failed (step 4 was conditional): Rust qwen4-eval Gate A/B and the speculation check.
The q6s .vgf was converted *before* the sim (the sim needs the dsq163 q8 dense tensors and the real q6s bits).
Ready to run: `bash notes/qwen4-dsq163/pipeline.sh` (skips done stages; Rust Gate A then Gate B with --routes),
then `bash notes/qwen4-dsq163/spec.sh` (draft 0 vs 2, 3 prompts, 32 tokens). Use bg.sh: each Rust eval ~25 min.

Options for the decision (not taken):
1. Accept q6s and restate the gate's top-1 criterion on non-tie positions (e.g. top-1 over positions with reference
   margin >= 0.5 nats: q6frz has 0 flips there) and Gate A as KL <= 2x floor (q6free 1.61x) - both pass.
2. Raise experts to q8 (8.5 bit): .vgf ~38.2 GB (+8.25 GB), ~+0.25 GB read per token; expected Gate B ~0.0004 (stock
   all8frz) -> likely passes both Gate B criteria; Gate A still bounded by the chaos floor (stock all8 free was 1.12x its floor).
3. Mixed: q8 for the layers with the largest drift growth (q6frz drift rises fastest at L9-L24), q6s elsewhere.

## dsq163, q8-experts plan + track-B variants, sim (2026-12-30): notes/qwen4-dsq163/sim_q8/ (sim.json, analysis.json, kl_*/top1_*.npy, run.log, cmd.sh)
Decision after the q6s miss: keep quality -> routed experts q8 (8.5 bit), everything else as before; shrink losslessly
(vgfz container, notes/qwen4-dsq163/LOSSLESS.md). The user then asked for "as close to 6x as possible with no quality
loss": track B = smaller formats that still pass the SAME gate (gate unchanged). Sim streams: experts q8 = qsim fake q8 from
BF16 (identical to quant_q8_row up to exact .5 ties); dense/emb/head q8 from the real .vgf; PLE q8 = real .ple rows;
PLE q4s/q3s = qsim fake from BF16 rows; "mx" = q8 experts on L11-13, 15-17, 20-23, 36 (the 11 layers with the largest
q6frz drift growth), q6s (real bits) elsewhere. Floor = dsq163 act16 (KL 0.01621, top-1 96.91%) -> Gate A limits
KL <= 0.02026, top-1 >= 95.91%. Gate B: KL <= 0.003, top-1 >= 99.0% (= at most 22 flips of 2,202).
(First attempt with 9 streams was OOM-killed at layer 1: run1_oom.log; rerun with 6 streams.)

| stream | plan | size .vgf+.ple | drift L39 | KL [90%] | p99 | top-1 [90%] | flips | gate | verdict |
|---|---|---|---|---|---|---|---|---|---|
| q8frz | **q8 plan**, routing replayed | 59.94 GB | 0.024 | **0.00052** [0.00032-0.00078] | 0.0054 | **99.41%** [99.03-99.73] | 13 | B | **PASS** |
| q8free | **q8 plan**, free routing | 59.94 GB | 0.132 | **0.02037** [0.0100-0.0328] | 0.309 | 96.19% [94.64-97.55] | 84 | A | **FAIL (KL 1.257x floor vs 1.25x; top-1 ok)** |
| p4frz | q8 experts + PLE q4s (4.5 bit) | 49.70 GB | 0.036 | 0.00114 [0.00067-0.00169] | 0.0126 | 99.14% [98.75-99.49] | 19 | B | PASS |
| p3frz | q8 experts + PLE q3s (3.5 bit) | 47.14 GB | 0.053 | 0.00292 [0.0016-0.0046] | 0.0317 | 98.64% | 30 | B | FAIL (top-1) |
| mxp4frz | mixed experts + PLE q4s | 43.66 GB | 0.045 | 0.00178 [0.0011-0.0026] | 0.0229 | 99.00% [98.59-99.38] | 22 | B | PASS (at the limit: 22 flips) |
| mxp4free | mixed experts + PLE q4s | 43.66 GB | 0.156 | 0.02775 [0.0145-0.0433] | 0.406 | 95.14% | 107 | A | FAIL (KL and top-1) |
(ppl: q8frz 2.6416, q8free 2.6569, p4frz 2.6424, mxp4frz 2.6364, mxp4free 2.6951; reference 2.6372.)

Readings:
- q8 experts cut the continuous error 3x vs q6s (Gate B KL 0.00052 vs 0.00161, 13 vs 29 flips) and pass Gate B with margin.
- Gate A fails by 0.0001 nats (0.5% of the limit) - far inside its own 90% range (0.010-0.033). Free routing is
  chaotic: any weight perturbation flips near-tied expert choices and the end-to-end KL lands at ~1.0-1.7x the act16
  floor (q6s 1.61x, q8 1.257x). Gate A as written is a coin flip at this level; the gate was NOT changed.
- PLE headroom: q8 -> q4s adds 0.0006 KL / 6 flips (passes B), q3s fails. The PLE is no longer "free" at 4 bit:
  it is the largest single error source after the experts in p4frz.
- Mixed allocation (11 q8 layers) + PLE q4s is exactly at the Gate B top-1 limit -> no margin; and fails Gate A.

## dsq163 q8 plan, Rust Gate B (2026-12-30, notes/qwen4-dsq163/pipeline_q8z.sh, work/vargfell-z2, vgfz files)
`qwen4-eval weights/vargfell/qwen4-dsq163-q8z/qwen4-dsq163.vgf ... --routes notes/qwen4-dsq163/eval/routes --no-mtp`
-> notes/qwen4-dsq163/eval/rust_q8z_frz.json (+ .kl.f32 per-token KL): **KL 0.00179** (p99 0.0214, max 0.29),
**top-1 98.73% (28 flips) -> FAIL on top-1** (KL passes). ppl 2.6309. 21 min, 2 threads. Sim q8frz for the same plan:
KL 0.00052 / 99.41% -> Rust is 3.4x the sim KL. Main Rust-vs-sim difference: int8 per-32 activations in every
q8 matmul (sim uses f32 activations). Diagnostic: same command with VARGFELL_ACT_F32=1 (build work/vargfell-z3).

## dsq163 sim_q8b (2026-12-30): dense per-layer tensors BF16 ("d16"), notes/qwen4-dsq163/sim_q8b (analysis.json)
Streams: experts q8 (fake from BF16), emb/head q8 (.vgf), dense per-layer tensors (mix = DeltaNet/attention/indexer,
hc = hyper-connections, sh = shared expert, pleproj, final mixer) **BF16**; PLE q8 (fake) or q4s (p4). p4free = the
plain q8 plan + PLE q4s (all dense q8), free routing. Sizes: d16 = q8 plan + ~1.7 GB (dense 1.94 GB q8 -> ~3.65 GB BF16).

| stream | plan | size | KL [90%] | top-1 [90%] | flips | gate | verdict |
|---|---|---|---|---|---|---|---|
| d16frz | q8 experts + BF16 dense | ~61.6 GB | **0.00012** [0.00008-0.00017] | **99.64%** [99.38-99.86] | 8 | B | **PASS** |
| d16free | q8 experts + BF16 dense | ~61.6 GB | **0.01472** [0.0077-0.0232] | **97.14%** [96.37-97.87] | 63 | A | **PASS** (0.91x floor) |
| d16p4frz | + PLE q4s | ~51.4 GB | 0.00073 [0.00042-0.00110] | 99.36% [99.02-99.68] | 14 | B | PASS |
| d16p4free | + PLE q4s | ~51.4 GB | 0.02220 [0.0115-0.0357] | 96.32% | 81 | A | FAIL (KL 1.37x floor) |
| p4free | q8 plan + PLE q4s (dense q8) | 49.70 GB | 0.02398 [0.0122-0.0400] | 95.78% | 93 | A | FAIL (KL and top-1) |
Readings: **dense q8 is ~3/4 of the q8 plan's Gate B error** (q8frz 0.00052 -> d16frz 0.00012; routed experts q8
alone = 0.00012), and removing it brings free routing below the act16 floor -> q8 experts + BF16 dense passes both
sim gates with margin. PLE q4s costs ~0.0006 KL replayed but ~0.0075 free -> fails Gate A in every combination tried.
Follow-up sim_q8c: which dense component (mix / hc / sh / pleproj+final) carries the error, and q6s experts + BF16 dense.

## dsq163 q8 plan, Rust Gate B with residual int8 ("x2") activations (2026-12-30 14:46)
`VARGFELL_ACT_X2=1 work/vargfell-x2 qwen4-eval <q8z .vgf> ... --routes ...` -> notes/qwen4-dsq163/eval/rust_q8z_frz_x2.json
(+ .kl.f32, .top1.u8): **KL 0.000517 [0.00032-0.00078], top-1 99.41% [99.01-99.73] (13 flips) -> PASS**, ppl 2.6417.
Matches the sim q8frz stream to 3 digits (0.00052 / 99.41% / 13 flips; the sim uses f32 activations) -> the int8
per-32 activation rounding was the whole Rust-vs-sim gap (int8 run: 0.00179 / 98.73% / 28 flips). Forward 947 s vs
902 s (int8) on the 2-core host. The VARGFELL_ACT_F32 diagnostic is therefore redundant (x2 already equals f32 here);
it is kept in the binary but was not run. Verdicts/bootstrap: `python3 work/trackb/rust_gate.py <json>`.
