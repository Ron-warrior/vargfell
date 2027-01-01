# Vargfell shrink study — STATUS (started 2027-01-01 00:50 GMT)

Goal: shrink Vargfell (d16: .glint 39.88 GB + .ple 21.76 GB = 61.6 GB) while scoring higher than the original
(dsq163/Qwen4-35B-A3B-Uncensored-Abliterated BF16) on an English smartness benchmark. Free, no logins.
Box: 2 CPUs, 7.7 GB RAM, no swap, no GPU. English only (user constraint 2027-01-01 00:51).

Claim rule (pre-registered): "≥ original" only if the pooled lower 95% bound of (small − original) ≥ −1.0 pp and no
benchmark significantly worse; "higher" only if that lower bound > 0. KL/top-1 = diagnostics only.

## Files
- `tensor_inventory.py/.json` real param counts from the safetensors headers. `plan_sizes.py` -> `sizes.md/json`.
- `tok.py` light official tokenizer (tiktoken + encoding_qwen4.py; verified 13/13 text + 5/5 chat cases) + `PrunedTok`.
- `english/` corpus stats: `fetch.sh` (public parquet, no token), `plehash.py` (exact numpy port of the PLE n-gram hash,
  verified identical to the HF module on 57,759 rows), `stats.py` (176M tokens A / 19.6M held-out B), `analyze.py` ->
  `analysis.json`, `vocab_keep_min{1,2,4,8,16}.npy`, `ple_keep_min{1,2}.npy`, `make_calib.py`.
- `bench/` harness: `build_items.py` -> `items.jsonl` (MMLU-Pro 12,032 / ARC-Challenge 1,172 / GSM8K 1,319, thinking OFF,
  fixed random order), `plecache.py` (PLE rows for the items, one streaming pass), `score.py` (layer-streaming multi-stream
  scorer, resumable per chunk/4 layers), `analyze.py` (paired bootstrap + exact McNemar + claim rule).
- `quant.py` (RTN / GPTQ codes, g32/g64), `sweep.py` (held-out quantiser sweep), `build_cand.py` (alloc + build).
- `chain.sh` the running pipeline (log `chain.log`; relaunch with `bash /workspace/tools/bg.sh notes/shrink/chain.out "bash notes/shrink/chain.sh"`).

## English-only findings (english/analysis.json)
- Vocabulary: tokens seen >= 1x in 176M English text+code+chat tokens, + 256 byte tokens + 276 specials, closed under BPE
  intermediates -> **128,452 of 248,320 ids kept** (min2: 112,375). Held-out English tokens hitting a dropped id: 0.020%
  (min2 0.033%); benchmark prompts: 0.002% (20 of 14,523 items tokenise differently with the pruned tokenizer; lossless).
  Output side on the eval text (dsq163 ref log-probs): mean softmax mass on dropped ids 0.12%, argmax dropped at 1/2202
  positions. Saves **0.52 GB** (embed + lm_head q8 1.08 -> 0.56 GB) and halves the lm_head read per token.
  Engine: keep original ids (PLE hash needs them), store embed/head rows compacted with an id->row map; softmax over
  kept rows only = renormalised by construction.
- **PLE is NOT a per-token table**: it is 16 hashed n-gram tables (8 heads x 2-gram + 8 heads x 3-gram, ~10.0M rows each,
  160,003,086 rows x 128). Vocabulary pruning removes no PLE rows. Pruning rows English never hits: 87.4% of rows are hit
  at least once by 176M English tokens (3-gram heads 99.7%, 2-gram 75%), held-out hit coverage 99.13%. Keeping rows hit
  >= 1x saves 12.6% of the table (q8 21.76 -> 19.02 GB; q4s 10.07; q3s 7.83), >= 2x saves 23% at 98.0% coverage. More
  corpus would push the hit fraction towards 100%: the hash spreads English over the whole table. The real PLE lever is
  bits (q8 -> q4s/q3s), not English.
- Routing frequencies on English (english/routing_stability.json, English calib 10,759 tokens): no expert is unused
  (0-2 never-routed per layer), the busiest 32 of 256 experts take 29-40% of routed slots. But per-expert shares are
  **topic-dependent**: counts correlate only 0.16-0.59 between the two halves of the calibration set (different
  documents) and -0.01..0.19 with the older English calibration set, vs 0.99 between interleaved tokens of the same
  documents; the 64 experts rarest in one half still carry 12-18% of the traffic in the other half (25% = uniform).
  So "rare on English" is a weak signal: the allocation shrinks each expert's share toward uniform (ALPHA = 0.4) and
  never deletes experts. Deleting experts would need the benchmark to show no loss; not attempted.

## Size table (sizes.md)
| config | experts | dense | PLE | vocab | total GB |
|---|---|---|---|---|---|
| current d16 | q8 (8.5 b) | BF16 | q8, all rows | 248,320 | 61.6 |
| C35 | mixed 4/5/6 avg 5.0 b, GPTQ | BF16 | q4s, rows hit>=1 | 128,452 | 35.3 |
| **C29 (first candidate)** | mixed 3/4/5/6 avg 4.0 b, GPTQ | BF16 | q3s, rows hit>=1 | 128,452 | 29.1 |
| C22 | 3-bit g64 avg 3.25 b | q8 (unverified) | 2-bit g32, rows hit>=1 | 112,375 | 21.6 |

## Quantiser sweep (sweep.json; held-out last third of the English calib, 8 experts/layer, expert-output rel. error)
| layer | rtn3 | gptq3 | gptq3 g64 | rtn4 | gptq4 | gptq5 | gptq6 |
|---|---|---|---|---|---|---|---|
| 0 | .0355 | .0245 | .0300 | .0088 | .0060 | .0015 | .0004 |
| 10 | .0610 | .0585 | .0705 | .0149 | .0145 | .0036 | .0009 |
| 20 | .0689 | .0760 | .0911 | .0172 | .0188 | .0046 | .0012 |
| 30 | .0712 | .0766 | .0915 | .0179 | .0190 | .0047 | .0012 |
| 39 | .0649 | .0502 | .0640 | .0166 | .0128 | .0032 | .0008 |
(all 9 layers in sweep.json). GPTQ (layer-covariance prior N0=512) cuts error 20-31% in layers 0-5 and 35-39, ~break-even
at 10-15, and is 7-10% WORSE in 20-30 (overfits the ~300 tokens/expert) -> build picks GPTQ or RTN per layer from the
nearest swept layer. Group 64 at 3 bits: 1.23x the g32 error for 0.25 bit less - about break-even per byte; C29 keeps g32.
Each bit ~4x error (3->4: 4.0x, 4->5: 4.0x, 5->6: 4.0x).

## C29 allocation (weights/shrink/c29/alloc.json)
Experts 16.11 GB: 5,123 experts 3-bit, 5,105 4-bit, 12 5-bit (avg 3.50 code bits + 0.5 scale = 4.00 b). 3-bit experts carry
24.6% of English routed slots. 96 of 10,240 experts never routed on the English calib (kept, 3-bit). Caveat: the
allocation uses relative expert-output error x shrunk routing share, with no measured end-to-end layer importance
(only a 1.5x weight on layers 0,1,38,39) - a heuristic; the benchmark is the judge. Layer 0 ends up mostly 3-bit because
its relative error is lowest.

## Pipeline state (chain.log)
- 01:21 bench_plecache done (2,405,169 rows). 01:38 smoke ok (with fixes, see harness). 01:48 calib_plecache done.
- 02:32 calib_en done (10,759 tokens, PPL 4.566, 36 min). 02:42 sweep done. 02:43 alloc_c29 done.
- 02:43 build_c29 running (attempt 2: attempt 1 was stopped by hand after the sweep showed GPTQ hurts layers 20-30, to
  apply the per-layer method choice). L0 took 236 s (GPTQ); ETA all 40 layers ~05:00 GMT 2027-01-01. Spot check: L0
  expert 0/5 3-bit codes in [-4,3], weight rel. MSE 4.5% (expected for 3-bit GPTQ).
- then bench_run1 (orig + c29, 2,572 MC + 250 GSM8K items) starts automatically: ETA ~2.6-3.0 days -> results around
  2027-01-04 GMT, then analyze.py writes bench/run1/analysis_c29.json (verdict by the pre-registered rule).
- Check after the first chunk (~3.5 h into run1): orig accuracy on those items and letter_mass (should be high); if
  letter mass is tiny the prompt format needs a fix before spending the remaining days.
- Dense BF16 vs q8 per component was NOT re-verified (sim_q8c never ran); C29/C35 keep dense BF16, only C22 assumes q8.


## Re-abliteration verdict (step 2)
- Stock `Qwen/Qwen4-35B-A3B` is public and ungated (HF API `gated: false`) and is already on disk (weights/qwen4, 33 shards,
  byte-identical to the 16 shared dsq163 shards), so no download is needed.
- dsq163 is *already* a norm-preserving biprojected-style abliteration (its card: FP32 row-norm-preserving removal of two
  refusal subspaces, refusal vectors orthogonalised against the top-16 SVD directions of reasoning/instruction/writing
  activations, edits limited to layers 8-34, lm_head/PLE/MTP untouched) and reports MMLU-Pro 52.38% = stock 52.38%
  (n=210), IFEval +3 pp. Independent tests of other Qwen4 abliterations: GSM8K +0.4 pp (p=0.83), MMLU −0.7 pp (p=0.31)
  (tokenwatt.io, 2026-12-11). Our own eval text: dsq163 PPL 2.6372 vs stock 2.6218 (+0.6%).
  -> there is essentially no "abliteration tax" left to refund. grimjim's MPOA gains (Gemma-3-12B NatInt above base)
  came from replacing a damaging conventional abliteration; dsq163 already uses that family.
- Feasible on this box (CPU only): refusal/harmless direction measurement = ~512 short prompts (~25k tokens) through the
  stock model with the layer-streaming reference (~2 h), weight edit of o_proj/out_proj + 27x256 expert down_proj rows
  (~1 h), but verifying refusals needs free generation (slow here: hours per 100 prompts) and the benchmark pass costs
  ~1.3 days per model. Expected benchmark gain over dsq163: ~0 (odds of a significant gain < 5%). **Not worth the CPU time;
  not started.**
- Inference-time levers: MTP/speculation is exact (no score change); greedy is already best for these scores; thinking ON
  raises scores for *both* models equally (a usage setting, not a model gain) - benchmark compares thinking OFF for both.
  No honest training-free lever found that would make the small model beat the original.

## Benchmark harness (step 3)
- Items (bench/items.jsonl): prompts rendered by the official encoder with reasoning_effort "off" (system line
  "Reasoning effort is set to off.", assistant prefilled `<think></think>`; the trained format puts the answer directly
  after `</think>`). MC: "Reply with only the letter" + lettered options; score = argmax of the full-softmax
  log-probs restricted to the option letters at the first answer position (also logs the letter mass). GSM8K: the
  reference solution (calculator annotations removed, "The answer is N.") as the assistant turn; score = total NLL.
- Selection (pre-registered before any result): first 1,400 MMLU-Pro + all 1,172 ARC-Challenge + first 250 GSM8K items
  of the fixed random order (seed 1234) -> 2,572 MC items + 250 NLL items, ~503k tokens.
- Cost (measured on this box): ~5.6 ms per token per layer per stream (English calib pass: 10,759 tokens, 47-75 s per
  layer incl. ~15 s weight read) -> ~0.22 s/token/stream for 40 layers; candidate stream ~+10% (dequant, fake PLE/head);
  weight reads ~25 s per layer per 24k-token chunk. Projection for run1 (orig + c29 in one pass): ~503k x 0.47 s +
  21 chunks x 40 layers x 25 s ~= 2.6-3.0 days. Each further candidate alone (orig results reused): ~1.4 days.
- Power: pooled n = 2,572 gives a 95% half-width of ~0.8 / 0.95 / 1.1 / 1.2 pp for discordance rates 4 / 6 / 8 / 10%.
  So "≥ original" (lower bound ≥ -1.0 pp) needs an observed difference of about -0.2..+0.2 pp or better, and "higher"
  needs about +0.8..+1.2 pp. Interim looks are diagnostics only (no early claims).
- Smoke test 2027-01-01 01:38 (2 layers, 10 items): pipeline runs end to end, every PLE row of the real positions is in
  the cache; fixed: padded positions hash to rows outside the cache (now read as zeros, counted), chunk-local PLE rows
  (memmap page faults on JuiceFS were 100x slower).

## VM resets when idle (found 2027-01-01 04:42 GMT) — IMPORTANT
The sandbox VM is reset when no agent is running: at 04:42 uptime was 1 min, and build_c29 had stopped after L1
(02:52 GMT), exactly when the last agent ended. Files under the project persist; processes do not. **Long jobs only
progress while an agent is alive** — an agent must launch chain.sh and keep itself running (wait in <=1200 s chunks).
Every stage is resumable (build_c29 writes L{l}.pt atomically via .tmp + rename; score.py resumes per chunk/4 layers).
- 04:44 chain.sh patched: smoke test is skipped when `bench/smoke.ok` exists (smoke passed at 01:38; its output dir was
  not kept, so the chain tried to re-run it on relaunch).

## Keep-alive log (build_c29)
- 05:04 GMT: L0-L5 done (L2 267 s, L3 267 s, L4 260 s, L5 269 s; GPTQ layers, 2 CPUs). Peak RSS ~5.5 GB of 7.7.
- 05:22 GMT: L0-L9 done (L6 269, L7 286, L8 262, L9 274 s). Mean ~269 s/layer -> L10-L39 ~2.2 h more.

## 2027-01-01 05:42 GMT decision (pre-registered before any C29 benchmark data)
User declined GitHub Actions and prefers not to use their PC. Compute stays on this box.
Sequential look added to cut time: after 50% of items (paired, same order: interleave MMLU-Pro/ARC/GSM8K chunks), compute pooled
difference (C29 - original) with a 99% CI (Pocock-style stricter bound for the interim look). If the 99% upper bound < -1.0 pp,
stop early: C29 falls short, start C35. Otherwise run to 100% and apply the original rule with 95% CI. No early "pass" claims.
- 05:58 GMT: L0-L17 done (L10 264, L11 264, L12 288, L13 260, L14 266, L15 265, L16 273, L17 274 s). ~269 s/layer steady; no restarts needed.
