"""English-only pruning analysis from stats.py state. Writes english/analysis.json + keep files.
Vocab: keep = tokens seen >= t times in corpus half A, all 256 single-byte tokens, all specials (>=248044),
closed under BPE intermediates (so any text whose original tokens are all kept tokenizes identically).
PLE: keep n-gram rows hit >= c times in A; coverage measured on held-out half B and on the benchmark prompts."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tok import TOK
import plehash as PH
R = PH.ROOT; ST = f"{R}/notes/shrink/english/state"; OUT = f"{R}/notes/shrink/english"
V = 248320; NB = TOK.nbase
tokA, tokB = np.load(f"{ST}/tokA.npy"), np.load(f"{ST}/tokB.npy")
ranks = TOK.ranks; inv = {v: k for k, v in ranks.items()}
def merge_tree(b):
    """all tokens created while BPE-merging the bytes b with the full ranks (tiktoken algorithm)."""
    parts = [bytes([x]) for x in b]; made = set(ranks[p] for p in parts)
    while len(parts) > 1:
        best, bi = None, -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best): best, bi = r, i
        if best is None: break
        parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]; made.add(best)
    return made
# benchmark token ids (selection never uses them; only for coverage)
bench_tok = np.zeros(V, np.int64); bench_rows = []
for line in open(f"{R}/notes/shrink/bench/items.jsonl"):
    it = json.loads(line); ids = np.array(it["ids"]); bench_tok += np.bincount(ids, minlength=V)
    bench_rows.append(PH.doc_ids(ids).ravel())
bench_rows = np.concatenate(bench_rows)
# eval-text log-probs (dsq163 BF16 reference, 2202 positions) for output-side mass on dropped tokens
def ref_lp_mass(keep_mask):
    d = f"{R}/notes/qwen4-dsq163/eval/ref_lp"
    fs = sorted([x for x in os.listdir(d) if x.endswith(".f16")], key=lambda s: int("".join(c for c in s if c.isdigit()) or 0))
    S = 2202; mass = np.zeros(S); top_dropped = np.zeros(S, bool); best = np.full(S, -np.inf); a = 0
    for f in fs:
        lp = np.fromfile(os.path.join(d, f), np.float16).astype(np.float32)
        n = lp.size // S; lp = lp.reshape(S, n); km = keep_mask[a:a + n]
        mass += np.exp(lp[:, ~km]).sum(1)
        cm = lp.max(1); upd = cm > best; best = np.where(upd, cm, best); top_dropped = np.where(upd, ~km[lp.argmax(1)], top_dropped); a += n
    assert a == V, (a, V)
    return {"mean_mass_dropped": float(mass.mean()), "p99_mass": float(np.quantile(mass, .99)), "max_mass": float(mass.max()),
            "argmax_dropped_frac": float(top_dropped.mean())}
res = {"corpus_tokens_A": int(tokA.sum()), "corpus_tokens_B": int(tokB.sum()), "done": json.load(open(f"{ST}/done.json")), "vocab": [], "ple": []}
single = [ranks[bytes([x])] for x in range(256)]
seen_any = int((tokA > 0).sum())
for t in [1, 2, 4, 8, 16]:
    base = set(np.where(tokA >= t)[0].tolist()) | set(single) | set(range(NB, V))
    keep = set(base)
    for u in list(base):
        if u < NB: keep |= merge_tree(inv[u])
    km = np.zeros(V, bool); km[list(keep)] = True
    r = {"min_count_A": t, "kept": int(km.sum()), "kept_base_tokens": int(km[:NB].sum()),
         "heldout_B_token_frac_dropped": float(tokB[~km].sum() / tokB.sum()),
         "bench_token_frac_dropped": float(bench_tok[~km].sum() / bench_tok.sum()),
         "embed_plus_head_q8_GB": round(2 * km.sum() * 2048 * 1.0625 / 1e9, 3),
         "saved_vs_full_GB": round(2 * (V - km.sum()) * 2048 * 1.0625 / 1e9, 3)}
    r.update({"eval_text_" + k: v for k, v in ref_lp_mass(km).items()})
    res["vocab"].append(r); print(r, flush=True)
    np.save(f"{OUT}/vocab_keep_min{t}.npy", np.where(km)[0].astype(np.int32))
pleA = np.fromfile(f"{ST}/pleA.u32", np.uint32); pleB = np.fromfile(f"{ST}/pleB.u32", np.uint32)
totB = pleB.sum(dtype=np.int64); bench_cnt = np.bincount(bench_rows, minlength=PH.NROWS_TOTAL)
for c in [1, 2, 3, 5, 10, 20]:
    km = pleA >= c; n = int(km.sum())
    r = {"min_hits_A": c, "rows_kept": n, "frac_rows": n / PH.NROWS_TOTAL,
         "heldout_B_hit_coverage": float(pleB[km].sum(dtype=np.int64) / totB),
         "bench_hit_coverage": float(bench_cnt[km].sum() / bench_cnt.sum()),
         "GB_q8": round(n * 128 * 1.0625 / 1e9, 2), "GB_q4s": round(n * 128 * 0.5625 / 1e9, 2), "GB_q3s": round(n * 128 * 0.4375 / 1e9, 2)}
    res["ple"].append(r); print(r, flush=True)
# per-order coverage (2-gram heads 0-7 vs 3-gram heads 8-15) at c=1
o2 = slice(0, int(PH.OFFS[8])); o3 = slice(int(PH.OFFS[8]), PH.NROWS_TOTAL)
for nm, sl in (("2gram", o2), ("3gram", o3)):
    km = pleA[sl] >= 1
    res[f"ple_{nm}_c1"] = {"frac_rows": float(km.mean()), "heldout_B_cov": float(pleB[sl][km].sum(dtype=np.int64) / pleB[sl].sum(dtype=np.int64))}
print(res.get("ple_2gram_c1"), res.get("ple_3gram_c1"))
json.dump(res, open(f"{OUT}/analysis.json", "w"), indent=1)
