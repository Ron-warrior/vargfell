#!/usr/bin/env python3
"""Paired comparison of a candidate vs the original on the items both have scored.
  analyze.py <run_dir> [--base orig] [--cand c29] [--boot 10000]
MC benchmarks (MMLU-Pro, ARC-Challenge): accuracy, paired difference, exact McNemar p, stratified paired bootstrap
95% CI; pooled MC difference is item-weighted over both benchmarks (bootstrap resamples within each benchmark).
GSM8K: per-item difference in the reference solution's total NLL (nats; same text, so comparable even where the
pruned tokenizer splits it differently), bootstrap CI and sign-test p.
Pre-registered claim rule: ">= original" only if the pooled lower 95% bound of (cand - orig) >= -1.0 pp AND no
benchmark is significantly worse (McNemar p < 0.05 against the candidate / GSM8K NLL CI above 0);
"higher" only if the pooled lower bound > 0 and no benchmark significantly worse. Otherwise: not shown."""
import json, sys, math, os
import numpy as np
from math import comb


def load(p):
    d = {}
    if os.path.exists(p):
        for line in open(p):
            o = json.loads(line)
            d[o["id"]] = o
    return d


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    run = sys.argv[1]
    a = sys.argv[2:]
    arg = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    base, cand, B = arg("--base", "orig"), arg("--cand", "c29"), int(arg("--boot", "10000"))
    O, C = load(os.path.join(run, f"{base}.jsonl")), load(os.path.join(run, f"{cand}.jsonl"))
    ids = [i for i in O if i in C]
    rng = np.random.default_rng(0)
    out = {"base": base, "cand": cand, "n_common": len(ids), "benchmarks": {}}
    mc_sets = {}
    for bench in ("mmlu_pro", "arc_challenge"):
        it = [i for i in ids if O[i]["bench"] == bench]
        if not it:
            continue
        o = np.array([O[i]["correct"] for i in it]); c = np.array([C[i]["correct"] for i in it])
        d = c - o
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
        b_, c_ = int(((o == 1) & (c == 0)).sum()), int(((o == 0) & (c == 1)).sum())
        p = mcnemar_exact(b_, c_)
        agree = float(np.mean([O[i]["pred"] == C[i]["pred"] for i in it]))
        out["benchmarks"][bench] = {"n": len(it), "acc_base": float(o.mean()), "acc_cand": float(c.mean()), "diff_pp": 100 * float(d.mean()),
                                    "ci95_pp": [100 * float(np.quantile(bs, .025)), 100 * float(np.quantile(bs, .975))],
                                    "base_only_right": b_, "cand_only_right": c_, "discordant_frac": (b_ + c_) / len(it),
                                    "mcnemar_p": p, "significantly_worse": bool(p < 0.05 and c_ < b_),
                                    "pred_agreement": agree,
                                    "letter_mass_base": float(np.mean([O[i]["letter_mass"] for i in it])),
                                    "letter_mass_cand": float(np.mean([C[i]["letter_mass"] for i in it]))}
        mc_sets[bench] = d
    if mc_sets:
        allD = np.concatenate(list(mc_sets.values()))
        bs = []
        for _ in range(B):
            s = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in mc_sets.values()])
            bs.append(s.mean())
        bs = np.array(bs)
        out["pooled_mc"] = {"n": int(len(allD)), "diff_pp": 100 * float(allD.mean()),
                            "ci95_pp": [100 * float(np.quantile(bs, .025)), 100 * float(np.quantile(bs, .975))]}
    it = [i for i in ids if O[i]["bench"] == "gsm8k"]
    if it:
        d = np.array([C[i]["nll_sum"] - O[i]["nll_sum"] for i in it])
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        out["benchmarks"]["gsm8k_ref_nll"] = {"n": len(it), "nll_base_per_item": float(np.mean([O[i]["nll_sum"] for i in it])),
                                              "nll_cand_per_item": float(np.mean([C[i]["nll_sum"] for i in it])),
                                              "diff_nats_per_item": float(d.mean()),
                                              "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                              "sign_test_p": mcnemar_exact(pos, neg),
                                              "nll_per_token_base": float(sum(O[i]["nll_sum"] for i in it) / sum(O[i]["n_tok"] for i in it)),
                                              "significantly_worse": bool(np.quantile(bs, .025) > 0)}
    worse = [k for k, v in out["benchmarks"].items() if v.get("significantly_worse")]
    lb = out.get("pooled_mc", {}).get("ci95_pp", [None])[0]
    if lb is None:
        verdict = "no data"
    elif lb > 0 and not worse:
        verdict = "HIGHER than original (pre-registered rule met)"
    elif lb >= -1.0 and not worse:
        verdict = ">= original within 1.0 pp (pre-registered rule met); not shown higher"
    else:
        verdict = "NOT shown >= original" + (f" (significantly worse on {worse})" if worse else f" (pooled lower bound {lb:.2f} pp < -1.0)")
    out["verdict"] = verdict
    out["significantly_worse_on"] = worse
    json.dump(out, open(os.path.join(run, f"analysis_{cand}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
