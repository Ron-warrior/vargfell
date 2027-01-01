"""Size table for the shrink candidates from real tensor counts (tensor_inventory.json) and the English analysis."""
import json
R0 = "/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281"
inv = json.load(open(f"{R0}/notes/shrink/tensor_inventory.json"))["roles"]
en = json.load(open(f"{R0}/notes/shrink/english/analysis.json"))
P = {k: v["params"] for k, v in inv.items()}
experts = P["experts_gate_up_proj"] + P["experts_down_proj"]
dense = P["dense_other"] + P["shared_expert"]
small = P["router"] + P["norms_small"]
V, Hd = 248320, 2048
ple_rows = {"all": 160003584, **{f"min{r['min_hits_A']}": r["rows_kept"] for r in en["ple"]}}
vocab = {"all": V, **{f"min{r['min_count_A']}": r["kept"] for r in en["vocab"]}}
mtp_exp = 805.3e6; mtp_other = P["mtp"] - mtp_exp
GB = lambda params, bits: params * bits / 8 / 1e9
def cfg(name, exp_bits, dense_bits, ple_bits, ple_keep, vkeep, mtp_exp_bits, note):
    ple_idx = 0 if ple_keep == "all" else 160003584 / 8 / 1e9 * 1.03  # kept-row bitmap + rank table
    parts = {"experts": GB(experts, exp_bits), "dense": GB(dense, dense_bits), "router_norms": GB(small, 16),
             "embed+head": GB(2 * vocab[vkeep] * Hd, 8.5), "mtp": GB(mtp_exp, mtp_exp_bits) + GB(mtp_other, 8.5)}
    glint = sum(parts.values())
    ple = GB(ple_rows[ple_keep] * 128, ple_bits) + ple_idx
    return {"name": name, "note": note, "experts_bits": exp_bits, "dense_bits": dense_bits, "ple_bits": ple_bits, "ple_rows": ple_keep,
            "vocab": f"{vkeep} ({vocab[vkeep]:,} ids)", "parts_GB": {k: round(v, 2) for k, v in parts.items()},
            "glint_GB": round(glint, 2), "ple_GB": round(ple, 2), "total_GB": round(glint + ple, 2),
            "expert_bytes_per_token_GB": round(GB(8 * 40 * 3 * 2048 * 512, exp_bits), 3)}
rows = [
    cfg("current d16", 8.5, 16, 8.5, "all", "all", 8.5, "q8 experts, BF16 dense, q8 PLE, full vocab"),
    cfg("C35", 5.0, 16, 4.5, "min1", "min1", 8.5, "experts mixed 4/5/6-bit (avg 4.5 code bits, g32 f16 scales), GPTQ; BF16 dense; PLE q4s, English-pruned rows; vocab 128k"),
    cfg("C29 (first candidate)", 4.0, 16, 3.5, "min1", "min1", 8.5, "experts mixed 3/4/5/6-bit (avg 3.5 code bits, g32), GPTQ; BF16 dense; PLE q3s English-pruned; vocab 128k"),
    cfg("C22", 3.25, 8.5, 2.5, "min1", "min2", 4.5, "experts 3-bit g64 (+hot experts 4-bit within budget), dense q8 (unverified), PLE 2-bit g32, vocab 112k, MTP experts 4-bit; high risk"),
]
json.dump(rows, open(f"{R0}/notes/shrink/sizes.json", "w"), indent=1)
hdr = "| config | experts | dense | PLE | vocab | .glint GB | .ple GB | total GB | expert read/token |\n|---|---|---|---|---|---|---|---|---|"
lines = [hdr] + [f"| {r['name']} | {r['experts_bits']} b | {r['dense_bits']} b | {r['ple_bits']} b, rows {r['ple_rows']} | {r['vocab']} | {r['glint_GB']} | {r['ple_GB']} | **{r['total_GB']}** | {r['expert_bytes_per_token_GB']} GB |" for r in rows]
open(f"{R0}/notes/shrink/sizes.md", "w").write("\n".join(lines) + "\n\n" + "\n".join(f"- {r['name']}: {r['note']}; parts {r['parts_GB']}" for r in rows) + "\n")
print("\n".join(lines))
for r in rows: print(r["name"], r["parts_GB"])
