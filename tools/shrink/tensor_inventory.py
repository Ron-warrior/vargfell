# Reads safetensors headers of weights/qwen4-dsq163 and groups params by role. Output: tensor_inventory.json
import json, struct, os, re, collections
W = "weights/qwen4-dsq163"
idx = json.load(open(f"{W}/model.safetensors.index.json"))["weight_map"]
shapes = {}
for f in sorted(set(idx.values())):
    with open(os.path.join(W, f), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
    for k, v in h.items():
        if k != "__metadata__": shapes[k] = (v["dtype"], v["shape"])
def role(k):
    if "visual" in k or "vision" in k: return "vision"
    if k.startswith("mtp"): return "mtp"
    if "ngram_embedding.shard" in k: return "ple_table"
    if "embed_tokens" in k: return "embed"
    if k.startswith("lm_head"): return "lm_head"
    if ".mlp.experts." in k: return "experts_" + k.split(".")[-1]
    if "shared_expert." in k: return "shared_expert"
    if k.endswith(("norm.weight","A_log","dt_bias")) or "norm" in k.split(".")[-2]: return "norms_small"
    if ".mlp.gate." in k or "router" in k: return "router"
    return "dense_other"
agg = collections.defaultdict(lambda: [0, 0])
per = {}
for k, (dt, sh) in shapes.items():
    n = 1
    for s in sh: n *= s
    r = role(k); agg[r][0] += n; agg[r][1] += 1
    per[k] = [dt, sh, r]
out = {"roles": {r: {"params": p, "tensors": c, "bf16_GB": p*2/1e9} for r, (p, c) in sorted(agg.items())}, "tensors": per}
json.dump(out, open("notes/shrink/tensor_inventory.json", "w"), indent=0)
for r, v in out["roles"].items(): print(f"{r:22s} {v['params']/1e9:8.3f} G params {v['tensors']:6d} tensors {v['bf16_GB']:7.2f} GB bf16")
print("total", sum(v["params"] for v in out["roles"].values())/1e9)
