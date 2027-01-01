"""How stable are per-expert routing frequencies on English? Counts from the English calib dump split into halves
(first/second half of the sequence = different documents) and into interleaved quarters (same documents)."""
import torch, numpy as np, json, sys, os
R0 = "/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281"
out = {}
for l in [int(x) for x in sys.argv[1].split(",")]:
    p = f"{R0}/notes/shrink/calib_en/dump/L{l}.pt"
    if not os.path.exists(p): continue
    d = torch.load(p); off = d["off"]; tok = d["tok"].long(); S = d["xall"].shape[0]
    a, b, q0, q1 = (np.zeros(256) for _ in range(4))
    for e in range(256):
        t = tok[off[e]:off[e + 1]]
        a[e] = int((t < S // 2).sum()); b[e] = int((t >= S // 2).sum()); q0[e] = int((t % 2 == 0).sum()); q1[e] = int((t % 2 == 1).sum())
    old = np.fromfile(f"{R0}/notes/qwen4-dsq163/calib/imatrix/L{l}.cnt.f32", np.float32)
    new = a + b
    rk = lambda x: np.argsort(np.argsort(x))
    out[l] = {"corr_halves": float(np.corrcoef(a, b)[0, 1]), "corr_interleaved": float(np.corrcoef(q0, q1)[0, 1]),
              "corr_vs_old_calib": float(np.corrcoef(new, old)[0, 1]),
              "bottom64_of_halfA_share_in_halfB": float(b[np.argsort(a)[:64]].sum() / b.sum()),
              "top32_share": float(np.sort(new)[::-1][:32].sum() / new.sum())}
    print(l, out[l], flush=True)
json.dump(out, open(f"{R0}/notes/shrink/english/routing_stability.json", "w"), indent=1)
