"""Per-layer quantiser sweep on the English calibration dumps (DUMPX from qwen4_ref.py calib).
Hessians from the first 2/3 of the calibration tokens, errors on the held-out last 1/3 (expert output
y = down(silu(g)*u), both halves quantised; relative squared error). Also records per-expert routing counts.
  sweep.py <dumpdir> <out.json> <layers comma> [nexp=8]
Schemes via SCHEMES env, e.g. rtn:3:32,gptq:3:32,gptq:3:64,rtn:4:32,gptq:4:32,gptq:5:32,gptq:6:32 (method:bits:G);
GPTQ Hessian prior: H_e = (X_e^T X_e + N0 * C_layer) / (n_e + N0), C_layer = layer-wide input covariance (N0 env, 512)."""
import sys, os, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import quant as Q
from gptq_layers_ckpt import Ckpt  # minimal BF16 reader (copied from work/trackb/gptq_layers.py)
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
dump, outp = sys.argv[1], sys.argv[2]
layers = [int(x) for x in sys.argv[3].split(",")]
nexp = int(sys.argv[4]) if len(sys.argv) > 4 else 8
LM = "model.language_model"
ck = Ckpt(os.environ.get("WDIR", "/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281/weights/qwen4-dsq163"))
N0 = float(os.environ.get("N0", "512"))
DAMP = float(os.environ.get("DAMP", "0.05"))
SCHEMES = [s.split(":") for s in os.environ.get("SCHEMES", "rtn:3:32,gptq:3:32,gptq:3:64,rtn:4:32,gptq:4:32,gptq:5:32,gptq:6:32").split(",")]
res = json.load(open(outp)) if os.path.exists(outp) else {}
for l in layers:
    if str(l) in res:
        continue
    t0 = time.time()
    d = torch.load(os.path.join(dump, f"L{l}.pt"))
    xall, off, tok, hh = d["xall"].float(), d["off"], d["tok"].long(), d["h"].float()
    S = xall.shape[0]
    Str = (2 * S) // 3
    C = xall[:Str].T @ xall[:Str] / Str
    cnt = (off[1:] - off[:-1])
    order = torch.argsort(cnt, descending=True)
    pick = order[torch.linspace(0, len(order) * 3 // 4, nexp).long()]
    gu_all = ck.experts(f"{LM}.layers.{l}.mlp.experts.gate_up_proj", pick.tolist())
    dn_all = ck.experts(f"{LM}.layers.{l}.mlp.experts.down_proj", pick.tolist())
    acc = {":".join(s): dict(gu=[0., 0.], dn=[0., 0.], y=[0., 0.]) for s in SCHEMES}
    es = pick.tolist()
    Wg = torch.stack([gu_all[e].float() for e in es])
    Wd = torch.stack([dn_all[e].float() for e in es])
    Hg, Hd, tests = [], [], []
    I = torch.eye(hh.shape[1])
    for e in es:
        sl = slice(int(off[e]), int(off[e + 1]))
        te, he = tok[sl], hh[sl]
        tr = te < Str
        X, Hx = xall[te[tr]], he[tr]
        n = float(tr.sum())
        md = (Hx ** 2).sum() / max(1, Hx.numel()) if tr.any() else torch.tensor(1.0)
        Hg.append((X.T @ X + N0 * C) / (n + N0))
        Hd.append((Hx.T @ Hx + N0 * md * I) / (n + N0))
        tests.append((xall[te[~tr]], he[~tr]))
    Hg, Hd = torch.stack(Hg), torch.stack(Hd)
    for s in SCHEMES:
        m, bits, G = s[0], int(s[1]), int(s[2])
        if m == "rtn":
            qg, dg = Q.rtn_codes(Wg, torch.diagonal(Hg, dim1=1, dim2=2), bits, G)
            qd, dd = Q.rtn_codes(Wd, torch.diagonal(Hd, dim1=1, dim2=2), bits, G)
        else:
            qg, dg = Q.gptq_codes(Wg, Hg, bits, G, DAMP)
            qd, dd = Q.gptq_codes(Wd, Hd, bits, G, DAMP)
        Qg, Qd = Q.dequant(qg, dg, G), Q.dequant(qd, dd, G)
        a = acc[":".join(s)]
        for j, (Xt, ht) in enumerate(tests):
            if len(Xt) == 0:
                continue
            gu_r, gu_q = Xt @ Wg[j].T, Xt @ Qg[j].T
            dn_r, dn_q = ht @ Wd[j].T, ht @ Qd[j].T
            g, u = gu_q.chunk(2, -1)
            y_q = (torch.nn.functional.silu(g) * u) @ Qd[j].T
            g, u = gu_r.chunk(2, -1)
            y_r = (torch.nn.functional.silu(g) * u) @ Wd[j].T
            for key, (q, r) in (("gu", (gu_q, gu_r)), ("dn", (dn_q, dn_r)), ("y", (y_q, y_r))):
                a[key][0] += float(((q - r) ** 2).sum()); a[key][1] += float((r ** 2).sum())
        print(f"L{l} {':'.join(s)} y {a['y'][0] / max(a['y'][1], 1e-30):.6f} {time.time() - t0:.0f}s", flush=True)
    res[str(l)] = {k: {kk: vv[0] / max(vv[1], 1e-30) for kk, vv in v.items()} for k, v in acc.items()}
    res[str(l)]["_experts"] = es
    res[str(l)]["_counts"] = cnt.tolist()
    res[str(l)]["_tokens"] = S
    json.dump(res, open(outp + ".tmp", "w"), indent=1)
    os.replace(outp + ".tmp", outp)
    print(f"L{l} done {time.time() - t0:.0f}s", flush=True)
