"""Build a shrink candidate's routed experts: per-expert bit allocation by English routing frequency, then
GPTQ (or RTN) codes per layer. Resumable per layer. Low memory (one layer at a time, batches of 8 experts).

  build_cand.py alloc <name> --budget-gb 16.1 [--bits 3,4,5,6] [--G 32] [--sweep notes/shrink/sweep.json]
  build_cand.py build <name>
Inputs: English calibration dumps notes/shrink/calib_en/dump/L{l}.pt (qwen4_ref.py calib, DUMPX), BF16 experts from
weights/qwen4-dsq163. Output: weights/shrink/<name>/alloc.json, L{l}.pt {gu_q,gu_d,dn_q,dn_d (int8 codes / f16
scales), G, bits [E]}, build.log lines. Sizes count packed bits: params * (bits + 16/G) / 8.

Allocation: cost(l,e,b) = w_l * f_le * y_l(b); f_le = share of layer l's routed (token, slot) assignments on the
English calibration set; y_l(b) = held-out relative expert-output error at b bits (sweep.json, nearest swept layer,
best of rtn/gptq); w_l = 1.5 for layers 0,1,38,39 else 1. Greedy upgrades from the lowest bit width by best
cost decrease per byte until the budget. f_le is shrunk toward uniform (ALPHA=0.4 empirical share) because
English routing shares are topic-dependent. No expert is deleted."""
import sys, os, json, time, math
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quant as Q
from gptq_layers_ckpt import Ckpt
R0 = "/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281"
DUMP = f"{R0}/notes/shrink/calib_en/dump"
LM = "model.language_model"
E, HID, INTER, NL = 256, 2048, 512, 40
P_EXP = 3 * HID * INTER  # params per expert (gate_up + down)
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
ALPHA = float(os.environ.get("ALPHA", "0.4"))  # weight of the empirical English routing share (rest uniform)


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def counts():
    out = []
    for l in range(NL):
        d = torch.load(os.path.join(DUMP, f"L{l}.pt"))
        off = d["off"]
        out.append((off[1:] - off[:-1]).double())
    return out


def alloc(name, budget_gb, bits, G, sweep_path):
    sw = json.load(open(sweep_path))
    swl = sorted(int(k) for k in sw)
    def y(l, b):
        k = str(min(swl, key=lambda s: abs(s - l)))
        c = [v["y"] for s, v in sw[k].items() if not s.startswith("_") and s.split(":")[1] == str(b) and s.split(":")[2] == str(G)]
        if c:
            return min(c)
        # extrapolate 4x MSE per bit from the nearest measured width
        have = [(int(s.split(":")[1]), v["y"]) for s, v in sw[k].items() if not s.startswith("_") and s.split(":")[2] == str(G)]
        bb, yy = min(have, key=lambda t: abs(t[0] - b))
        return yy * 4.0 ** (bb - b)
    cnt = counts()
    w = [1.5 if l in (0, 1, 38, 39) else 1.0 for l in range(NL)]
    bits = sorted(bits)
    cur = [[bits[0]] * E for _ in range(NL)]
    size = lambda b: P_EXP * (b + 16.0 / G) / 8
    total = NL * E * size(bits[0])
    budget = budget_gb * 1e9
    import heapq
    heap = []
    def push(l, e):
        b = cur[l][e]
        i = bits.index(b)
        if i + 1 >= len(bits):
            return
        nb = bits[i + 1]
        # routing shares are topic-dependent (english/routing_stability.json: per-expert counts correlate only
        # 0.16-0.59 between different documents, 0.99 within the same documents), so shrink toward uniform
        f = ALPHA * float(cnt[l][e] / cnt[l].sum()) + (1 - ALPHA) / E
        gain = w[l] * f * (y(l, b) - y(l, nb))
        heapq.heappush(heap, (-gain / (size(nb) - size(b)), l, e, nb))
    for l in range(NL):
        for e in range(E):
            push(l, e)
    while heap:
        g, l, e, nb = heapq.heappop(heap)
        if cur[l][e] >= nb:
            continue
        extra = size(nb) - size(cur[l][e])
        if total + extra > budget:
            continue
        total += extra
        cur[l][e] = nb
        push(l, e)
    hist = {b: sum(r.count(b) for r in cur) for b in bits}
    avg = sum(b * n for b, n in hist.items()) / (NL * E)
    # share of routed assignments per width
    share = {b: float(sum(cnt[l][e] for l in range(NL) for e in range(E) if cur[l][e] == b) / sum(c.sum() for c in cnt)) for b in bits}
    out = {"name": name, "G": G, "bits_choices": bits, "budget_gb": budget_gb, "experts_gb": round(total / 1e9, 3),
           "avg_code_bits": round(avg, 3), "avg_bits_incl_scales": round(avg + 16.0 / G, 3), "hist": hist,
           "routed_share_by_bits": share, "alpha_routing_shrink": ALPHA, "bits": cur, "sweep": sweep_path,
           "english_routing": {"calib_tokens": int(cnt[0].sum() // 8),
                               "never_routed_experts": int(sum(int((c == 0).sum()) for c in cnt)),
                               "top32_share_mean": float(sum(float(torch.sort(c, descending=True).values[:32].sum() / c.sum()) for c in cnt) / NL)}}
    d = f"{R0}/weights/shrink/{name}"
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(f"{d}/alloc.json", "w"))
    log(json.dumps({k: v for k, v in out.items() if k != "bits"}))


def build(name):
    d = f"{R0}/weights/shrink/{name}"
    A = json.load(open(f"{d}/alloc.json"))
    G = A["G"]
    N0, DAMP = float(os.environ.get("N0", "512")), float(os.environ.get("DAMP", "0.05"))
    gptq_min = int(os.environ.get("RTN_FROM_BITS", "7"))  # widths >= this use RTN (GPTQ below)
    ck = Ckpt(f"{R0}/weights/qwen4-dsq163")
    sw = json.load(open(A["sweep"]))
    swl = sorted(int(k) for k in sw)
    def use_gptq(l, b):
        """held-out sweep: GPTQ wins in early/late layers, loses ~7-10% in layers 20-30 -> per-layer choice
        (nearest swept layer; widths without an RTN measurement follow the 4-bit decision)."""
        k = str(min(swl, key=lambda s: abs(s - l)))
        bb = b if f"rtn:{b}:{G}" in sw[k] else 4
        return sw[k][f"gptq:{bb}:{G}"]["y"] < sw[k][f"rtn:{bb}:{G}"]["y"]
    for l in range(NL):
        outp = f"{d}/L{l}.pt"
        if os.path.exists(outp):
            continue
        t0 = time.time()
        dm = torch.load(os.path.join(DUMP, f"L{l}.pt"))
        xall, off, tok, hh = dm["xall"].float(), dm["off"], dm["tok"].long(), dm["h"].float()
        C = xall.T @ xall / xall.shape[0]
        gu = ck.get(f"{LM}.layers.{l}.mlp.experts.gate_up_proj")  # BF16 [E, 2I, H]
        dn = ck.get(f"{LM}.layers.{l}.mlp.experts.down_proj")     # BF16 [E, H, I]
        gu_q = torch.zeros(gu.shape, dtype=torch.int8); dn_q = torch.zeros(dn.shape, dtype=torch.int8)
        gu_d = torch.zeros(E, gu.shape[1], gu.shape[2] // G, dtype=torch.float16)
        dn_d = torch.zeros(E, dn.shape[1], dn.shape[2] // G, dtype=torch.float16)
        bl = A["bits"][l]
        I = torch.eye(INTER)
        for b in sorted(set(bl)):
            es = [e for e in range(E) if bl[e] == b]
            for i in range(0, len(es), 8):
                bt = es[i:i + 8]
                Hg, Hd = [], []
                for e in bt:
                    sl = slice(int(off[e]), int(off[e + 1]))
                    X, Hx = xall[tok[sl]], hh[sl]
                    n = float(X.shape[0])
                    md = (Hx ** 2).sum() / max(1, Hx.numel()) if n > 0 else torch.tensor(float((hh ** 2).mean()))
                    Hg.append((X.T @ X + N0 * C) / (n + N0))
                    Hd.append((Hx.T @ Hx + N0 * md * I) / (n + N0))
                Hg, Hd = torch.stack(Hg), torch.stack(Hd)
                Wg = gu[bt].float(); Wd = dn[bt].float()
                if b >= gptq_min or not use_gptq(l, b):
                    qg, dg = Q.rtn_codes(Wg, torch.diagonal(Hg, dim1=1, dim2=2), b, G)
                    qd, dd = Q.rtn_codes(Wd, torch.diagonal(Hd, dim1=1, dim2=2), b, G)
                else:
                    qg, dg = Q.gptq_codes(Wg, Hg, b, G, DAMP)
                    qd, dd = Q.gptq_codes(Wd, Hd, b, G, DAMP)
                gu_q[bt], gu_d[bt], dn_q[bt], dn_d[bt] = qg, dg, qd, dd
        torch.save({"gu_q": gu_q, "gu_d": gu_d, "dn_q": dn_q, "dn_d": dn_d, "G": G, "bits": bl}, outp + ".tmp")
        os.replace(outp + ".tmp", outp)
        log(f"L{l} built in {time.time() - t0:.0f}s bits hist { {b: bl.count(b) for b in sorted(set(bl))} } method { {b: ('gptq' if use_gptq(l, b) else 'rtn') for b in sorted(set(bl))} }")
        del gu, dn, gu_q, dn_q, dm, xall, hh
    log("build done")


if __name__ == "__main__":
    a = sys.argv[1:]
    arg = lambda k, dflt=None: a[a.index(k) + 1] if k in a else dflt
    if a[0] == "alloc":
        alloc(a[1], float(arg("--budget-gb")), [int(x) for x in arg("--bits", "3,4,5,6").split(",")], int(arg("--G", "32")),
              arg("--sweep", f"{R0}/notes/shrink/sweep.json"))
    else:
        build(a[1])
