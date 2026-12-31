"""In-memory fake quantisers mirroring vargfell's Rust quantisers (qwen4/quant.rs).

All formats are row-major groups of 32 consecutive inputs:
  q8  : symmetric int8, f16 scale                         8.5 bit
  q6s : symmetric 6-bit (q-32), f16 scale, weighted search  6.5 bit
  q5a : asymmetric 5-bit (d*q+m), f16 d,m, weighted search  6.0 bit
  q4a : asymmetric 4-bit, f16 d,m, weighted search          5.0 bit
Importance (imatrix) weighting as in quant.rs: wt = imp * sqrt(2*mean(w^2) + w^2).
"""
import torch

G = 32
BITS = {"q8": 8.5, "q6s": 6.5, "q5a": 6.0, "q4a": 5.0, "q4s": 4.5, "bf16": 16.0}


def f16r(x):
    return x.half().float()


def _wt(W, imp):
    sigma2 = 2.0 * (W * W).mean(-1, keepdim=True)
    base = torch.sqrt(sigma2 + W * W)
    if imp is None:
        return base
    return imp.clamp_min(1e-12).view(1, -1, G) * base


def q8(W):
    n, k = W.shape
    Wg = W.reshape(n, k // G, G)
    d = f16r(Wg.abs().amax(-1, keepdim=True) / 127.0)
    idv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    return ((Wg * idv).round().clamp(-127, 127) * d).reshape(n, k)


def qasym(W, imp, nmax, cands=range(0, 21)):
    """llama.cpp make_qkx2-style search (quant.rs search_q4a with 15 -> nmax)."""
    n, k = W.shape
    Wg = W.reshape(n, k // G, G)
    wt = _wt(Wg, imp)
    mn = Wg.amin(-1, keepdim=True).clamp_max(0.0)
    mx = Wg.amax(-1, keepdim=True)
    rng = (mx - mn)
    ok = rng > 0
    rng_s = torch.where(ok, rng, torch.ones_like(rng))

    def err(d, m):
        d, m = f16r(d), f16r(m)
        idv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
        q = ((Wg - m) * idv).round().clamp(0, nmax)
        r = d * q + m - Wg
        return (wt * r * r).sum(-1, keepdim=True)

    bd, bm = rng / nmax, mn.clone()
    be = err(bd, bm)
    sw = wt.sum(-1, keepdim=True)
    sx = (wt * Wg).sum(-1, keepdim=True)
    for i in cands:
        iscale = (-1.0 + 0.1 * i + nmax) / rng_s
        l = (iscale * (Wg - mn)).round().clamp(0, nmax)
        sl = (wt * l).sum(-1, keepdim=True)
        sl2 = (wt * l * l).sum(-1, keepdim=True)
        sxl = (wt * l * Wg).sum(-1, keepdim=True)
        det = sw * sl2 - sl * sl
        dets = torch.where(det > 0, det, torch.ones_like(det))
        d = (sw * sxl - sx * sl) / dets
        m = (sl2 * sx - sl * sxl) / dets
        pos = m > 0
        d = torch.where(pos, sxl / sl2.clamp_min(1e-30), d)
        m = torch.where(pos, torch.zeros_like(m), m)
        valid = (det > 0) & (d > 0) & torch.isfinite(d) & ok
        e = err(d, m)
        better = valid & (e < be)
        bd = torch.where(better, d, bd)
        bm = torch.where(better, m, bm)
        be = torch.where(better, e, be)
    d, m = f16r(bd), f16r(bm)
    idv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    q = ((Wg - m) * idv).round().clamp(0, nmax)
    out = torch.where(ok, d * q + m, Wg)
    return out.reshape(n, k)


def qsym(W, imp, bits, cands=range(-9, 10)):
    """quant.rs quant_q4s_row generalised: extreme value -> qmin (+perturbations), LSQ refit."""
    n, k = W.shape
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    Wg = W.reshape(n, k // G, G)
    wt = _wt(Wg, imp)
    ia = Wg.abs().argmax(-1, keepdim=True)
    amax = torch.gather(Wg, -1, ia)
    ok = amax != 0
    amax_s = torch.where(ok, amax, torch.ones_like(amax))
    bd = torch.zeros_like(amax)
    be = torch.full_like(amax, float("inf"))

    def err(d):
        d = f16r(d)
        idv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        q = (Wg * idv).round().clamp(qmin, qmax)
        r = d * q - Wg
        return d, (wt * r * r).sum(-1, keepdim=True)

    for i in cands:
        d0 = amax_s / (qmin + 0.1 * i)
        q = (Wg / d0).round().clamp(qmin, qmax)
        sxq = (wt * Wg * q).sum(-1, keepdim=True)
        sqq = (wt * q * q).sum(-1, keepdim=True)
        for d in (d0, sxq / sqq.clamp_min(1e-30)):
            dr, e = err(d)
            valid = ok & (dr != 0) & torch.isfinite(dr) & (sqq > 0)
            better = valid & (e < be)
            bd = torch.where(better, dr, bd)
            be = torch.where(better, e, be)
    idv = torch.where(bd != 0, 1.0 / bd, torch.zeros_like(bd))
    q = (Wg * idv).round().clamp(qmin, qmax)
    return (bd * q).reshape(n, k)


def fake(fmt, W, imp=None, fast=False):
    """Quantise-dequantise W [n,k] (float32) to fmt."""
    if fmt == "bf16":
        return W
    if fmt == "q8":
        return q8(W)
    if fmt == "q6s":
        return qsym(W, imp, 6, range(-4, 5) if fast else range(-9, 10))
    if fmt == "q5s":
        return qsym(W, imp, 5, range(-4, 5) if fast else range(-9, 10))
    if fmt == "q5a":
        return qasym(W, imp, 31, range(6, 15) if fast else range(0, 21))
    if fmt == "q6a":
        return qasym(W, imp, 63, range(6, 15) if fast else range(0, 21))
    if fmt == "q4a":
        return qasym(W, imp, 15)
    if fmt == "q4s":
        return qsym(W, imp, 4, range(-4, 5) if fast else range(-9, 10))
    if fmt == "q3s":
        return qsym(W, imp, 3, range(-4, 5) if fast else range(-9, 10))
    raise ValueError(fmt)


def act_q8(x):
    """Rust Act::quantize: per token, blocks of 32, int8 symmetric, f32 scale."""
    sh = x.shape
    k = sh[-1]
    xg = x.reshape(-1, k // G, G)
    d = xg.abs().amax(-1, keepdim=True) / 127.0
    idv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    return ((xg * idv).round().clamp(-127, 127) * d).reshape(sh)
