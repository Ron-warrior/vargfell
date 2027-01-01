"""Expert quantisers for the shrink candidates: symmetric b-bit codes (q in [-2^(b-1), 2^(b-1)-1], w = d*q),
one f16 scale d per G consecutive inputs (G = 32 -> b + 0.5 bit/weight, G = 64 -> b + 0.25).
  rtn_codes(W, imp, bits, G)        weighted scale search (quant.rs q*s style), no error feedback
  gptq_codes(W, H, bits, G, damp)   GPTQ/OBQ: column-wise rounding with error pushed onto later columns
                                    (Cholesky of H^-1, lazy 128-column blocks); each group's scale is chosen
                                    from the error-updated weights (same weighted search, weights = diag H)
All take batches W [B, n, k] (f32) and return (codes int8 [B,n,k], scales f16 [B,n,k/G]).
Derived from work/trackb/gptq.py (same algorithm, which only returned dequantised weights)."""
import torch

F16 = lambda x: x.half().float()


def _scale_search(Wg, imp, bits):
    """Wg [R, G] -> best f16 scale [R,1] under weighted squared error (imp [R,G] importance)."""
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if bits == 8:
        return F16(Wg.abs().amax(-1, keepdim=True) / 127.0)
    sigma2 = 2.0 * (Wg * Wg).mean(-1, keepdim=True)
    wt = imp * torch.sqrt(sigma2 + Wg * Wg)
    ia = Wg.abs().argmax(-1, keepdim=True)
    amax = torch.gather(Wg, -1, ia)
    ok = amax != 0
    amax_s = torch.where(ok, amax, torch.ones_like(amax))
    bd = torch.zeros_like(amax)
    be = torch.full_like(amax, float("inf"))
    for i in range(-6, 7):
        d0 = amax_s / (qmin + 0.1 * i)
        q = (Wg / d0).round().clamp(qmin, qmax)
        sxq = (wt * Wg * q).sum(-1, keepdim=True)
        sqq = (wt * q * q).sum(-1, keepdim=True)
        for d in (d0, sxq / sqq.clamp_min(1e-30)):
            dr = F16(d)
            idv = torch.where(dr != 0, 1.0 / dr, torch.zeros_like(dr))
            r = dr * (Wg * idv).round().clamp(qmin, qmax) - Wg
            e = (wt * r * r).sum(-1, keepdim=True)
            better = ok & (dr != 0) & torch.isfinite(dr) & (sqq > 0) & (e < be)
            bd = torch.where(better, dr, bd)
            be = torch.where(better, e, be)
    return bd


def _lims(bits):
    return (-127, 127) if bits == 8 else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)


@torch.no_grad()
def rtn_codes(W, imp, bits, G=32):
    """W [B,n,k], imp [B,k] (diag H / imatrix)."""
    B, n, k = W.shape
    Wg = W.reshape(B * n * (k // G), G)
    im = imp.reshape(B, 1, k // G, G).expand(B, n, k // G, G).reshape(-1, G)
    d = _scale_search(Wg, im, bits)
    lo, hi = _lims(bits)
    idv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = (Wg * idv).round().clamp(lo, hi)
    return q.to(torch.int8).reshape(B, n, k), d.half().reshape(B, n, k // G)


def _hinv_chol(H, damp):
    B, k, _ = H.shape
    H = H.clone()
    dg = torch.diagonal(H, dim1=1, dim2=2)
    dead = dg <= 0
    dg[dead] = 1.0
    H += damp * dg.mean(1)[:, None, None] * torch.eye(k, dtype=H.dtype)
    L = torch.linalg.cholesky(H)
    Hi = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hi, upper=True), dead


@torch.no_grad()
def gptq_codes(W, H, bits, G=32, damp=0.05, bs=128):
    B, n, k = W.shape
    U, dead = _hinv_chol(H.double(), damp)
    U = U.float()
    imp_all = torch.diagonal(H, dim1=1, dim2=2).float().clamp_min(1e-12)
    W = W.clone()
    W.masked_fill_(dead[:, None, :], 0.0)
    Qc = torch.zeros(B, n, k, dtype=torch.int8)
    D = torch.zeros(B, n, k // G, dtype=torch.float16)
    lo, hi = _lims(bits)
    for i1 in range(0, k, bs):
        i2 = min(i1 + bs, k)
        W1 = W[:, :, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        U1 = U[:, i1:i2, i1:i2]
        for g0 in range(0, i2 - i1, G):
            Wg = W1[:, :, g0:g0 + G].reshape(B * n, G)
            imp = imp_all[:, i1 + g0:i1 + g0 + G][:, None, :].expand(B, n, G).reshape(B * n, G)
            d = _scale_search(Wg, imp, bits).reshape(B, n)
            D[:, :, (i1 + g0) // G] = d.half()
            idv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
            for j in range(g0, g0 + G):
                w = W1[:, :, j]
                q = (w * idv).round().clamp(lo, hi)
                Qc[:, :, i1 + j] = q.to(torch.int8)
                e = (w - q * d) / U1[:, j, j][:, None]
                W1[:, :, j:] -= e[:, :, None] * U1[:, j, j:][:, None, :]
                E1[:, :, j] = e
        if i2 < k:
            W[:, :, i2:] -= torch.bmm(E1, U[:, i1:i2, i2:])
    return Qc, D


def dequant(q, d, G=32):
    sh = q.shape
    return (q.float().reshape(*sh[:-1], sh[-1] // G, G) * d.float()[..., None]).reshape(sh)
