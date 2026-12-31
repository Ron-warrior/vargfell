#!/usr/bin/env python3
"""Layer-streaming reference for Qwen4-35B-A3B built from the official transformers
modeling code (transformers/models/qwen4_moe). The 114 GB BF16 checkpoint never has
to fit in RAM: one decoder layer is materialised at a time (BF16 weights, f32 math),
the whole token sequence goes through it, and the layer is dropped.

  calib : run the calibration tokens, write the expert importance matrix (imatrix)
  eval  : run the evaluation tokens through the BF16 model and (with --vargfell) through a
          second stream whose weights are dequantised from a .vgf file; write the
          reference log-probs, per-layer drift and KL / top-1 agreement
  mtp   : (part of eval) MTP head next-next-token accuracy at position t and t+1

Usage:
  PYTHONPATH=<torch>:<transformers> python3 qwen4_ref.py calib <weights> <tokens.json> <outdir>
  PYTHONPATH=...                    python3 qwen4_ref.py eval  <weights> <tokens.json> <outdir> [--vargfell f.vgf] [--dump N]
"""
import json, math, os, struct, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers import masking_utils

torch.set_grad_enabled(False)
torch.set_num_threads(int(os.environ.get("REF_THREADS", "2")))

LM = "model.language_model"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# --------------------------------------------------------------------------- checkpoint
class Ckpt:
    """Zero-copy access to BF16 safetensors shards through numpy memmaps."""

    def __init__(self, d):
        self.d = d
        self.wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}
        self.mm = {}

    def _open(self, f):
        if f not in self.mm:
            p = os.path.join(self.d, f)
            with open(p, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.hdr[f] = (json.loads(fh.read(n)), 8 + n)
            self.mm[f] = np.memmap(p, dtype=np.uint8, mode="r")
        return self.hdr[f], self.mm[f]

    def raw(self, name):
        f = self.wm[name]
        (h, base), mm = self._open(f)
        e = h[name]
        a, b = e["data_offsets"]
        return e["dtype"], e["shape"], mm[base + a: base + b]

    def has(self, name):
        return name in self.wm

    def pread(self, name, nthreads=8):
        """Read a tensor's bytes with parallel preads (JuiceFS is faster with many streams)."""
        from concurrent.futures import ThreadPoolExecutor
        f = self.wm[name]
        (h, base), _ = self._open(f)
        a, b = h[name]["data_offsets"]
        n = b - a
        out = np.empty(n, np.uint8)
        path = os.path.join(self.d, f)
        step = 4 << 20

        def job(o):
            m = min(step, n - o)
            for tries in range(30):
                fd = os.open(path, os.O_RDONLY)
                try:
                    got = 0
                    while got < m:
                        chunk = os.pread(fd, m - got, base + a + o + got)
                        if not chunk:
                            raise IOError("short read")
                        out[o + got:o + got + len(chunk)] = np.frombuffer(chunk, np.uint8)
                        got += len(chunk)
                    return
                except OSError:
                    time.sleep(0.3)
                finally:
                    os.close(fd)
            raise IOError(f"read failed {path}@{o}")

        with ThreadPoolExecutor(nthreads) as ex:
            list(ex.map(job, range(0, n, step)))
        return h[name]["dtype"], h[name]["shape"], out

    def get(self, name, dtype=torch.float32):
        if name in PREFETCHED:
            dt, shape, buf = PREFETCHED.pop(name)
        else:
            dt, shape, buf = self.pread(name) if self.raw(name)[2].size > (64 << 20) else self.raw(name)
        buf = np.array(buf) if isinstance(buf, np.memmap) else buf
        if dt == "BF16":
            t = torch.from_numpy(buf.view(np.int16)).view(torch.bfloat16).reshape(shape)
        elif dt == "F32":
            t = torch.from_numpy(buf.view(np.float32)).reshape(shape)
        elif dt == "I64":
            return torch.from_numpy(buf.view(np.int64)).reshape(shape)
        else:
            raise ValueError(f"{name}: {dt}")
        return t if dtype is None else t.to(dtype)

    def rows_bf16(self, name, rows):
        """Gather rows of a 2-D BF16 tensor without reading the rest of it."""
        f = self.wm[name]
        (h, base), _ = self._open(f)
        e = h[name]
        assert e["dtype"] == "BF16"
        k = e["shape"][1]
        rows = np.asarray(rows, dtype=np.int64)
        uniq, inv = np.unique(rows, return_inverse=True)
        start = base + e["data_offsets"][0]
        raw = par_rows(os.path.join(self.d, f), start + uniq * (k * 2), k * 2)
        r = raw.view(np.uint16).astype(np.uint32) << 16
        return torch.from_numpy(r.view(np.float32)[inv].copy())


def read_full(fd, off, size, path=None):
    """pread until `size` bytes (FUSE may return short reads); JuiceFS returns
    transient EIO under heavy load, so errors back off and retry."""
    buf = bytearray()
    errs = 0
    own = None  # a handle this call opened itself (closed again; the caller's fd is never closed here)
    try:
        while len(buf) < size:
            try:
                b = os.pread(fd, min(size - len(buf), 4 << 20), off + len(buf))
            except OSError:
                errs += 1
                if errs > 200:
                    raise
                time.sleep(min(5.0, 0.2 * errs))
                if path is not None and errs % 3 == 0:
                    # a JuiceFS handle can stay broken after EIO: retry on a fresh handle
                    # (2026-12-30: the old code leaked one fd per retry -> EMFILE at 1024 -> stall)
                    try:
                        nfd = os.open(path, os.O_RDONLY)
                        if own is not None:
                            os.close(own)
                        own = fd = nfd
                    except OSError:
                        pass
                continue
            if not b:
                errs += 1
                if errs > 200:
                    raise IOError(f"EOF at {off}")
                time.sleep(0.5)
                continue
            buf += b
    finally:
        if own is not None:
            os.close(own)
    return bytes(buf)


def par_rows(path, offs, size, nthreads=8, window=8 << 20):
    """Fetch many small rows. Random reads on JuiceFS collapse under load, so rows
    are grouped into 8 MB windows and each needed window is read sequentially
    (parallel streams); rows are then cut out of the windows."""
    from concurrent.futures import ThreadPoolExecutor
    offs = np.asarray(offs, dtype=np.int64)
    out = np.zeros((len(offs), size), np.uint8)
    if len(offs) == 0:
        return out
    order = np.argsort(offs)
    wins = {}
    for i in order:
        o = int(offs[i])
        w = o // window
        wins.setdefault(w, []).append(i)
    fd = os.open(path, os.O_RDONLY)

    def job(key):
        idx = wins[key]
        lo = min(int(offs[i]) for i in idx)
        hi = max(int(offs[i]) for i in idx) + size
        if len(idx) <= 2:
            for i in idx:
                out[i] = np.frombuffer(read_full(fd, int(offs[i]), size, path), np.uint8)
            return
        buf = np.frombuffer(read_full(fd, lo, hi - lo, path), np.uint8)
        for i in idx:
            o = int(offs[i]) - lo
            if o + size <= len(buf):
                out[i] = buf[o:o + size]

    with ThreadPoolExecutor(nthreads) as ex:
        list(ex.map(job, list(wins)))
    os.close(fd)
    return out


# --------------------------------------------------------------------------- .vgf reader
class Vargfell:
    """Reads the quantised tensors of a vgf/2 (qwen4) file and dequantises them."""

    def __init__(self, path):
        self.path = path
        self.f = np.memmap(path, dtype=np.uint8, mode="r")
        assert bytes(self.f[:8]) == b"GLINT002", "not a vgf/2 file"
        n = int(np.frombuffer(self.f[8:16].tobytes(), dtype=np.uint64)[0])
        self.h = json.loads(bytes(self.f[16:16 + n]))
        self.t = self.h["tensors"]

    def has(self, name):
        return name in self.t

    def ty(self, name):
        return self.t[name]["dtype"]

    def _deq(self, ty, n, k, b):
        g = k // 32
        if ty == "q8":
            blk = b.reshape(n, g, 34)
            s = blk[:, :, :2].copy().view(np.float16).astype(np.float32)  # [n,g,1]
            q = blk[:, :, 2:].copy().view(np.int8).astype(np.float32)
            return (q * s).reshape(n, k)
        if ty == "q4a":
            blk = b.reshape(n, g, 20)
            s = blk[:, :, 0:2].copy().view(np.float16).astype(np.float32)
            m = blk[:, :, 2:4].copy().view(np.float16).astype(np.float32)
            c = blk[:, :, 4:20]
            q = np.concatenate([c & 15, c >> 4], axis=2).astype(np.float32)
            return (q * s + m).reshape(n, k)
        if ty == "q4s":
            blk = b.reshape(n, g, 18)
            s = blk[:, :, 0:2].copy().view(np.float16).astype(np.float32)
            c = blk[:, :, 2:18]
            q = np.concatenate([c & 15, c >> 4], axis=2).astype(np.float32) - 8.0
            return (q * s).reshape(n, k)
        if ty == "q6s":
            # [f16 d][16 B nibbles: j | j+16][8 B high pairs: j, j+8, j+16, j+24 at bits 0,2,4,6]
            blk = b.reshape(n, g, 26)
            s = blk[:, :, 0:2].copy().view(np.float16).astype(np.float32)
            c = blk[:, :, 2:18]
            h = blk[:, :, 18:26]
            lo = np.concatenate([c & 15, c >> 4], axis=2)
            hi = np.concatenate([h & 3, (h >> 2) & 3, (h >> 4) & 3, (h >> 6) & 3], axis=2)
            q = (lo | (hi << 4)).astype(np.float32) - 32.0
            return (q * s).reshape(n, k)
        if ty == "q5a":
            # [f16 d][f16 m][16 B nibbles][u32 LE: bit j = bit 4 of input j]
            blk = b.reshape(n, g, 24)
            s = blk[:, :, 0:2].copy().view(np.float16).astype(np.float32)
            m = blk[:, :, 2:4].copy().view(np.float16).astype(np.float32)
            c = blk[:, :, 4:20]
            hb = blk[:, :, 20:24].copy().view(np.uint32)  # [n,g,1]
            hi = ((hb >> np.arange(32, dtype=np.uint32)) & 1).astype(np.uint8)
            q = (np.concatenate([c & 15, c >> 4], axis=2) | (hi << 4)).astype(np.float32)
            return (q * s + m).reshape(n, k)
        if ty == "bf16":
            return (b.copy().view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n, k)
        if ty == "f32":
            return b.copy().view(np.float32).reshape(n, k)
        raise ValueError(ty)

    def row_bytes(self, ty, k):
        return {"q8": k // 32 * 34, "q4a": k // 32 * 20, "q4s": k // 32 * 18, "q5a": k // 32 * 24, "q6s": k // 32 * 26,
                "bf16": 2 * k, "f32": 4 * k}[ty]

    def mat(self, name, rows=None):
        e = self.t[name]
        n, k = e["shape"][-2], e["shape"][-1]
        lead = int(np.prod(e["shape"][:-2])) if len(e["shape"]) > 2 else 1
        rb = self.row_bytes(e["dtype"], k)
        b = self.f[e["off"]: e["off"] + e["len"]] if "file" not in e else None
        if rows is not None:
            rr = np.asarray(rows, dtype=np.int64)
            uniq, inv = np.unique(rr, return_inverse=True)
            path = os.path.join(os.path.dirname(self.path), e["file"]) if "file" in e else self.path
            raw = par_rows(path, [e["off"] + int(r) * rb for r in uniq], rb)
            out = self._deq(e["dtype"], len(uniq), k, raw.reshape(-1))
            return torch.from_numpy(out[inv])
        out = self._deq(e["dtype"], lead * n, k, np.asarray(b))
        return torch.from_numpy(out.reshape(*e["shape"]))

    def mat_range(self, name, r0, r1):
        e = self.t[name]
        k = e["shape"][-1]
        rb = self.row_bytes(e["dtype"], k)
        b = np.asarray(self.f[e["off"] + r0 * rb: e["off"] + r1 * rb])
        return torch.from_numpy(self._deq(e["dtype"], r1 - r0, k, b))

    def expert(self, layer_key, e):
        """(gate_up [1024,2048], down [2048,512]) of expert e."""
        gu = self.t[f"{layer_key}.experts.gate_up"]
        dn = self.t[f"{layer_key}.experts.down"]
        out = []
        for ent in (gu, dn):
            _, n, k = ent["shape"]
            per = n * self.row_bytes(ent["dtype"], k)
            st = ent.get("stride", per)
            b = self.f[ent["off"] + e * st: ent["off"] + e * st + per]
            out.append(torch.from_numpy(self._deq(ent["dtype"], n, k, np.asarray(b))))
        return out

    def vec(self, name):
        e = self.t[name]
        b = self.f[e["off"]: e["off"] + e["len"]]
        return torch.from_numpy(np.asarray(b).copy().view(np.float32).reshape(e["shape"]))


# --------------------------------------------------------------------------- patches
STATS = None  # imatrix accumulator (calib)
PREFETCHED = {}
PLE_CACHE = None  # (sorted row ids, f32 rows) loaded from plecache.npz
RECORD = None  # tensor name -> (dtype, shape, bytes) loaded ahead by a background thread
QSRC = None   # (Vargfell, layer_key) while running the quantised stream
CUR_LAYER = [None]


DUMPX = os.environ.get("DUMPX")  # calib: dump per-layer MoE inputs for GPTQ (track B)


class ImStats:
    def __init__(self, n_layers, E, H, I):
        self.gu = {}
        self.dn = {}
        self.cnt = {}
        self.all = {}
        self.E, self.H, self.I = E, H, I
        self.dx, self.dxall = {}, {}

    def dump_layer(self, l):
        """DUMPX=<dir>: X_all [S,H] (MoE input, bf16), per-expert token ids and down inputs [n_e, I] (bf16)."""
        if not DUMPX or l not in self.dxall:
            return
        os.makedirs(DUMPX, exist_ok=True)
        ent = sorted(self.dx.pop(l, []), key=lambda r: r[0])
        off = [0] * (self.E + 1)
        for e, tok, _ in ent:
            off[e + 1] += len(tok)
        for e in range(self.E):
            off[e + 1] += off[e]
        tok = torch.cat([r[1] for r in ent]) if ent else torch.zeros(0, dtype=torch.int32)
        hh = torch.cat([r[2] for r in ent]) if ent else torch.zeros(0, self.I, dtype=torch.bfloat16)
        tmp = os.path.join(DUMPX, f".L{l}.pt.tmp")
        torch.save({"xall": self.dxall.pop(l), "off": torch.tensor(off), "tok": tok, "h": hh}, tmp)
        os.replace(tmp, os.path.join(DUMPX, f"L{l}.pt"))

    def _get(self, l):
        if l not in self.gu:
            self.gu[l] = np.zeros((self.E, self.H), np.float64)
            self.dn[l] = np.zeros((self.E, self.I), np.float64)
            self.cnt[l] = np.zeros(self.E, np.float64)
            self.all[l] = np.zeros(self.H, np.float64)
        return self.gu[l], self.dn[l], self.cnt[l]

    def add(self, l, e, x, h, tok=None):
        if DUMPX and tok is not None:  # track B (GPTQ): per-expert token ids + down_proj inputs
            self.dx.setdefault(l, []).append((e, tok.to(torch.int32).clone(), h.to(torch.bfloat16).clone()))
        gu, dn, cnt = self._get(l)
        gu[e] += (x.double() ** 2).sum(0).numpy()
        dn[e] += (h.double() ** 2).sum(0).numpy()
        cnt[e] += x.shape[0]

    def add_all(self, l, x):
        if DUMPX:
            self.dxall[l] = x.to(torch.bfloat16).clone()
        self._get(l)
        self.all[l] += (x.double() ** 2).sum(0).numpy()

    def save_layer(self, d, l):
        """Write one layer's statistics atomically (.cnt last: the converter waits for it)."""
        os.makedirs(d, exist_ok=True)
        tag = f"L{l}" if l >= 0 else "MTP"
        for what, arr in (("gu", self.gu[l]), ("dn", self.dn[l]), ("all", self.all[l]), ("cnt", self.cnt[l])):
            tmp = os.path.join(d, f".{tag}.{what}.tmp")
            arr.astype(np.float32).tofile(tmp)
            os.replace(tmp, os.path.join(d, f"{tag}.{what}.f32"))

    def save(self, d, n_tokens):
        os.makedirs(d, exist_ok=True)
        for l in self.gu:
            self.save_layer(d, l)
        json.dump({"tokens": n_tokens, "experts": self.E, "hidden": self.H, "inter": self.I,
                   "layers": sorted(self.gu)}, open(os.path.join(d, "imatrix.json"), "w"))


def experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """HF Qwen4MoeTextExperts.forward, with BF16 weights upcast per expert (or dequantised
    from the .vgf file in the quantised stream) and imatrix collection."""
    final = torch.zeros_like(hidden_states)
    for e in torch.unique(top_k_index).tolist():
        if e >= self.num_experts:
            continue
        tok, slot = torch.where(top_k_index == e)
        x = hidden_states[tok]
        if QSRC is not None and QSRC[0] == "fake":
            import qsim  # vargfell/tools/qsim.py: fake quantisers mirroring quant.rs
            fmt, imp = QSRC[1], QSRC[2]
            gu = qsim.fake(fmt, self.gate_up_proj[e].float(), None if imp is None else imp[0][e])
            dn = qsim.fake(fmt, self.down_proj[e].float(), None if imp is None else imp[1][e])
        elif QSRC is not None:
            gu, dn = QSRC[0].expert(QSRC[1], e)
            part = QSRC[2] if len(QSRC) > 2 else "both"  # sens mode: quantise only one half
            if part == "gu":
                dn = self.down_proj[e].float()
            elif part == "dn":
                gu = self.gate_up_proj[e].float()
        else:
            gu, dn = self.gate_up_proj[e].float(), self.down_proj[e].float()
        g, u = F.linear(x, gu).chunk(2, dim=-1)
        h = self.act_fn(g) * u
        y = F.linear(h, dn) * top_k_weights[tok, slot, None]
        final.index_add_(0, tok, y.to(final.dtype))
        if STATS is not None:
            STATS.add(CUR_LAYER[0], e, x, h, tok)
    return final


M.Qwen4MoeTextExperts.forward = experts_forward

_moe_fwd = M.Qwen4MoeTextSparseMoeBlock.forward


def moe_forward(self, hidden_states):
    if STATS is not None:
        STATS.add_all(CUR_LAYER[0], hidden_states.reshape(-1, hidden_states.shape[-1]))
    return _moe_fwd(self, hidden_states)


M.Qwen4MoeTextSparseMoeBlock.forward = moe_forward

ROUTE = {"mode": None, "idx": None}  # sim: "record" the reference stream's expert choice, "replay" it


def router_forward(self, hidden_states):
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    router_logits = F.linear(hidden_states, self.weight)
    router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
    if ROUTE["mode"] == "replay":
        router_indices = ROUTE["idx"]
        router_top_value = torch.gather(router_probs, -1, router_indices)
    else:
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if ROUTE["mode"] == "record":
            ROUTE["idx"] = router_indices.clone()
    if self.norm_topk_prob:
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
    router_top_value = router_top_value.to(router_logits.dtype)
    return router_logits, router_top_value, router_indices


M.Qwen4MoeTextTopKRouter.forward = router_forward


class PleTable(nn.Module):
    """Stands in for the 41 GB n-gram nn.Embedding: gathers only the rows asked for."""

    def __init__(self, ck, prefix, parts, rows_per_part, vargfell=None):
        super().__init__()
        self.ck, self.prefix, self.parts, self.rpp = ck, prefix, parts, rows_per_part
        self.vgf = vargfell
        self.weight = torch.empty(0)

    def forward(self, ids):
        flat = ids.reshape(-1).numpy()
        out = np.zeros((flat.size, 128), np.float32)
        if self.vgf is not None:
            uniq, inv = np.unique(flat, return_inverse=True)
            key = (id(self.vgf), uniq.tobytes())
            if key not in PLE_Q8_CACHE:  # several sim streams ask for the same rows
                PLE_Q8_CACHE.clear()
                PLE_Q8_CACHE[key] = self.vgf.mat("ple.table", rows=uniq).numpy()
            out = PLE_Q8_CACHE[key][inv]
        elif PLE_CACHE is not None and np.isin(flat, PLE_CACHE[0]).all():
            pos = np.searchsorted(PLE_CACHE[0], flat)
            out = PLE_CACHE[1][pos]
        else:
            part, row = flat // self.rpp, flat % self.rpp
            for p in np.unique(part):
                sel = np.where(part == p)[0]
                out[sel] = self.ck.rows_bf16(f"{self.prefix}.shard_{p}.weight", row[sel]).numpy()
        if PLE_FAKE[0] and self.vgf is None:
            import qsim
            out = qsim.fake(PLE_FAKE[0], torch.from_numpy(np.ascontiguousarray(out))).numpy()
        if RECORD is not None:
            RECORD.append(flat.copy())
        return torch.from_numpy(out).reshape(*ids.shape, 128)


PF_THREADS = {}
PLE_FAKE = [None]  # sim: fake-quantise BF16 PLE rows to this format (qsim.fake)
PLE_Q8_CACHE = {}


def prefetch(ck, names):
    import threading

    def run():
        for n in names:
            PREFETCHED[n] = ck.pread(n)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def eager_attention_chunked(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """HF eager_attention_forward, computed in query chunks (same math, bounded memory)."""
    key_states = M.repeat_kv(key, module.num_key_value_groups)
    value_states = M.repeat_kv(value, module.num_key_value_groups)
    out = torch.empty(query.shape[0], query.shape[1], query.shape[2], value.shape[-1], dtype=query.dtype)
    for a in range(0, query.shape[2], 256):
        w = torch.matmul(query[:, :, a:a + 256], key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask[:, :, a:a + 256]
        w = nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        out[:, :, a:a + 256] = torch.matmul(w, value_states)
    return out.transpose(1, 2).contiguous(), None


M.eager_attention_forward = eager_attention_chunked


# --------------------------------------------------------------------------- model pieces
def text_config(wdir):
    cj = json.load(open(os.path.join(wdir, "config.json")))
    tc = dict(cj["text_config"])
    tc.pop("model_type", None)
    cfg = Qwen4MoeTextConfig(**tc)
    cfg._attn_implementation = "eager"
    return cfg


def build_layer(ck, cfg, idx, prefix, vargfell=None, vargfell_key=None):
    """Instantiate one decoder layer with its BF16 weights (experts stay BF16)."""
    with torch.device("meta"):
        layer = M.Qwen4MoeTextDecoderLayer(cfg, idx)
    sd = {}
    for name, _ in list(layer.named_parameters()) + list(layer.named_buffers()):
        full = f"{prefix}.{name}"
        if "ngram_embedding.weight" in name:
            continue
        if name.startswith("mlp.experts."):
            sd[name] = ck.get(full, dtype=None)  # BF16
            continue
        t = ck.get(full, dtype=None)
        sd[name] = t if t.dtype == torch.int64 else t.float()
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if "ngram_embedding" not in m]
    assert not missing and not unexpected, (missing, unexpected)
    if layer.ple is not None:
        emb = layer.ple.ple_embedding
        parts = cfg.split_ngram_parts
        nrows = ck.raw(f"{prefix}.ple.ple_embedding.ngram_embedding.shard_0.weight")[1][0]
        emb.ngram_embedding = PleTable(ck, f"{prefix}.ple.ple_embedding.ngram_embedding", parts, nrows, vargfell)
    return layer


def quantised_state(layer, g, key, mtp=False):
    """Replace the layer's dense weights by their dequantised .vgf versions."""
    rep = {}
    for name, p in layer.named_parameters():
        if name.startswith("mlp.experts."):
            continue
        gk = f"{key}.{name}"
        if g.has(gk):
            ty = g.ty(gk)
            rep[name] = g.vec(gk) if ty == "f32" and p.dim() == 1 else g.mat(gk).reshape(p.shape).float()
        else:
            raise KeyError(f"{gk} not in .vgf")
    return rep


def swap(layer, rep):
    old = {}
    for name, v in rep.items():
        mod = layer
        parts = name.split(".")
        for q in parts[:-1]:
            mod = getattr(mod, q)
        old[name] = getattr(mod, parts[-1])
        setattr(mod, parts[-1], nn.Parameter(v, requires_grad=False))
    return old


def rope(cfg, positions):
    re = M.Qwen4MoeTextRotaryEmbedding(cfg)
    x = torch.zeros(1, dtype=torch.float32)
    pid = positions.view(1, 1, -1).expand(3, 1, -1)
    return re(x, pid)


def compression_mask(cfg, S):
    return masking_utils.create_compression_mask(config=cfg, inputs_embeds=torch.zeros(1, S, 1), attention_mask=None, cache=None)


def SIM_SET(var):
    v = os.environ.get(var, "")
    return {int(x) for x in v.split(",") if x.strip()}


def run_layer(layer, h, pe, mask, ids):
    return layer(h, position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=None, ple_input_ids=ids)


def mixer(ck, cfg, prefix, h, g=None, gkey=None):
    with torch.device("meta"):
        mx = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    sd = {n: ck.get(f"{prefix}.{n}") for n, _ in mx.named_parameters()}
    if g is not None:
        sd = {n: (g.vec(f"{gkey}.{n}") if n.endswith("hc_norm.weight") else g.mat(f"{gkey}.{n}").float()) for n in sd}
    mx.load_state_dict(sd, assign=True)
    return mx(h)


def lm_head_logprobs(W, x):
    """log_softmax(x @ W^T) in vocab chunks (W: [V, H] BF16 or f32)."""
    V = W.shape[0]
    out = torch.empty(x.shape[0], V)
    for a in range(0, V, 32768):
        out[:, a:a + 32768] = x @ W[a:a + 32768].float().T
    return torch.log_softmax(out, dim=-1)


# --------------------------------------------------------------------------- main
def main():
    global STATS, QSRC
    global PLE_CACHE, RECORD, STATS
    if sys.argv[1] == "plecache":
        return build_ple_cache(sys.argv[2], sys.argv[3], sys.argv[4:])
    mode, wdir, tok_path, outdir = sys.argv[1:5]
    if mode == "sim":
        return run_sim(wdir, tok_path, outdir, sys.argv[5:])
    if mode == "sens":
        return run_sens(wdir, tok_path, outdir, sys.argv[5:])
    if mode == "mtponly":
        # MTP head only, from the final residual saved by a finished calib/eval pass
        src = sys.argv[5]
        n = int(os.environ.get("MTP_TOKENS", "1536"))
        cfg = text_config(wdir)
        ck = Ckpt(wdir)
        r = torch.load(src)
        ids_list = json.load(open(tok_path))
        ids_list = (ids_list["ids"] if isinstance(ids_list, dict) else ids_list)[:n]
        ids = torch.tensor([ids_list])
        h = r["h"][:, :n].clone()
        del r
        STATS = ImStats(1, cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)
        W = ck.get("lm_head.weight", dtype=None)
        top1 = head_stats(W, mixer(ck, cfg, f"{LM}.hyper_connection_mixer", h)[0], None, None, ids[0], None)["top1_ref"]
        MTP_STATS_DIR[0] = os.path.join(outdir, "imatrix")
        del W
        import gc
        gc.collect()
        res = run_mtp(ck, cfg, ids, ids_list, h, top1, None)
        json.dump(res, open(os.path.join(outdir, "mtp_result.json"), "w"), indent=1)
        log("done", json.dumps(res))
        return
    pc = os.path.join(os.path.dirname(os.path.abspath(tok_path)), "plecache.npz")
    if os.path.exists(pc):
        z = np.load(pc)
        PLE_CACHE = (z["ids"], (z["rows"].astype(np.uint32) << 16).view(np.float32))
        log(f"PLE rows from {pc}: {len(z['ids'])}")
    args = sys.argv[5:]
    vargfell_path = args[args.index("--vargfell") + 1] if "--vargfell" in args else None
    dump_n = int(args[args.index("--dump") + 1]) if "--dump" in args else 0
    budget = int(args[args.index("--budget") + 1]) if "--budget" in args else None
    os.makedirs(outdir, exist_ok=True)
    cfg = text_config(wdir)
    if budget:
        cfg.indexer_budget = budget
    ck = Ckpt(wdir)
    ids_list = json.load(open(tok_path))
    ids_list = ids_list["ids"] if isinstance(ids_list, dict) else ids_list
    if os.environ.get("REF_TOKENS"):
        ids_list = ids_list[: int(os.environ["REF_TOKENS"])]
    ids = torch.tensor([ids_list], dtype=torch.long)
    S = ids.shape[1]
    log(f"{mode}: {S} tokens, vargfell={vargfell_path}")
    g = Vargfell(vargfell_path) if vargfell_path else None

    pos = torch.arange(S)
    pe = rope(cfg, pos)
    mask = compression_mask(cfg, S)
    emb = ck.rows_bf16(f"{LM}.embed_tokens.weight", ids_list)
    h = emb.unsqueeze(0).repeat(1, 1, cfg.hc_count)
    hq = None
    if g is not None:
        hq = g.mat("embed", rows=ids_list).float().unsqueeze(0).repeat(1, 1, cfg.hc_count)
    if mode == "calib":
        STATS = ImStats(cfg.num_hidden_layers, cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)
    drift = []
    dumps = {}
    nl = int(os.environ.get("REF_LAYERS", cfg.num_hidden_layers))
    start = 0
    ckpt_path = os.path.join(outdir, f"{mode}_resume.pt")
    if os.path.exists(ckpt_path) and not os.environ.get("REF_NO_RESUME"):
        r = torch.load(ckpt_path)
        if r["S"] == S and r.get("vargfell") == vargfell_path:
            start, h, hq, drift = r["next"], r["h"], r["hq"], r["drift"]
            log(f"resuming at layer {start}")
    for l in range(start, nl):
        t = time.time()
        CUR_LAYER[0] = l
        if l in PF_THREADS:
            PF_THREADS.pop(l).join()
        if l + 1 < nl and os.environ.get("REF_PREFETCH") == "1":
            PF_THREADS[l + 1] = prefetch(ck, [f"{LM}.layers.{l + 1}.mlp.experts.gate_up_proj", f"{LM}.layers.{l + 1}.mlp.experts.down_proj"])
        layer = build_layer(ck, cfg, l, f"{LM}.layers.{l}", vargfell=None)
        h = run_layer(layer, h, pe, mask, ids)
        if g is not None:
            STATS_save, STATS = STATS, None
            rep = quantised_state(layer, g, f"L{l}")
            swap(layer, rep)
            if layer.ple is not None and not os.environ.get("SIM_PLE_BF16"):
                layer.ple.ple_embedding.ngram_embedding.vgf = g
            # what-if simulation: experts of the listed layers at BF16 (stands in for q8, whose
            # error is ~1/16 of q4a), or only their down / gate_up halves
            QSRC = (g, f"L{l}.mlp")
            if l in SIM_SET("SIM_BF16_EXPERTS"):
                QSRC = None
            elif l in SIM_SET("SIM_BF16_DOWN"):
                QSRC = (g, f"L{l}.mlp", "gu")
            elif l in SIM_SET("SIM_BF16_GU"):
                QSRC = (g, f"L{l}.mlp", "dn")
            hq = run_layer(layer, hq, pe, mask, ids)
            QSRC = None
            STATS = STATS_save
            d = ((hq - h).norm(dim=-1) / h.norm(dim=-1)).squeeze(0)
            drift.append({"layer": l, "rel_mean": float(d.mean()), "rel_max": float(d.max())})
        if STATS is not None:
            STATS.save_layer(os.path.join(outdir, "imatrix"), l)
            STATS.dump_layer(l)
            if l == 0:
                json.dump({"tokens": S, "experts": STATS.E, "hidden": STATS.H, "inter": STATS.I, "layers": "streaming"},
                          open(os.path.join(outdir, "imatrix", "imatrix.json"), "w"))
        if dump_n:
            dumps[l] = (h[0, :dump_n].clone(), None if hq is None else hq[0, :dump_n].clone())
        del layer
        torch.save({"S": S, "vargfell": vargfell_path, "next": l + 1, "h": h, "hq": hq, "drift": drift}, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        log(f"layer {l:2d} done in {time.time() - t:5.1f}s" + (f"  q-drift mean {drift[-1]['rel_mean']:.4f} max {drift[-1]['rel_max']:.4f}" if drift else ""))
    if mode == "calib":
        STATS.save(os.path.join(outdir, "imatrix"), S)
    h_final = h
    x = mixer(ck, cfg, f"{LM}.hyper_connection_mixer", h)[0]
    xq = mixer(ck, cfg, f"{LM}.hyper_connection_mixer", hq, g, "final")[0] if g is not None else None
    W = ck.get("lm_head.weight", dtype=None)
    res = {"tokens": S}
    out_f16 = None
    if mode == "eval" and not os.environ.get("NO_REF_LP"):
        # per-vocab-chunk files written sequentially (mmap writes on JuiceFS can SIGBUS)
        out_f16 = os.path.join(outdir, "ref_lp")
        os.makedirs(out_f16, exist_ok=True)
    st = head_stats(W, x, xq, g, ids[0], out_f16)
    res.update(st["summary"])
    np.save(os.path.join(outdir, f"{mode}_ref_top1.npy"), st["top1_ref"].numpy())
    if "kl" in st:
        np.save(os.path.join(outdir, "kl_per_token.npy"), st["kl"].numpy())
    res["drift"] = drift
    log("head:", json.dumps(st["summary"]))
    # ---- MTP head
    try:
        if not os.environ.get("NO_MTP"):
            res["mtp"] = run_mtp(ck, cfg, ids, ids_list, h_final, st["top1_ref"], W)
    except Exception as e:  # keep the main result even if the MTP check fails
        import traceback
        traceback.print_exc()
        res["mtp_error"] = str(e)
    if mode == "calib":
        STATS.save(os.path.join(outdir, "imatrix"), S)
    if dump_n:
        torch.save(dumps, os.path.join(outdir, "dump.pt"))
    json.dump(res, open(os.path.join(outdir, f"{mode}_result.json"), "w"), indent=1)
    log("done", json.dumps({k: v for k, v in res.items() if k != "drift"}))


def vocab_chunks(W, g, V, step=16384):
    for a in range(0, V, step):
        b = min(V, a + step)
        wr = W[a:b].float()
        wq = g.mat_range("lm_head", a, b) if g is not None else wr  # g None: BF16 head on both sides
        yield a, b, wr, wq


def head_stats(W, x, xq, g, ids, out_f16):
    """log-softmax statistics of x @ W^T (and of the quantised stream) in two passes
    over the vocabulary, never holding [S, V] in memory."""
    S, V = x.shape[0], W.shape[0]
    NEG = torch.full((S,), -float("inf"))
    m_r, s_r, am_r, av_r = NEG.clone(), torch.zeros(S), torch.zeros(S, dtype=torch.long), NEG.clone()
    m_q, s_q, am_q, av_q = NEG.clone(), torch.zeros(S), torch.zeros(S, dtype=torch.long), NEG.clone()
    tgt = torch.cat([ids[1:], ids[:1]])
    tl_r = torch.zeros(S)
    tl_q = torch.zeros(S)

    def upd(l, m, s, am, av, a):
        cm = l.max(-1)
        nm = torch.maximum(m, cm.values)
        s.mul_(torch.exp(m - nm)).add_(torch.exp(l - nm[:, None]).sum(-1))
        m.copy_(nm)
        better = cm.values > av
        am[better] = cm.indices[better] + a
        av[better] = cm.values[better]

    for a, b, wr, wq in vocab_chunks(W, g, V):
        lr = x @ wr.T
        upd(lr, m_r, s_r, am_r, av_r, a)
        inr = (tgt >= a) & (tgt < b)
        tl_r[inr] = lr[inr, tgt[inr] - a]
        if xq is not None:
            lq = xq @ wq.T
            upd(lq, m_q, s_q, am_q, av_q, a)
            tl_q[inr] = lq[inr, tgt[inr] - a]
    lse_r = m_r + torch.log(s_r)
    out = {"top1_ref": am_r}
    nll = -(tl_r - lse_r)[:-1].mean().item()
    summ = {"ref_nll": nll, "ref_ppl": math.exp(nll)}
    if xq is not None or out_f16 is not None:
        lse_q = m_q + torch.log(s_q) if xq is not None else None
        kl = torch.zeros(S)
        for a, b, wr, wq in vocab_chunks(W, g, V):
            lp = x @ wr.T - lse_r[:, None]
            if out_f16 is not None:
                lp.half().numpy().tofile(os.path.join(out_f16, f"{a:06d}_{b:06d}.f16"))
            if xq is not None:
                lq = xq @ wq.T - lse_q[:, None]
                kl += (lp.exp() * (lp - lq)).sum(-1)
        if out_f16 is not None:
            json.dump({"S": S, "V": V, "chunks": [[a, min(V, a + 16384)] for a in range(0, V, 16384)]}, open(os.path.join(out_f16, "meta.json"), "w"))
        if xq is not None:
            top1 = (am_r == am_q).float()
            out["top1_match"] = top1
            qn = -(tl_q - lse_q)[:-1].mean().item()
            out["kl"] = kl
            summ.update({"kl_mean": float(kl.mean()), "kl_p99": float(kl.quantile(0.99)), "kl_max": float(kl.max()),
                         "top1": float(top1.mean()), "q_nll": qn, "q_ppl": math.exp(qn)})
    out["summary"] = summ
    return out


def build_ple_cache(wdir, out, tok_files):
    """Collect the n-gram rows every token file needs (hash ids from the HF module)
    and read them by streaming each 320 MB shard once: random 256-byte reads are
    hopeless on this network filesystem."""
    global RECORD
    cfg = text_config(wdir)
    ck = Ckpt(wdir)
    pl = cfg.ple_layer_ids[0] - 1
    prefix = f"{LM}.layers.{pl}"
    with torch.device("meta"):
        layer = M.Qwen4MoeTextDecoderLayer(cfg, pl)
    emb = layer.ple.ple_embedding
    for n in ["layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"]:
        setattr(emb, n, ck.get(f"{prefix}.ple.ple_embedding.{n}", dtype=None))
    nrows = ck.raw(f"{prefix}.ple.ple_embedding.ngram_embedding.shard_0.weight")[1][0]

    class Rec(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.empty(0)

        def forward(self, ids):
            RECORD.append(ids.reshape(-1).numpy().copy())
            return torch.zeros(*ids.shape, 128)

    emb.ngram_embedding = Rec()
    RECORD = []
    for tf in tok_files:
        ids = json.load(open(tf))
        ids = ids["ids"] if isinstance(ids, dict) else ids
        emb(torch.tensor([ids]), None)
        # MTP/other passes never read PLE
    need = np.unique(np.concatenate(RECORD))
    log(f"{len(need)} distinct n-gram rows")
    rows = np.zeros((len(need), 128), np.uint16)
    part = need // nrows
    for p in np.unique(part):
        sel = np.where(part == p)[0]
        dt, shape, buf = ck.pread(f"{prefix}.ple.ple_embedding.ngram_embedding.shard_{p}.weight")
        rows[sel] = buf.view(np.uint16).reshape(shape)[need[sel] % nrows]
        if p % 16 == 15:
            log(f"shard {p + 1}/{cfg.split_ngram_parts}")
    np.savez(out, ids=need, rows=rows)
    log(f"wrote {out}")


MTP_STATS_DIR = [None]


def run_mtp(ck, cfg, ids, ids_list, h_final, top1_main, W):
    global STATS
    """MTP block: for each t, input (h_t, token_{t+1}) -> logits for token_{t+2}.
    Tried with rotary position t (vLLM convention) and t+1."""
    S = ids.shape[1]
    hc = cfg.hc_count
    mcfg = text_config(ck.d)
    mcfg.num_hidden_layers = 1
    mcfg.layer_types = ["indexed_attention"]
    mcfg.ple_layer_ids = []
    CUR_LAYER[0] = -1
    layer = build_layer(ck, mcfg, 0, "mtp.layers.0")
    fe, fh = ck.get("mtp.fc_embedding.weight"), ck.get("mtp.fc_hidden.weight")
    ne, nh = ck.get("mtp.pre_fc_norm_embedding.weight"), ck.get("mtp.pre_fc_norm_hidden.weight")
    out = {"fc_embedding": list(fe.shape), "fc_hidden": list(fh.shape), "norm_e_mean": float(ne.mean()), "norm_h_mean": float(nh.mean()), "norm_h_shape": list(nh.shape)}

    def rms(x, w, eps=cfg.rms_norm_eps):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w)

    e = ck.rows_bf16(f"{LM}.embed_tokens.weight", ids_list[1:])  # token t+1
    hs = h_final[0, :-1]  # h_t
    en = rms(e, ne)
    hn = rms(hs, nh) if nh.shape[0] == hs.shape[-1] else rms(hs.unflatten(-1, (hc, -1)), nh).flatten(-2)
    x = (en @ fe.T).unsqueeze(1) + hn.unflatten(-1, (hc, -1)) @ fh.T  # [S-1, hc, H]
    x = x.flatten(-2).unsqueeze(0)
    mask = compression_mask(mcfg, S - 1)
    tgt = ids[0, 2:]
    offs = [int(v) for v in os.environ.get("MTP_OFFSETS", "0,1").split(",")]
    for off in offs:
        pe = rope(mcfg, torch.arange(S - 1) + off)
        y = run_layer(layer, x, pe, mask, ids[:, 1:])
        z = mixer(ck, mcfg, "mtp.hyper_connection_mixer", y)[0]
        del y
        if STATS is not None and off == offs[0] and MTP_STATS_DIR[0]:
            STATS.save_layer(MTP_STATS_DIR[0], -1)
            STATS = None
        if W is None:
            del layer
            import gc
            gc.collect()
            W = ck.get("lm_head.weight", dtype=None)
            layer = None
        am = head_stats(W, z, None, None, ids[0, 1:], None)["top1_ref"][:-1]
        acc_true = float((am == tgt).float().mean())
        acc_main = float((am == top1_main[1:-1]).float().mean())
        out[f"pos+{off}"] = {"top1_vs_text": acc_true, "top1_vs_main_greedy": acc_main}
        log(f"MTP rope pos t+{off}: top1 vs text {acc_true*100:.1f}%  vs main-model greedy {acc_main*100:.1f}%")
    return out


SENS_CATS = {
    # category -> predicate on the decoder-layer parameter name (dense tensors)
    "mixer": lambda n: n.startswith(("linear_attn.", "self_attn.")),
    "shared": lambda n: "shared_expert" in n or n.startswith("mlp.gate."),
    "hc": lambda n: "hyper_connection" in n,
    "other": lambda n: "shared_expert" in n or n.startswith("mlp.gate.") or "hyper_connection" in n,
    "ple": lambda n: n.startswith("ple."),
}


POS_ERR = {}


def run_sens(wdir, tok_path, outdir, args):
    """Per-layer LOCAL sensitivity: every layer gets the BF16 stream's input; the layer is run
    once in BF16 and once per category with only that category's weights taken from the
    .vgf file. Error = |out_cat - out_ref| / |out_ref - in| (relative to the layer's own
    update), per position. Resumable per layer (sens_resume.pt), results in sens.json."""
    global PLE_CACHE, QSRC
    pc = os.path.join(os.path.dirname(os.path.abspath(tok_path)), "plecache.npz")
    if os.path.exists(pc):
        z = np.load(pc)
        PLE_CACHE = (z["ids"], (z["rows"].astype(np.uint32) << 16).view(np.float32))
    vargfell_path = args[args.index("--vargfell") + 1]
    cats = (args[args.index("--cats") + 1] if "--cats" in args else "experts_gu,experts_dn,mixer,shared,hc,ple").split(",")
    os.makedirs(outdir, exist_ok=True)
    cfg = text_config(wdir)
    ck = Ckpt(wdir)
    g = Vargfell(vargfell_path)
    ids_list = json.load(open(tok_path))
    ids_list = ids_list["ids"] if isinstance(ids_list, dict) else ids_list
    if os.environ.get("REF_TOKENS"):
        ids_list = ids_list[: int(os.environ["REF_TOKENS"])]
    ids = torch.tensor([ids_list], dtype=torch.long)
    S = ids.shape[1]
    pe = rope(cfg, torch.arange(S))
    mask = compression_mask(cfg, S)
    h = ck.rows_bf16(f"{LM}.embed_tokens.weight", ids_list).unsqueeze(0).repeat(1, 1, cfg.hc_count)
    nl = int(os.environ.get("REF_LAYERS", cfg.num_hidden_layers))
    ckpt_path = os.path.join(outdir, "sens_resume.pt")
    res_path = os.path.join(outdir, "sens.json")
    start, res = 0, []
    if os.path.exists(ckpt_path):
        r = torch.load(ckpt_path)
        if r["S"] == S:
            start, h, res = r["next"], r["h"], r["res"]
            pp = os.path.join(outdir, "sens_pos.pt")
            if os.path.exists(pp):
                POS_ERR.update(torch.load(pp))
            log(f"sens: resuming at layer {start}")
    log(f"sens: {S} tokens, cats {cats}")
    for l in range(start, nl):
        t = time.time()
        CUR_LAYER[0] = l
        if l + 1 < nl and os.environ.get("REF_PREFETCH") == "1":
            PF_THREADS[l + 1] = prefetch(ck, [f"{LM}.layers.{l + 1}.mlp.experts.gate_up_proj", f"{LM}.layers.{l + 1}.mlp.experts.down_proj"])
        if l in PF_THREADS:
            PF_THREADS.pop(l).join()
        layer = build_layer(ck, cfg, l, f"{LM}.layers.{l}", vargfell=None)
        ref = run_layer(layer, h, pe, mask, ids)
        upd = (ref - h).norm(dim=-1).squeeze(0)
        refn = ref.norm(dim=-1).squeeze(0)
        full = quantised_state(layer, g, f"L{l}")
        row = {"layer": l}
        for c in cats:
            if c.startswith("experts"):
                QSRC = (g, f"L{l}.mlp", c.split("_")[1])
                out = run_layer(layer, h, pe, mask, ids)
                QSRC = None
            else:
                rep = {n: v for n, v in full.items() if SENS_CATS[c](n)}
                if not rep and c != "ple":
                    continue
                old = swap(layer, rep)
                if c == "ple" and layer.ple is not None:
                    layer.ple.ple_embedding.ngram_embedding.vgf = g
                elif c == "ple":
                    swap(layer, old)
                    continue
                out = run_layer(layer, h, pe, mask, ids)
                swap(layer, old)
                if layer.ple is not None:
                    layer.ple.ple_embedding.ngram_embedding.vgf = None
            d = (out - ref).norm(dim=-1).squeeze(0)
            e_upd = d / upd.clamp_min(1e-6)
            e_ref = d / refn
            POS_ERR.setdefault(c, {})[l] = e_ref.half()
            row[c] = {"upd_mean": float(e_upd.mean()), "upd_p99": float(e_upd.quantile(0.99)),
                      "ref_mean": float(e_ref.mean()), "ref_max": float(e_ref.max()), "ref_argmax": int(e_ref.argmax())}
        h = ref
        del layer, full
        res.append(row)
        json.dump(res, open(res_path, "w"), indent=1)
        torch.save(POS_ERR, os.path.join(outdir, "sens_pos.pt"))
        torch.save({"S": S, "next": l + 1, "h": h, "res": res}, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        log(f"sens layer {l:2d} {time.time() - t:5.1f}s " + " ".join(f"{c}={row[c]['ref_mean']:.4f}/{row[c]['upd_mean']:.4f}" for c in cats if c in row))


def _layers(spec):
    out = set()
    for part in spec.split("+"):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


SIM_COMPS = {
    # component -> predicate on a decoder-layer parameter name (dense tensors from the .vgf)
    "mix": lambda n: n.startswith(("linear_attn.", "self_attn.")),   # DeltaNet / attention / indexer
    "hc": lambda n: "hyper_connection" in n,                          # hyper-connection mixing
    "sh": lambda n: "shared_expert" in n or n.startswith("mlp.gate."),  # shared expert + router
    "pleproj": lambda n: n.startswith("ple."),                         # PLE layer projections / norms
}
SIM_FLAGS = {"frz", "act16"}  # frz: replay the reference routing; act16: residual stream rounded to BF16 per layer
SIM_ALL = {"experts", "mix", "hc", "sh", "pleproj", "ple", "emb", "head", "final"}
SIM_ALIASES = {"dense": {"mix", "hc", "sh", "pleproj", "final"}, "all": SIM_ALL}


def run_sim(wdir, tok_path, outdir, args):
    """What-if precision plans, several at once.
    --streams "name:q=dense+emb,experts=0-9+20,down=10-39;name2:..."
      q = '+'-joined components taken from the .vgf (the rest BF16 from the safetensors):
          experts (routed experts, q4a), mix, hc, sh, pleproj (dense per-layer tensors, see SIM_COMPS),
          final (output hyper-connection mixer), ple (n-gram table from the .ple), emb (token embedding),
          head (lm_head); aliases dense = mix+hc+sh+pleproj+final, all = everything.
          Without q the legacy plan applies: everything from the .vgf except the PLE table (BF16).
      experts / down / gu = layers whose routed experts (or only that half) are BF16.
    Resumable per layer (sim_resume.pt); result sim.json with KL / top-1 per stream."""
    global PLE_CACHE, QSRC
    pc = os.path.join(os.path.dirname(os.path.abspath(tok_path)), "plecache.npz")
    z = np.load(pc)
    PLE_CACHE = (z["ids"], (z["rows"].astype(np.uint32) << 16).view(np.float32))
    g = Vargfell(args[args.index("--vargfell") + 1])
    streams = []
    for sdef in args[args.index("--streams") + 1].split(";"):
        name, _, plan = sdef.partition(":")
        cfgp = {"experts": set(), "down": set(), "gu": set(), "x8": set(), "q": SIM_ALL - {"ple"}, "plefmt": None}
        for item in filter(None, plan.split(",")):
            k, v = item.split("=")
            if k == "q":
                comps = set()
                for c in filter(None, v.split("+")):
                    comps |= SIM_ALIASES.get(c, {c})
                assert comps <= SIM_ALL | SIM_FLAGS, comps
                cfgp["q"] = comps
            elif k == "plefmt":
                cfgp["plefmt"] = v  # PLE rows = qsim.fake(v, BF16 rows) (needs 'ple' NOT in q)
            elif k == "xfmt":
                cfgp["xfmt"] = v  # routed experts of layers x8 (default all) fake-quantised from BF16 to v
            else:
                cfgp[k] = _layers(v)
        streams.append((name, cfgp))
    os.makedirs(outdir, exist_ok=True)
    cfg = text_config(wdir)
    ck = Ckpt(wdir)
    ids_list = json.load(open(tok_path))
    ids_list = ids_list["ids"] if isinstance(ids_list, dict) else ids_list
    ids = torch.tensor([ids_list], dtype=torch.long)
    S = ids.shape[1]
    pe = rope(cfg, torch.arange(S))
    mask = compression_mask(cfg, S)
    h = ck.rows_bf16(f"{LM}.embed_tokens.weight", ids_list).unsqueeze(0).repeat(1, 1, cfg.hc_count)
    hq0 = g.mat("embed", rows=ids_list).float().unsqueeze(0).repeat(1, 1, cfg.hc_count)
    hqs = [(hq0 if "emb" in p["q"] else h).clone() for _, p in streams]
    POSD = {}
    if os.path.exists(os.path.join(outdir, "drift_pos.pt")):
        POSD = torch.load(os.path.join(outdir, "drift_pos.pt"))
    del hq0
    nl = cfg.num_hidden_layers
    ckpt_path = os.path.join(outdir, "sim_resume.pt")
    start = 0
    if os.path.exists(ckpt_path):
        r = torch.load(ckpt_path)
        if r["S"] == S and r["streams"] == [n for n, _ in streams]:
            start, h, hqs = r["next"], r["h"], r["hqs"]
            log(f"sim: resuming at layer {start}")
    log(f"sim: {S} tokens, streams " + "; ".join(f"{n}:{'+'.join(sorted(p['q']))}" for n, p in streams))
    for l in range(start, nl):
        t = time.time()
        CUR_LAYER[0] = l
        layer = build_layer(ck, cfg, l, f"{LM}.layers.{l}", vargfell=None)
        ROUTE["mode"] = "record"
        h = run_layer(layer, h, pe, mask, ids)
        ROUTE["mode"] = None
        # the reference's top-8 expert ids for this layer (routing replay for the Rust engine)
        os.makedirs(os.path.join(outdir, "routes"), exist_ok=True)
        np.save(os.path.join(outdir, "routes", f"L{l:02d}.npy"), ROUTE["idx"].reshape(S, -1).numpy().astype(np.uint8))
        full = quantised_state(layer, g, f"L{l}")
        msg = []
        for i, (name, p) in enumerate(streams):
            rep = {n: v for n, v in full.items() if any(SIM_COMPS[c](n) for c in p["q"] if c in SIM_COMPS)}
            old = swap(layer, rep)
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding.vgf = g if "ple" in p["q"] else None
            PLE_FAKE[0] = p.get("plefmt")
            if "experts" not in p["q"] or l in p["experts"]:
                QSRC = None
            elif l in p["x8"] or (p.get("xfmt") and not p["x8"]):
                QSRC = ("fake", p.get("xfmt") or "q8", None)
            elif l in p["down"]:
                QSRC = (g, f"L{l}.mlp", "gu")
            elif l in p["gu"]:
                QSRC = (g, f"L{l}.mlp", "dn")
            else:
                QSRC = (g, f"L{l}.mlp")
            ROUTE["mode"] = "replay" if "frz" in p["q"] else None
            hqs[i] = run_layer(layer, hqs[i], pe, mask, ids)
            ROUTE["mode"] = None
            if "act16" in p["q"]:
                hqs[i] = hqs[i].bfloat16().float()
            QSRC = None
            PLE_FAKE[0] = None
            swap(layer, old)
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding.vgf = None
            dp = ((hqs[i] - h).norm(dim=-1) / h.norm(dim=-1)).squeeze(0)
            POSD.setdefault(name, {})[l] = dp.half()
            d = dp.mean()
            msg.append(f"{name}={float(d):.4f}")
        del layer, full
        torch.save(POSD, os.path.join(outdir, "drift_pos.pt"))
        torch.save({"S": S, "streams": [n for n, _ in streams], "next": l + 1, "h": h, "hqs": hqs}, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        log(f"sim layer {l:2d} {time.time() - t:5.1f}s drift " + " ".join(msg))
    x = mixer(ck, cfg, f"{LM}.hyper_connection_mixer", h)[0]
    W = ck.get("lm_head.weight", dtype=None)
    res = json.load(open(os.path.join(outdir, "sim.json"))) if os.path.exists(os.path.join(outdir, "sim.json")) else {}
    for i, (name, p) in enumerate(streams):
        if name in res and res[name].get("done_streams") == [n for n, _ in streams]:
            continue
        if "final" in p["q"]:
            xq = mixer(ck, cfg, f"{LM}.hyper_connection_mixer", hqs[i], g, "final")[0]
        else:
            xq = mixer(ck, cfg, f"{LM}.hyper_connection_mixer", hqs[i])[0]
        st = head_stats(W, x, xq, g if "head" in p["q"] else None, ids[0], None)
        res[name] = {"plan": {k: (sorted(v) if isinstance(v, set) else v) for k, v in p.items()}, **st["summary"], "done_streams": [n for n, _ in streams]}
        np.save(os.path.join(outdir, f"kl_{name}.npy"), st["kl"].numpy())
        np.save(os.path.join(outdir, f"top1_{name}.npy"), st["top1_match"].numpy().astype(np.uint8))
        json.dump(res, open(os.path.join(outdir, "sim.json"), "w"), indent=1)
        log(f"sim {name}: kl {st['summary']['kl_mean']:.5f} p99 {st['summary']['kl_p99']:.4f} top1 {st['summary']['top1']:.4f}")


if __name__ == "__main__":
    main()
