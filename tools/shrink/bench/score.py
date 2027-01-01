#!/usr/bin/env python3
"""Benchmark scorer for the shrink study: layer-streaming, several weight "streams" in one pass, resumable.

  score.py <run_dir> --streams "orig=;cand=experts=dir:weights/shrink/c1,dense=bf16,ple=q4s,plekeep=...,emb=q8,head=q8,vocab=..."
           --select mmlu_pro:1400,arc_challenge:1172,gsm8k:250 [--chunk-tokens 24000] [--batch-tokens 4096] [--layers N]

Items: notes/shrink/bench/items.jsonl (build_items.py; thinking OFF prompts from the official encoder). The first N
items of each benchmark in file order are used (the file order is a fixed random shuffle).
Each chunk of items (~chunk-tokens) goes through the 40 decoder layers once; every layer is read from the BF16
checkpoint once per chunk and applied to every stream (right-padded batches: all mixers are causal, so padding
never touches real positions; items <= 2048 tokens so the QSA indexer is exact causal attention).
Stream spec keys (default = original dsq163 BF16 weights, f32 activations):
  experts = bf16 | fake:<qsim fmt> | dir:<candidate dir with L{l}.pt codes>
  dense   = bf16 | q8     (all per-layer dense 2-D tensors + final mixer; router/norms stay BF16/f32)
  ple     = bf16 | q8 | q4s | q3s   (PLE rows fake-quantised per row)
  plekeep = <.npy bool mask over the 160,003,086 PLE rows> (rows not kept read as zeros)
  emb/head= bf16 | q8
  vocab   = <.npy kept token ids>  (output softmax restricted to kept ids = renormalised; inputs use ids_pruned)
Results: <run_dir>/<stream>.jsonl, one line per item:
  mc : {"id","bench","cat","lp":[letter log-probs (full softmax)],"pred","gold","correct","letter_mass"}
  nll: {"id","bench","nll_sum","n_tok","n_char"}
"""
import json, os, sys, time, gc
import numpy as np
import torch
R0 = "/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281"
sys.path.insert(0, f"{R0}/glint/tools")
import qwen4_ref as R
import qsim
from torch import nn
sys.path.insert(0, f"{R0}/notes/shrink/english")
M = R.M
LM = R.LM
W_DIR = f"{R0}/weights/qwen4-dsq163"
ITEMS = f"{R0}/notes/shrink/bench/items.jsonl"
PLEC = f"{R0}/notes/shrink/bench/plecache"


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


def parse_streams(s):
    out = []
    for part in filter(None, s.split(";")):
        name, _, spec = part.partition("=")
        p = {"experts": "bf16", "dense": "bf16", "ple": "bf16", "plekeep": None, "emb": "bf16", "head": "bf16", "vocab": None}
        for kv in filter(None, spec.split(",")):
            k, v = kv.split("=", 1)
            assert k in p, k
            p[k] = v
        out.append((name, p))
    return out


# ------------------------------------------------------------------ PLE rows from the benchmark cache
class PleProvider:
    def __init__(self):
        self.all_ids = np.load(PLEC + "_ids.npy")
        self.ids = np.zeros(0, np.int64)
        self.rows = np.zeros((0, 128), np.uint16)
        self.mode = ("bf16", None)
        self.keep = {}
        self.misses = 0

    def prepare(self, seqs):
        """Chunk-local copy of the rows the chunk's sequences need (random page faults into the 615 MB memmap on
        JuiceFS are very slow: read the file once per chunk, gather, drop it)."""
        import plehash
        need = np.unique(np.concatenate([plehash.doc_ids(np.asarray(s)).ravel() for s in seqs]))
        allr = np.load(PLEC + "_rows.npy")
        pos = np.minimum(np.searchsorted(self.all_ids, need), len(self.all_ids) - 1)
        ok = np.asarray(self.all_ids[pos]) == need
        assert ok.all(), f"{int((~ok).sum())} PLE rows of real positions missing from the cache"
        self.ids, self.rows = need, allr[pos].copy()
        del allr

    def set(self, fmt, keep_path):
        if keep_path and keep_path not in self.keep:
            self.keep[keep_path] = np.load(keep_path)  # 160 MB bool, in RAM (random memmap reads are slow here)
        self.mode = (fmt, self.keep.get(keep_path) if keep_path else None)

    def lookup(self, flat):
        uniq, inv = np.unique(flat, return_inverse=True)
        pos = np.minimum(np.searchsorted(self.ids, uniq), len(self.ids) - 1)
        hit = np.asarray(self.ids[pos]) == uniq
        # misses can only come from right-padding positions (the cache holds every row of every real item, built
        # with the same hash); they read as zeros and never influence real positions (all mixers are causal)
        self.misses += int((~hit).sum())
        r = (np.asarray(self.rows[pos]).astype(np.uint32) << 16).view(np.float32) * hit[:, None]
        fmt, keep = self.mode
        if keep is not None:
            r = r * np.asarray(keep[uniq], np.float32)[:, None]
        if fmt != "bf16":
            r = qsim.fake(fmt, torch.from_numpy(np.ascontiguousarray(r))).numpy()
        return r[inv]


PLE = [None]


def ple_forward(self, ids):
    flat = ids.reshape(-1).numpy()
    return torch.from_numpy(PLE[0].lookup(flat)).reshape(*ids.shape, 128)


R.PleTable.forward = ple_forward


# ------------------------------------------------------------------ candidate experts from disk
class CandExperts:
    """L{l}.pt: gu_q int8 [E,2I,H], gu_d f16 [E,2I,H/G], dn_q int8 [E,H,I], dn_d f16 [E,H,I/G], G."""

    def __init__(self, d):
        self.d, self.l, self.t = d, None, None

    def load(self, l):
        if self.l != l:
            self.t = None
            gc.collect()
            self.t = torch.load(os.path.join(self.d, f"L{l}.pt"))
            self.l = l

    def expert(self, key, e):
        t = self.t
        G = int(t["G"])
        gu = (t["gu_q"][e].float().view(-1, G) * t["gu_d"][e].float().view(-1, 1)).view(t["gu_q"].shape[1:])
        dn = (t["dn_q"][e].float().view(-1, G) * t["dn_d"][e].float().view(-1, 1)).view(t["dn_q"].shape[1:])
        return gu, dn


def dense_names(layer):
    out = []
    for n, p in layer.named_parameters():
        if n.startswith("mlp.experts.") or p.dim() != 2 or n.startswith("mlp.gate.") or n.endswith("shared_expert_gate.weight"):
            continue
        if min(p.shape) < 32 or p.shape[1] % 32:
            continue
        out.append(n)
    return out


def final_mixer(ck, cfg, dense):
    with torch.device("meta"):
        mx = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    sd = {n: ck.get(f"{LM}.hyper_connection_mixer.{n}") for n, _ in mx.named_parameters()}
    if dense == "q8":
        sd = {n: (qsim.q8(v) if v.dim() == 2 and v.shape[1] % 32 == 0 else v) for n, v in sd.items()}
    mx.load_state_dict(sd, assign=True)
    return mx


# ------------------------------------------------------------------ main
def main():
    run = sys.argv[1]
    a = sys.argv[2:]
    arg = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    streams = parse_streams(arg("--streams"))
    sel = {k: int(v) for k, v in (x.split(":") for x in arg("--select").split(","))}
    chunk_tokens = int(arg("--chunk-tokens", "24000"))
    batch_tokens = int(arg("--batch-tokens", "4096"))
    nl_override = arg("--layers")
    os.makedirs(run, exist_ok=True)
    json.dump({"argv": sys.argv, "streams": streams, "select": sel}, open(os.path.join(run, "config.json"), "w"), indent=1)
    items, cnt = [], {k: 0 for k in sel}
    for line in open(ITEMS):
        it = json.loads(line)
        if it["bench"] in sel and cnt[it["bench"]] < sel[it["bench"]]:
            cnt[it["bench"]] += 1
            items.append(it)
    chunks, cur, tok = [], [], 0
    for it in items:
        cur.append(it); tok += len(it["ids"])
        if tok >= chunk_tokens:
            chunks.append(cur); cur, tok = [], 0
    if cur:
        chunks.append(cur)
    log(f"{len(items)} items {sum(len(i['ids']) for i in items):,} tokens, {len(chunks)} chunks, streams {[n for n, _ in streams]}")
    cfg = R.text_config(W_DIR)
    ck = R.Ckpt(W_DIR)
    PLE[0] = PleProvider()
    nl = int(nl_override) if nl_override else cfg.num_hidden_layers
    vocab_keep = {}
    cands = {}
    for name, p in streams:
        if p["vocab"]:
            vocab_keep[name] = torch.from_numpy(np.load(p["vocab"]).astype(np.int64))
        if p["experts"].startswith("dir:"):
            cands[name] = CandExperts(os.path.join(R0, p["experts"][4:]) if not p["experts"][4:].startswith("/") else p["experts"][4:])
    for ci, chunk in enumerate(chunks):
        done_mark = os.path.join(run, "chunks", f"c{ci:03d}.done")
        if os.path.exists(done_mark):
            continue
        t_chunk = time.time()
        cdir = os.path.join(run, "chunks", f"c{ci:03d}")
        os.makedirs(cdir, exist_ok=True)
        # per stream: token ids per item (vocab-pruned streams use ids_pruned when present)
        sids = {name: [torch.tensor(it.get("ids_pruned", it["ids"]) if p["vocab"] else it["ids"]) for it in chunk] for name, p in streams}
        # batches: per stream, sort by length, pack up to batch_tokens padded tokens
        batches = {}
        for name, _ in streams:
            order = sorted(range(len(chunk)), key=lambda i: len(sids[name][i]))
            bl, cur = [], []
            for i in order:
                L = len(sids[name][i])
                if cur and (len(cur) + 1) * L > batch_tokens:
                    bl.append(cur); cur = []
                cur.append(i)
            if cur:
                bl.append(cur)
            batches[name] = bl
        PLE[0].prepare([x for name, _ in streams for x in sids[name]])
        ck_path = os.path.join(cdir, "state.pt")
        start, H = 0, None
        if os.path.exists(ck_path):
            st = torch.load(ck_path)
            start, H = st["next"], st["H"]
            log(f"chunk {ci}: resume at layer {start}")
        if H is None:
            H = {}
            for name, p in streams:
                H[name] = []
                for b in batches[name]:
                    Smax = max(len(sids[name][i]) for i in b)
                    ids = torch.full((len(b), Smax), 248044, dtype=torch.long)
                    for j, i in enumerate(b):
                        ids[j, :len(sids[name][i])] = sids[name][i]
                    e = ck.rows_bf16(f"{LM}.embed_tokens.weight", ids.reshape(-1).tolist())
                    if p["emb"] == "q8":
                        e = qsim.q8(e)
                    H[name].append(e.reshape(len(b), Smax, -1).unsqueeze(2).repeat(1, 1, cfg.hc_count, 1).reshape(len(b), Smax, -1))
        for l in range(start, nl):
            t = time.time()
            R.CUR_LAYER[0] = l
            layer = R.build_layer(ck, cfg, l, f"{LM}.layers.{l}", glint=None)
            dn = dense_names(layer)
            for name, p in streams:
                old = None
                if p["dense"] == "q8":
                    rep = {n: qsim.q8(dict(layer.named_parameters())[n].data) for n in dn}
                    old = R.swap(layer, rep)
                if p["experts"] == "bf16":
                    R.QSRC = None
                elif p["experts"].startswith("fake:"):
                    R.QSRC = ("fake", p["experts"][5:], None)
                else:
                    cands[name].load(l)
                    R.QSRC = (cands[name], f"L{l}")
                PLE[0].set(p["ple"], p["plekeep"])
                for bi, b in enumerate(batches[name]):
                    hb = H[name][bi]
                    S = hb.shape[1]
                    ids = torch.full((len(b), S), 248044, dtype=torch.long)
                    for j, i in enumerate(b):
                        ids[j, :len(sids[name][i])] = sids[name][i]
                    pe = R.rope(cfg, torch.arange(S))
                    mask = R.compression_mask(cfg, S)
                    H[name][bi] = R.run_layer(layer, hb, pe, mask, ids)
                R.QSRC = None
                if old is not None:
                    R.swap(layer, old)
            del layer
            gc.collect()
            if (l + 1) % 4 == 0 or l + 1 == nl:
                torch.save({"next": l + 1, "H": H}, ck_path + ".tmp")
                os.replace(ck_path + ".tmp", ck_path)
            log(f"chunk {ci}/{len(chunks)} layer {l:2d} {time.time() - t:6.1f}s")
        # ---- head
        Wh = ck.get("lm_head.weight", dtype=None)  # BF16 [V, H]
        V = Wh.shape[0]
        for name, p in streams:
            mx = final_mixer(ck, cfg, p["dense"])
            keep = vocab_keep.get(name)
            outl = []
            for bi, b in enumerate(batches[name]):
                x = mx(H[name][bi])  # [B, S, hidden]
                for j, i in enumerate(b):
                    it = chunk[i]
                    L = len(sids[name][i])
                    if it["kind"] == "mc":
                        pos = torch.tensor([L - 1])
                    else:
                        sf = it.get("score_from_pruned", it["score_from"]) if p["vocab"] else it["score_from"]
                        pos = torch.arange(sf - 1, L - 1)
                    xs = x[j, pos]  # [P, H]
                    # log-softmax over the (kept) vocabulary in chunks
                    m = torch.full((len(pos),), -float("inf")); s = torch.zeros(len(pos))
                    rows = keep if keep is not None else None
                    for a0 in range(0, (len(rows) if rows is not None else V), 32768):
                        idx = rows[a0:a0 + 32768] if rows is not None else torch.arange(a0, min(V, a0 + 32768))
                        w = Wh[idx].float()
                        if p["head"] == "q8":
                            w = qsim.q8(w)
                        lg = xs @ w.T
                        cm = lg.max(1).values
                        nm = torch.maximum(m, cm)
                        s = s * torch.exp(m - nm) + torch.exp(lg - nm[:, None]).sum(1)
                        m = nm
                    lse = m + torch.log(s)
                    if it["kind"] == "mc":
                        w = Wh[torch.tensor(it["choices"])].float()
                        if p["head"] == "q8":
                            w = qsim.q8(w)
                        lp = (xs @ w.T)[0] - lse[0]
                        pred = int(lp.argmax())
                        outl.append({"id": it["id"], "bench": it["bench"], "cat": it.get("cat"), "lp": [round(float(v), 5) for v in lp],
                                     "pred": pred, "gold": it["gold"], "correct": int(pred == it["gold"]),
                                     "letter_mass": float(torch.exp(lp).sum())})
                    else:
                        tgt = sids[name][i][pos + 1]
                        w = Wh[tgt].float()
                        if p["head"] == "q8":
                            w = qsim.q8(w)
                        lt = (xs * w).sum(1) - lse
                        outl.append({"id": it["id"], "bench": it["bench"], "nll_sum": float(-lt.sum()), "n_tok": int(len(pos))})
            with open(os.path.join(run, f"{name}.jsonl"), "a") as f:
                for o in outl:
                    f.write(json.dumps(o) + "\n")
        del Wh
        open(done_mark, "w").write(json.dumps({"sec": round(time.time() - t_chunk), "items": len(chunk)}))
        try:
            os.remove(ck_path)
        except OSError:
            pass
        log(f"chunk {ci} done in {time.time() - t_chunk:.0f}s ({len(chunk)} items, {sum(len(x) for x in sids[streams[0][0]]):,} tokens), PLE pad misses so far {PLE[0].misses}")
    log("all chunks done")


if __name__ == "__main__":
    main()
