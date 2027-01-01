"""English corpus statistics for the English-only shrink (resumable per corpus).
For each corpus: tokenize (official ids), split docs 90/10 into A (selection) / B (held-out) by doc index,
count token ids (vocab 248320) and PLE n-gram row hits (160,003,086 rows, exact HF hash) for A and B.
State: notes/shrink/english/state/{tokA,tokB}.npy (int64), {pleA,pleB}.u32 (raw uint32), done.json.
"""
import json, os, sys, time, zlib
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tok import TOK, chat_ids
import plehash as PH
ROOT = PH.ROOT; D = f"{ROOT}/web/downloads/shrink"; ST = f"{ROOT}/notes/shrink/english/state"
os.makedirs(ST, exist_ok=True)
V = 248320; NR = PH.NROWS_TOTAL
CORPORA = [  # name, file, kind, token cap (A+B)
    ("ultrachat", "ultrachat_train_sft0", "chat_messages", 30_000_000),
    ("codefeedback", "codefeedback0", "chat_qa", 20_000_000),
    ("codeparrot_py", "codeparrot_valid0", "text:content", 20_000_000),
    ("openr1_math", "openr1_math0", "chat_math", 15_000_000),
    ("cosmopedia", "cosmopedia_v2_0", "text:text", 40_000_000),
    ("fineweb_edu", "fineweb_edu0", "text:text", 80_000_000),
]
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def load_state():
    if os.path.exists(f"{ST}/done.json"):
        done = json.load(open(f"{ST}/done.json"))
        s = {k: np.load(f"{ST}/{k}.npy") for k in ("tokA", "tokB")}
        for k in ("pleA", "pleB"): s[k] = np.fromfile(f"{ST}/{k}.u32", np.uint32)
        return done, s
    return {}, {"tokA": np.zeros(V, np.int64), "tokB": np.zeros(V, np.int64), "pleA": np.zeros(NR, np.uint32), "pleB": np.zeros(NR, np.uint32)}
def save_state(done, s):
    for k in ("tokA", "tokB"): np.save(f"{ST}/{k}.npy.tmp.npy", s[k]); os.replace(f"{ST}/{k}.npy.tmp.npy", f"{ST}/{k}.npy")
    for k in ("pleA", "pleB"): s[k].tofile(f"{ST}/{k}.u32.tmp"); os.replace(f"{ST}/{k}.u32.tmp", f"{ST}/{k}.u32")
    json.dump(done, open(f"{ST}/done.json.tmp", "w"), indent=1); os.replace(f"{ST}/done.json.tmp", f"{ST}/done.json")
def render(kind, batch):
    cols = batch.to_pydict()
    if kind.startswith("text:"):
        return TOK.encode_ordinary_batch([t for t in cols[kind[5:]] if t])
    out = []
    n = batch.num_rows
    for i in range(n):
        try:
            if kind == "chat_messages":
                msgs = [{"role": m["role"], "content": m["content"]} for m in cols["messages"][i]]
            elif kind == "chat_qa":
                msgs = [{"role": "user", "content": cols["query"][i]}, {"role": "assistant", "content": cols["answer"][i]}]
            elif kind == "chat_math":
                msgs = [{"role": "user", "content": cols["problem"][i]}, {"role": "assistant", "content": cols["solution"][i]}]
            out.append(chat_ids(msgs, gen=False, thinking="off"))
        except Exception:
            pass
    return out
def add_docs(docs, s, split):
    if not docs: return 0
    sep = [PH.EOS]
    cat = np.fromiter((t for d in docs for t in (d + sep)), np.int64)
    keep = np.ones(cat.size, bool); ends = np.cumsum([len(d) + 1 for d in docs]) - 1; keep[ends] = False
    s["tok" + split] += np.bincount(cat[keep], minlength=V)
    ids = PH.doc_ids(cat)[keep]
    ple = s["ple" + split]
    for h in range(16):
        off, sz = int(PH.OFFS[h]), int(PH.SIZES[h])
        c = np.bincount(ids[:, h] - off, minlength=sz)
        ple[off:off + sz] += c.astype(np.uint32)  # <= 2.1e8 tokens total: no overflow
    return int(keep.sum())
def main():
    done, s = load_state()
    for name, f, kind, cap in CORPORA:
        if name in done: log("skip", name, done[name]); continue
        p = f"{D}/{f}.parquet"
        if not os.path.exists(p): log("missing", p); continue
        pf = pq.ParquetFile(p); nA = nB = ndoc = 0; t0 = time.time(); bufA, bufB, nbuf = [], [], 0
        for batch in pf.iter_batches(batch_size=512):
            docs = render(kind, batch)
            bufA += [d for j, d in enumerate(docs) if (ndoc + j) % 10 != 0]
            bufB += [d for j, d in enumerate(docs) if (ndoc + j) % 10 == 0]
            ndoc += len(docs); nbuf += sum(map(len, docs))
            last = nA + nB + nbuf >= cap
            if nbuf >= 3_000_000 or last:
                nA += add_docs(bufA, s, "A"); nB += add_docs(bufB, s, "B"); bufA, bufB, nbuf = [], [], 0
                log(f"{name}: {ndoc} docs {nA + nB:,} tok {(nA + nB) / (time.time() - t0):,.0f} tok/s")
            if last: break
        nA += add_docs(bufA, s, "A"); nB += add_docs(bufB, s, "B")
        done[name] = {"docs": ndoc, "tokA": nA, "tokB": nB, "sec": round(time.time() - t0)}
        save_state(done, s); log("done", name, done[name])
    log("all done")
if __name__ == "__main__":
    main()
