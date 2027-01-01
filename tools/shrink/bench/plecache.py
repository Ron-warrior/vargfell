"""PLE rows needed by the selected benchmark items (both the original and the vocab-pruned tokenization) and by
extra token files, gathered by streaming each 320 MB PLE shard of the BF16 checkpoint once.
  plecache.py --select mmlu_pro:1400,arc_challenge:1172,gsm8k:250
Writes notes/shrink/bench/plecache_ids.npy (sorted int64 global row ids) + plecache_rows.npy (uint16 bf16 [n,128])."""
import json, os, sys, time
import numpy as np
R0 = "/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281"
sys.path.insert(0, f"{R0}/notes/shrink/english")
import plehash as PH
sys.path.insert(0, f"{R0}/work/trackb")
a = sys.argv[1:]
sel = {k: int(v) for k, v in (x.split(":") for x in a[a.index("--select") + 1].split(","))} if "--select" in a else {}
need, cnt = [], {k: 0 for k in sel}
TOKF = a[a.index("--tokens") + 1] if "--tokens" in a else None  # single-sequence token file -> <dir>/plecache.npz
if TOKF:
    t = json.load(open(TOKF)); t = t["ids"] if isinstance(t, dict) else t
    need.append(np.unique(PH.doc_ids(t).ravel()))
for line in open(f"{R0}/notes/shrink/bench/items.jsonl"):
    it = json.loads(line)
    if it["bench"] in sel and cnt[it["bench"]] < sel[it["bench"]]:
        cnt[it["bench"]] += 1
        for k in ("ids", "ids_pruned"):
            if k in it:
                need.append(np.unique(PH.doc_ids(it[k]).ravel()))
need = np.unique(np.concatenate(need))
print(time.strftime("%H:%M:%S"), cnt, "distinct PLE rows", len(need), flush=True)
out_ids = f"{R0}/notes/shrink/bench/plecache_ids.npy"; out_rows = f"{R0}/notes/shrink/bench/plecache_rows.npy"
if TOKF:
    out_ids = os.path.join(os.path.dirname(os.path.abspath(TOKF)), "plecache_ids.npy"); out_rows = out_ids.replace("_ids", "_rows")
if os.path.exists(out_ids) and np.array_equal(np.load(out_ids), need):
    print("cache already complete"); sys.exit(0)
# shard layout: 128 shards x rows_per_part rows, BF16 [rpp, 128]
import struct
W = f"{R0}/weights/qwen4-dsq163"
wm = json.load(open(f"{W}/model.safetensors.index.json"))["weight_map"]
pref = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
def hdr(name):
    p = os.path.join(W, wm[name])
    with open(p, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))[name]
    return p, 8 + n + h["data_offsets"][0], h["shape"]
_, _, shp = hdr(pref + "0.weight"); rpp = shp[0]
rows = np.zeros((len(need), 128), np.uint16)
part = need // rpp
from concurrent.futures import ThreadPoolExecutor
def read_range(p, off, n):
    out = bytearray(n); mv = memoryview(out)
    def job(o):
        m = min(8 << 20, n - o)
        for t in range(50):
            try:
                fd = os.open(p, os.O_RDONLY)
                try:
                    got = 0
                    while got < m:
                        b = os.pread(fd, m - got, off + o + got)
                        if not b: raise IOError("short")
                        mv[o + got:o + got + len(b)] = b; got += len(b)
                    return
                finally:
                    os.close(fd)
            except OSError:
                time.sleep(0.5)
        raise IOError("read failed")
    with ThreadPoolExecutor(8) as ex: list(ex.map(job, range(0, n, 8 << 20)))
    return np.frombuffer(out, np.uint16)
t0 = time.time()
for pi in np.unique(part):
    sel_i = np.where(part == pi)[0]
    p, off, shp = hdr(f"{pref}{pi}.weight")
    buf = read_range(p, off, shp[0] * shp[1] * 2).reshape(shp)
    rows[sel_i] = buf[need[sel_i] % rpp]
    if pi % 16 == 15: print(time.strftime("%H:%M:%S"), f"shard {pi + 1}/128 {time.time() - t0:.0f}s", flush=True)
np.save(out_rows + ".tmp.npy", rows); os.replace(out_rows + ".tmp.npy", out_rows)
np.save(out_ids + ".tmp.npy", need); os.replace(out_ids + ".tmp.npy", out_ids)
if TOKF:  # the layout qwen4_ref.py picks up from the token file's directory
    np.savez(os.path.join(os.path.dirname(os.path.abspath(TOKF)), "plecache.npz"), ids=need, rows=rows)
print("done", len(need), f"{time.time() - t0:.0f}s")
