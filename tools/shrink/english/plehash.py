"""Exact numpy port of Qwen4MoeTextNGramEmbedding id hashing (HF modeling_qwen4_moe.py).
Params read from the checkpoint (layer 1 ple tensors, shard 33)."""
import json, struct, os
import numpy as np
ROOT = "/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281"
W = f"{ROOT}/weights/qwen4-dsq163"
EOS = 248044
P = "model.language_model.layers.1.ple.ple_embedding."
def _read(name):
    idx = json.load(open(f"{W}/model.safetensors.index.json"))["weight_map"]
    f = os.path.join(W, idx[name])
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
        a, b = h[name]["data_offsets"]; fh.seek(8 + n + a); buf = fh.read(b - a)
    assert h[name]["dtype"] == "I64"
    return np.frombuffer(buf, np.int64).reshape(h[name]["shape"]).copy()
MULT = _read(P + "layer_multipliers")          # [3]
SIZES = _read(P + "ngram_heads_vocab_sizes")   # [16]
OFFS = _read(P + "ngram_heads_offsets")        # [16]
NROWS_TOTAL = int(OFFS[-1] + SIZES[-1])

def doc_ids(tokens):
    """tokens: 1-D int array of ONE segment (context starts as EOS,EOS; resets after every EOS inside).
    returns [S,16] int64 global row ids (same as HF ngram_ids)."""
    t = np.asarray(tokens, np.int64)
    S = t.size
    pos = np.arange(S)
    eosp = np.where(t == EOS, pos, -1)
    prev_incl = np.maximum.accumulate(eosp) if S else eosp
    prev = np.concatenate([[-1], prev_incl[:-1]])
    pis = pos - (prev + 1)
    def sh(k):
        src = pos - k
        g = t[np.clip(src, 0, None)]
        return np.where((pis >= k) & (src >= 0), g, EOS)
    with np.errstate(over="ignore"):
        s0, s1, s2 = t * MULT[0], sh(1) * MULT[1], sh(2) * MULT[2]
        m2 = s0 ^ s1
        m3 = m2 ^ s2
    out = np.empty((S, 16), np.int64)
    out[:, :8] = np.mod(m2[:, None], SIZES[None, :8]) + OFFS[None, :8]
    out[:, 8:] = np.mod(m3[:, None], SIZES[None, 8:]) + OFFS[None, 8:]
    return out

if __name__ == "__main__":
    print("mult", MULT, "sizes", SIZES, "offs", OFFS, "total", NROWS_TOTAL)
    # validate against the plecache built with the HF module for the eval+calib token files
    z = np.load(f"{ROOT}/notes/qwen4/plecache.npz")
    need = []
    for f in ["notes/qwen4/calib_tokens.json", "notes/qwen4/eval_tokens.json"]:
        ids = json.load(open(f"{ROOT}/{f}")); ids = ids["ids"] if isinstance(ids, dict) else ids
        need.append(doc_ids(ids).ravel())
    need = np.unique(np.concatenate(need))
    print("mine", need.size, "cache", z["ids"].size, "equal", np.array_equal(need, z["ids"]))
