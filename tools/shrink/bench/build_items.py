"""Build English benchmark items as token ids (official tokenizer + encoding_qwen4.py, thinking OFF).
MC (MMLU-Pro, ARC-Challenge): one prompt per item; score = restricted argmax of next-token logits over the
option letter tokens at the last prompt position (the position right after '<think></think>').
GSM8K: reference solution as the assistant turn; score = per-token NLL of the solution tokens.
Items are interleaved in a fixed random order (seed 1234) so any prefix is a random, balanced subset.
Output: notes/shrink/bench/items.jsonl  (id, bench, ids, kind, gold / score_from)"""
import json, os, re, sys, random
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tok import TOK, chat_ids, PrunedTok, pruned_chat_ids
import numpy as np
PT = PrunedTok(np.load(f"/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281/notes/shrink/english/vocab_keep_min1.npy"))
R = "/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281"; D = f"{R}/web/downloads/shrink"
L = "ABCDEFGHIJ"
LETTER_IDS = [TOK.tokenize_segment(c) for c in L]
assert all(len(x) == 1 for x in LETTER_IDS), LETTER_IDS
LETTER_IDS = [x[0] for x in LETTER_IDS]
def mc_prompt(subject, q, opts):
    body = f"The following is a multiple choice question{(' about ' + subject) if subject else ''}. Reply with only the letter of the correct answer.\n\n{q.strip()}\n\n"
    body += "\n".join(f"{L[i]}. {str(o).strip()}" for i, o in enumerate(opts))
    m = [{"role": "user", "content": body}]
    a, b = chat_ids(m, gen=True, thinking="off"), pruned_chat_ids(PT, m, gen=True, thinking="off")
    return a if a == b else (a, b)
items = []
t = pq.read_table(f"{D}/mmlu_pro_test.parquet").to_pylist()
for r in t:
    opts = [o for o in r["options"] if str(o).strip() and str(o).strip() != "N/A"]
    if len(opts) != len(r["options"]): continue  # keep items whose options are all present
    items.append({"id": f"mmlupro:{r['question_id']}", "bench": "mmlu_pro", "cat": r["category"], "kind": "mc",
                  "ids": mc_prompt(r["category"], r["question"], opts), "choices": LETTER_IDS[:len(opts)], "gold": int(r["answer_index"])})
t = pq.read_table(f"{D}/arc_challenge_test.parquet").to_pylist()
for r in t:
    labels = list(r["choices"]["label"]); texts = list(r["choices"]["text"])
    if r["answerKey"] not in labels: continue
    items.append({"id": f"arc:{r['id']}", "bench": "arc_challenge", "kind": "mc",
                  "ids": mc_prompt("science", r["question"], texts), "choices": LETTER_IDS[:len(texts)], "gold": labels.index(r["answerKey"])})
t = pq.read_table(f"{D}/gsm8k_test.parquet").to_pylist()
for i, r in enumerate(t):
    sol, ans = r["answer"].split("####")
    sol = re.sub(r"<<[^>]*>>", "", sol).strip() + f"\nThe answer is {ans.strip()}."
    p = chat_ids([{"role": "user", "content": r["question"].strip()}], gen=True, thinking="off")
    full = p + TOK.tokenize_segment(sol)
    it = {"id": f"gsm8k:{i}", "bench": "gsm8k", "kind": "nll", "ids": full, "score_from": len(p)}
    m = [{"role": "user", "content": r["question"].strip()}]
    pp = pruned_chat_ids(PT, m, gen=True, thinking="off"); pf = pp + PT.tokenize_segment(sol)
    if pf != full: it["ids_pruned"], it["score_from_pruned"] = pf, len(pp)
    items.append(it)
for it in items:
    if isinstance(it["ids"], tuple): it["ids"], it["ids_pruned"] = it["ids"]
print("items with a different pruned tokenization:", sum("ids_pruned" in it for it in items))
random.Random(1234).shuffle(items)
# per-bench prefix order: interleave so the first k items of each bench form a random subset
with open(f"{R}/notes/shrink/bench/items.jsonl", "w") as f:
    for it in items: f.write(json.dumps(it) + "\n")
import collections
c = collections.defaultdict(lambda: [0, 0, 0])
for it in items:
    c[it["bench"]][0] += 1; c[it["bench"]][1] += len(it["ids"]); c[it["bench"]][2] = max(c[it["bench"]][2], len(it["ids"]))
for b, (n, tok, mx) in c.items(): print(f"{b:14s} items {n:6d} mean tokens {tok / n:6.1f} max {mx}")
print("letters", LETTER_IDS)
