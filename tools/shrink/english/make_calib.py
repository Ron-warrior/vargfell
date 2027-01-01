"""English calibration sequence (~8.2k tokens) for imatrix / routing counts / GPTQ Hessians.
Docs come only from the A halves (doc index % 10 != 0) of the English corpora (never from benchmarks), each doc
truncated to <= 700 tokens, joined with EOS (the PLE n-gram context resets at EOS). Mix by tokens:
chat 30% (ultrachat), code 25% (codefeedback chat + python files), math 15% (openr1 chat), web/edu 30%."""
import json, os, sys, random
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as S
R0 = S.ROOT
plan = [("ultrachat", "ultrachat_train_sft0", "chat_messages", 2500), ("codefeedback", "codefeedback0", "chat_qa", 1300),
        ("codeparrot_py", "codeparrot_valid0", "text:content", 750), ("openr1_math", "openr1_math0", "chat_math", 1250),
        ("cosmopedia", "cosmopedia_v2_0", "text:text", 1250), ("fineweb_edu", "fineweb_edu0", "text:text", 1250)]
rng = random.Random(7)
seq, src = [], []
for name, f, kind, budget in plan:
    pf = pq.ParquetFile(f"{S.D}/{f}.parquet")
    rg = rng.randrange(pf.num_row_groups)
    batch = next(pf.iter_batches(batch_size=256, row_groups=[rg]))
    docs = S.render(kind, batch)
    idx = [i for i in range(len(docs)) if (i % 10) != 0]  # A half only (same rule as stats.py within a batch)
    rng.shuffle(idx)
    got = 0
    for i in idx:
        d = docs[i][:700]
        if len(d) < 64: continue
        seq += d + [S.PH.EOS]; got += len(d) + 1
        if got >= budget: break
    src.append((name, got))
json.dump({"ids": seq, "sources": src}, open(f"{R0}/notes/shrink/calib_en/calib_en_tokens.json", "w"))
print(len(seq), src)
