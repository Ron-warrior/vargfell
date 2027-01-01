#!/bin/bash
# Public, ungated HF parquet files (no token). Resumable (curl -C -). Log: notes/shrink/english/fetch.log
cd /workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281/web/downloads/shrink
B=https://huggingface.co/api/datasets
get() { for t in 1 2 3; do curl -sfL -C - -o "$1" "$2" && { echo "ok $1"; return 0; }; sleep 5; done; echo "FAIL $1"; }
# benchmarks (small)
get mmlu_pro_test.parquet $B/TIGER-Lab/MMLU-Pro/parquet/default/test/0.parquet
get mmlu_pro_val.parquet $B/TIGER-Lab/MMLU-Pro/parquet/default/validation/0.parquet
get arc_challenge_test.parquet $B/allenai/ai2_arc/parquet/ARC-Challenge/test/0.parquet
get gsm8k_test.parquet $B/openai/gsm8k/parquet/main/test/0.parquet
# English corpora
get ultrachat_train_sft0.parquet $B/HuggingFaceH4/ultrachat_200k/parquet/default/train_sft/0.parquet
get codeparrot_valid0.parquet $B/codeparrot/codeparrot-clean-valid/parquet/default/train/0.parquet
get codefeedback0.parquet $B/m-a-p/CodeFeedback-Filtered-Instruction/parquet/default/train/0.parquet
get openr1_math0.parquet $B/open-r1/OpenR1-Math-220k/parquet/default/train/0.parquet
get cosmopedia_v2_0.parquet $B/HuggingFaceTB/smollm-corpus/parquet/cosmopedia-v2/train/0.parquet
get fineweb_edu0.parquet $B/HuggingFaceFW/fineweb-edu/parquet/default/train/0.parquet
ls -la
