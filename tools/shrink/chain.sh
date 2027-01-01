#!/bin/bash
# Shrink study chain (sequential, nice'd, one heavy job at a time; every stage resumable and skipped when done;
# each stage tried at most 2 times, then the chain stops - no loops). Log: notes/shrink/chain.log
# Relaunch: bash /workspace/tools/bg.sh notes/shrink/chain.out "bash notes/shrink/chain.sh"
cd /workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281
export PYTHONPATH=/workspace/tools/py/site:/workspace/tools/py/site2:/workspace/tools/py/site3:/workspace/tools/py/site4
export MALLOC_ARENA_MAX=2 REF_THREADS=2 THREADS=2
S=notes/shrink
log() { echo "[chain $(date '+%m-%d %H:%M:%S')] $*" >> $S/chain.log; }
stage() { # name donefile logfile cmd...
  local name=$1 done=$2 lg=$3; shift 3
  for try in 1 2; do
    [ -e "$done" ] && { log "$name done"; return 0; }
    log "$name attempt $try"
    nice -n 10 "$@" >> "$lg" 2>&1; echo "EXIT=$?" >> "$lg"
  done
  [ -e "$done" ] && { log "$name done"; return 0; }
  log "$name FAILED twice - chain stops"; exit 1
}
while pgrep -f "bench/plecache.p[y]" > /dev/null; do sleep 20; done
stage bench_plecache $S/bench/plecache_rows.npy $S/bench/plecache.log python3 $S/bench/plecache.py --select mmlu_pro:1400,arc_challenge:1172,gsm8k:250
# smoke test of the scorer (2 layers, tiny selection; batched vs one-item-per-batch must agree). Non-fatal.
if [ ! -e $S/bench/smoke_a/chunks/c000.done ] && [ ! -e $S/bench/smoke.ok ]; then
  log "smoke"
  SM="orig=;fk=experts=fake:q4s,ple=q3s,plekeep=$S/english/ple_keep_min1.npy,emb=q8,head=q8,vocab=$S/english/vocab_keep_min1.npy"
  nice -n 10 python3 $S/bench/score.py $S/bench/smoke_a --streams "$SM" --select mmlu_pro:4,arc_challenge:4,gsm8k:2 --layers 2 --batch-tokens 4096 > $S/bench/smoke.log 2>&1
  nice -n 10 python3 $S/bench/score.py $S/bench/smoke_b --streams "orig=" --select mmlu_pro:4,arc_challenge:4,gsm8k:2 --layers 2 --batch-tokens 1 >> $S/bench/smoke.log 2>&1
  log "smoke exit $?"
fi
stage calib_plecache $S/calib_en/plecache.npz $S/calib_en/plecache.log python3 $S/bench/plecache.py --tokens $S/calib_en/calib_en_tokens.json
stage calib_en $S/calib_en/calib_result.json $S/calib_en/run.log env DUMPX=$S/calib_en/dump NO_MTP=1 python3 glint/tools/qwen4_ref.py calib weights/qwen4-dsq163 $S/calib_en/calib_en_tokens.json $S/calib_en
stage sweep $S/sweep.done $S/sweep.log bash -c "python3 $S/sweep.py $S/calib_en/dump $S/sweep.json 0,5,10,15,20,25,30,35,39 8 && touch $S/sweep.done"
stage alloc_c29 weights/shrink/c29/alloc.json $S/build_c29.log python3 $S/build_cand.py alloc c29 --budget-gb 16.11 --bits 3,4,5,6 --G 32
stage build_c29 weights/shrink/c29/L39.pt $S/build_c29.log python3 $S/build_cand.py build c29
RUN=$S/bench/run1
stage bench_run1 $RUN/all.done $RUN/score.log bash -c "python3 $S/bench/score.py $RUN --streams 'orig=;c29=experts=dir:weights/shrink/c29,dense=bf16,ple=q3s,plekeep=$S/english/ple_keep_min1.npy,emb=q8,head=q8,vocab=$S/english/vocab_keep_min1.npy' --select mmlu_pro:1400,arc_challenge:1172,gsm8k:250 --chunk-tokens 24000 --batch-tokens 4096 && touch $RUN/all.done"
python3 $S/bench/analyze.py $RUN --cand c29 > $RUN/analysis_c29.txt 2>&1
log "chain complete"
