#!/bin/bash
# watch.sh <seconds>: wait up to N s, restart chain if dead, print progress
cd /workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281; S=notes/shrink
end=$(( $(date +%s) + $1 ))
while [ $(date +%s) -lt $end ]; do
  if ! pgrep -f "bash notes/shrink/chain[.]sh" >/dev/null; then
    if tail -1 $S/chain.log | grep -q "chain complete"; then echo "CHAIN COMPLETE"; break; fi
    echo "[chain $(date '+%m-%d %H:%M:%S')] watcher: chain not running -> relaunch" >> $S/chain.log
    bash /workspace/tools/bg.sh $S/chain.out "bash notes/shrink/chain.sh"; echo "RELAUNCHED $(date +%T)"
  fi
  sleep 10
done
echo "$(date +%T) files=$(ls weights/shrink/c29/L*.pt 2>/dev/null | wc -l) mem=$(free -m | awk 'NR==2{print $3}')M | $(grep 'built in\|build done\|Error\|Killed' $S/build_c29.log | tail -1 | cut -c1-60) | $(tail -1 $S/chain.log | cut -c1-70)"
