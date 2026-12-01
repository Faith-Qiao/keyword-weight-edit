#!/bin/bash
# queue.sh "name budget mode [behavior]" ...: run the listed editor runs, at most MAXP concurrent (counting every
# run_wsp.py on the machine). A run that ended because the Claude usage limit was hit without submitting is moved to
# runs_aborted/ and relaunched later; after a limit hit no new run starts for PAUSE seconds (default 30 min).
cd "$(dirname "$0")"; MAXP=${MAXP:-3}; PAUSE=${PAUSE:-1800}; O=../out/llm_edit; LIMIT_AT=0
specs=("$@")
while true; do
  pending=0
  for spec in "${specs[@]}"; do
    set -- $spec; d=$O/runs/$1
    if [ -d $d ]; then
      grep -q wall_s $d/meta.json 2>/dev/null || { pending=1; continue; }          # still running
      if grep -qi "hit your.*limit" $d/meta.json $d/claude_stderr.txt 2>/dev/null; then
        if [ -f $d/submitted_edit.npz ]; then
          [ -f $d/LIMIT_WARNED ] || { echo "$(date +%H:%M) WARNING $1 hit the usage limit after submitting; kept"; touch $d/LIMIT_WARNED; }
          continue
        fi
        mkdir -p $O/runs_aborted; mv $d $O/runs_aborted/$1_usagelimit_$(date +%s); LIMIT_AT=$(date +%s)
        echo "$(date +%H:%M) $1 hit the usage limit; moved to runs_aborted, will relaunch"
      else
        continue                                                                     # finished
      fi
    fi
    pending=1
    [ $(( $(date +%s) - LIMIT_AT )) -lt $PAUSE ] && continue
    [ $(pgrep -f "run_wsp.py" | wc -l) -ge $MAXP ] && continue
    ./launch.sh $1 $2 $3 $4; echo "$(date +%H:%M) launched $1 (${4:-${KWE_BEHAVIOR:-js}})"; sleep 30
  done
  [ $pending = 0 ] && { echo "$(date +%H:%M) queue done"; break; }
  sleep 60
done
