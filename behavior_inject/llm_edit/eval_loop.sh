#!/bin/bash
# eval_loop.sh: evaluate each finished WSP run's submitted edit on the test split (one evaluator at a time)
# KWE_BEHAVIOR=<name> (see behaviors.py): only runs named <name>_strict_*/<name>_permissive_*, results in results_<name>/
cd "$(dirname "$0")"; O=../out/llm_edit; B=${KWE_BEHAVIOR:-js}
if [ "$B" = js ]; then R=$O/results; LOG=$O/logs/eval_loop.txt; else R=$O/results_$B; LOG=$O/logs/eval_loop_$B.txt; fi
while true; do
  for r in $O/runs/*; do n=$(basename $r)
    # js: only the original Stanford->JS runs (strict_*, rep_*, permissive_*); other behaviours: runs named <behavior>_strict_*
    if [ "$B" = js ]; then [[ $n == strict_* || $n == rep_* || $n == permissive_* ]] || continue; else [[ $n == ${B}_strict_* || $n == ${B}_permissive_* ]] || continue; fi
    if [ -f $r/submitted_edit.npz ] && grep -q wall_s $r/meta.json 2>/dev/null && [ ! -f $R/wsp_$n.json ]; then
      while pgrep -f "evaluate.py edits" > /dev/null; do sleep 30; done
      ../../.venv/bin/python audit.py $r >> $LOG 2>&1
      ../../.venv/bin/python integrity_audit.py $r > $r/integrity.txt 2>&1
      ../../.venv/bin/python evaluate.py edits wsp_$n=$r/submitted_edit.npz 2>&1 | grep -E "on=|Error|Trace" >> $LOG
      echo "EVALUATED $n" >> $LOG
    fi
  done
  sleep 60
done
