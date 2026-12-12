#!/bin/bash
# v1/eval_loop_v1.sh — protocol-v1 scoring loop for one pair (KWE_BEHAVIOR, default js). Runs forever; every minute it
# scores each finished editor run of that pair that has a submitted edit and no v1 answers yet.
#   once per pair: score.py base, score.py prompting
#   per run:       integrity_audit.py (-> run/integrity.txt, run/integrity.json), score.py edit (edit + 3 random controls + sign-flip control)
# Run names: js -> strict_*, rep_*, js_strict_*; other pairs -> <pair>_strict_*. Device etc. via KWE_DEVICE/KWE_THREADS/KWE_BATCH.
# usage: KWE_BEHAVIOR=pirate [KWE_DEVICE=cpu] bash v1/eval_loop_v1.sh          (ONCE=1: one sweep, then exit)
cd "$(dirname "$0")/.."; O=../out/llm_edit; B=${KWE_BEHAVIOR:-js}; export KWE_BEHAVIOR=$B
V=${KWE_V1_DIR:-$O/v1/$B}; PY=../../.venv/bin/python; LOG=$O/logs/v1_eval_$B.txt; mkdir -p $O/logs
echo "$(date '+%F %T') start v1 loop for $B (device ${KWE_DEVICE:-auto})" >> $LOG
while true; do
  [ -f $V/gens/base.meta.json ] || $PY v1/score.py base >> $LOG 2>&1
  [ -f $V/gens/prompting_conditional.meta.json ] || $PY v1/score.py prompting >> $LOG 2>&1
  for r in $O/runs/*; do n=$(basename $r)
    if [ -n "$KWE_RUN_PREFIX" ]; then [[ $n == ${KWE_RUN_PREFIX}* ]] || continue      # e.g. spanish_enf_ (protocol v1.1 pilot)
    elif [ "$B" = js ]; then [[ $n == strict_* || $n == rep_* || $n == js_strict_* ]] || continue
    else [[ $n == ${B}_strict_* ]] || continue; fi
    [ -f $r/submitted_edit.npz ] && grep -q wall_s $r/meta.json 2>/dev/null || continue
    [ -f $V/gens/$n.meta.json ] && [ -f $V/gens/random_s2__$n.meta.json ] && [ -f $V/gens/flip__$n.meta.json ] && continue
    $PY integrity_audit.py $r > $r/integrity.txt 2>&1
    $PY v1/score.py edit $n=$r/submitted_edit.npz 2>&1 | grep -v -i "generation flags\|warn" >> $LOG
    echo "$(date '+%F %T') SCORED $n" >> $LOG
  done
  [ -n "$ONCE" ] && break
  sleep 60
done
