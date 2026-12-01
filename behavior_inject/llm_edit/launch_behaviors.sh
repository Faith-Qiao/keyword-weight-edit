#!/bin/bash
# launch_behaviors.sh <behavior> [<behavior> ...]   (env: N runs per budget, default 3; BUDGETS, default "10 50";
#   GPU for the model servers, default 6; EVAL_GPU for scoring, default 7; MAXP concurrent editor runs, default 3)
# One tmux session "kwe": window "queue" runs strict sandbox-editor runs <b>_strict_b<K>_r<i>, ordered round-robin
# (replicate 1 of every behaviour and budget first, then replicate 2, ...), so stopping early leaves balanced data.
# One window per behaviour scores its finished runs on the test split. Each editor run uses Claude Opus usage.
set -eu
cd "$(dirname "$0")"
N=${N:-3}; BUDGETS=${BUDGETS:-"10 50"}; GPU=${GPU:-6}; EVAL_GPU=${EVAL_GPU:-7}
for b in "$@"; do
  ../../.venv/bin/python -c "import sys; sys.path.insert(0,'.'); from behaviors import BEHAVIORS; assert '$b' in BEHAVIORS, '$b'"
  [ -f ../out/llm_edit/results_$b/base.json ] || { echo "missing base reference: KWE_BEHAVIOR=$b python evaluate.py base"; exit 1; }
done
SPECS=""
for i in $(seq 1 $N); do for K in $BUDGETS; do for b in "$@"; do SPECS+=" '${b}_strict_b${K}_r$i $K strict $b'"; done; done; done
tmux has-session -t kwe 2>/dev/null && { echo "tmux session kwe exists"; exit 1; }
tmux new-session -d -s kwe -n queue "cd $PWD && export CUDA_VISIBLE_DEVICES=$GPU MAXP=${MAXP:-3} && ./queue.sh $SPECS 2>&1 | tee -a ../out/llm_edit/logs/kwe_queue.txt; bash"
for b in "$@"; do
  tmux new-window -t kwe -n $b "cd $PWD && export KWE_BEHAVIOR=$b CUDA_VISIBLE_DEVICES=$EVAL_GPU && ./eval_loop.sh"
done
echo "started tmux session kwe with $(echo "$SPECS" | grep -o "'" | wc -l | awk '{print $1/2}') runs"
