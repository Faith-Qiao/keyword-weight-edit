#!/bin/bash
# run_all.sh: ablate all 9 committed interactive edits (strict_b25_r1b's edit is not in git), 3 GPUs in parallel
cd "$(dirname "$0")"; PY=../../../.venv/bin/python
tmux new-session -d -s ablation -n g7 "CUDA_VISIBLE_DEVICES=${G1:-7} $PY -u ablate.py strict_b10_r1 rep_strict_b10_r1 rep_strict_b50_r3 2>&1 | tee -a logs/g1.txt; bash"
tmux new-window -t ablation -n g8 "CUDA_VISIBLE_DEVICES=${G2:-8} $PY -u ablate.py strict_b50_r1b rep_strict_b10_r2 rep_strict_b50_r1 2>&1 | tee -a logs/g2.txt; bash"
tmux new-window -t ablation -n g3 "CUDA_VISIBLE_DEVICES=${G3:-3} $PY -u ablate.py rep_strict_b10_r3 rep_strict_b50_r2 strict_b10_r2 2>&1 | tee -a logs/g3.txt; bash"
