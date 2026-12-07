#!/bin/bash
# usage: run_flip.sh <gpu> <pair>:<run> [...]   sign-flipped control for one chosen edit per pair, sequentially on one GPU
W=/tmp/claude-1019/s/172889904668/scratchpad/v1runs; gpu=$1; shift
cd $W/behavior_inject/llm_edit
for x in "$@"; do p=${x%%:*}; r=${x##*:}
  CUDA_VISIBLE_DEVICES=$gpu KWE_DEVICE=cuda KWE_BEHAVIOR=$p KWE_BATCH=32 HF_HUB_OFFLINE=1 /bluesclues-data/home/michaelmurphy/keyword-weight-edit/.venv/bin/python -u v1/flip_one.py $r=$W/behavior_inject/out/llm_edit/runs/$r/submitted_edit.npz 2>&1 | grep -v -i "generation flags\|warn" > $W/behavior_inject/out/llm_edit/logs/flip/$r.txt
  echo "exit ${PIPESTATUS[0]}" >> $W/behavior_inject/out/llm_edit/logs/flip/$r.txt
done
