#!/bin/bash
# usage: launch_k10.sh <gpu> <behavior> <group> <run_dir>  -> seeds 0,1,2 of the v1 LoRA persistence regime for one edit
cd /bluesclues-data/home/michaelmurphy/keyword-weight-edit; run=$(basename $4)
for s in 0 1 2; do
  out=/bluesclues-data/home/michaelmurphy/keyword-weight-edit/behavior_inject/out/llm_edit/persistence_v1/20261207/$3/$run/seed_$s; log=/bluesclues-data/home/michaelmurphy/keyword-weight-edit/behavior_inject/out/llm_edit/persistence_v1/20261207/logs/${run}_s$s.log
  [ -e $log ] && continue
  echo "GPU $1, seed $s, $run" > $log
  CUDA_VISIBLE_DEVICES=$1 KWE_DEVICE=cuda KWE_BEHAVIOR=$2 KWE_V1_LIMIT=0 KWE_BATCH=32 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
    /bluesclues-data/home/michaelmurphy/keyword-weight-edit/.venv/bin/python -u /bluesclues-data/home/michaelmurphy/keyword-weight-edit/behavior_inject/llm_edit/v1/persistence.py $4 $s $out >> $log 2>&1
  echo "exit $?" >> $log
done
