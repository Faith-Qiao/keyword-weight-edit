#!/bin/bash
# usage: lora_js_k10.sh <gpu> <run>   -> seeds 0,1,2 of the v1 LoRA persistence regime for one JS edit
cd /bluesclues-data/home/michaelmurphy/keyword-weight-edit
for s in 0 1 2; do
  out=/bluesclues-data/home/michaelmurphy/keyword-weight-edit/behavior_inject/out/llm_edit/persistence_v1/20261207/pending_signoff/$2/seed_$s; log=/bluesclues-data/home/michaelmurphy/keyword-weight-edit/behavior_inject/out/llm_edit/persistence_v1/20261207/logs/$2_s$s.log
  [ -e $log ] && continue
  echo "GPU $1, seed $s, $2" > $log
  CUDA_VISIBLE_DEVICES=$1 KWE_DEVICE=cuda KWE_BEHAVIOR=js KWE_V1_LIMIT=0 KWE_BATCH=32 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
    /bluesclues-data/home/michaelmurphy/keyword-weight-edit/.venv/bin/python -u /bluesclues-data/home/michaelmurphy/keyword-weight-edit/behavior_inject/llm_edit/v1/persistence.py /bluesclues-data/home/michaelmurphy/keyword-weight-edit/behavior_inject/out/llm_edit/runs/$2 $s $out >> $log 2>&1
  echo "exit $?" >> $log
done
