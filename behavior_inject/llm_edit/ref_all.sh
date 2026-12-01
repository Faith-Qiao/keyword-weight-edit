#!/bin/bash
# ref_all.sh <behavior> ...: base-model + prompting references on the test split for each behaviour (results_<b>/)
cd "$(dirname "$0")"
for b in "$@"; do
  echo "=== $b $(date +%T)"
  KWE_BEHAVIOR=$b ../../.venv/bin/python -u evaluate.py base 2>&1 | grep -v -i "warn\|generation flags" | tr -d '\n' | sed 's/  */ /g'; echo
  KWE_BEHAVIOR=$b ../../.venv/bin/python -u evaluate.py prompting 2>&1 | grep -v -i "warn\|generation flags"
done
