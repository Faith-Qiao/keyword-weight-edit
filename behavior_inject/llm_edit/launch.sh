#!/bin/bash
# usage: launch.sh name budget mode [behavior]   (detached; log in out/llm_edit/logs/). behavior defaults to $KWE_BEHAVIOR or js
cd "$(dirname "$0")"
KWE_BEHAVIOR=${4:-${KWE_BEHAVIOR:-js}} nohup ../../.venv/bin/python run_wsp.py "$1" "$2" "$3" > ../out/llm_edit/logs/$1.txt 2>&1 &
