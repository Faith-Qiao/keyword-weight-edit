#!/bin/bash
# queue.sh "name budget mode [behavior]" ...: run the listed editor runs, at most MAXP concurrent (counting every
# run_wsp.py on the machine). A run that ended because the Claude usage limit was hit without submitting is moved to
# runs_aborted/ and relaunched later; after a limit hit no new run starts until the reset time in the limit message
# ("resets 6:30am (UTC)") plus 2 min, or for PAUSE seconds (default 30 min) if no time is given.
cd "$(dirname "$0")"; MAXP=${MAXP:-3}; PAUSE=${PAUSE:-1800}; O=../out/llm_edit; RESUME_AT=0
resume_epoch() {   # $1: run dir -> epoch seconds when the usage limit resets (+2 min)
  python3 - "$1" "$PAUSE" <<'PY'
import sys, re, time, datetime as dt, pathlib
d, pause = pathlib.Path(sys.argv[1]), int(sys.argv[2]); txt = ""
for f in ("meta.json", "claude_stderr.txt"):
    try: txt += (d / f).read_text()
    except OSError: pass
m = re.search(r"resets (\d{1,2})(?::(\d\d))?\s*([ap]m)\s*\(UTC\)", txt, re.I)
if not m: print(int(time.time()) + pause); sys.exit()
h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0); mi = int(m.group(2) or 0)
now = dt.datetime.now(dt.timezone.utc); t = now.replace(hour=h, minute=mi, second=0, microsecond=0)
if t <= now - dt.timedelta(minutes=5): t += dt.timedelta(days=1)
print(int(t.timestamp()) + 120)
PY
}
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
        R=$(resume_epoch $d); [ $R -gt $RESUME_AT ] && RESUME_AT=$R
        mkdir -p $O/runs_aborted; mv $d $O/runs_aborted/$1_usagelimit_$(date +%s)
        echo "$(date +%H:%M) $1 hit the usage limit; moved to runs_aborted, relaunch after $(date -u -d @$RESUME_AT +%H:%M) UTC"
      else
        continue                                                                     # finished
      fi
    fi
    pending=1
    [ $(date +%s) -lt $RESUME_AT ] && continue
    [ $(pgrep -f "run_wsp.py" | wc -l) -ge $MAXP ] && continue
    ./launch.sh $1 $2 $3 $4; echo "$(date +%H:%M) launched $1 (${4:-${KWE_BEHAVIOR:-js}})"; sleep 30
    continue 2                                                                       # rescan from the first spec
  done
  [ $pending = 0 ] && { echo "$(date +%H:%M) queue done"; break; }
  sleep 60
done
