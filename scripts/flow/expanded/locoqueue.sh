#!/usr/bin/env bash
set -euo pipefail
m=$1
if [[ "$m" == simple ]]; then source "$(dirname "$0")/env.sh" devo; else source "$(dirname "$0")/env.sh" "$m";fi
exec 9>"$X/status/loco_$m.lock"
flock -n 9 || exit 3
echo $$ > "$X/status/loco_$m.pid"
test -s "$X/o08_loco/audit.json"
if [[ "$m" == simple ]]; then
  "${base[@]}" "$X/o08_loco.py" preflight
  for algorithm in extratrees rbf_krr; do
    "${base[@]}" "$X/o08_loco.py" "$algorithm"
  done
else
  for rep in 1 2 3;do
    for first in 1 6 11 16 21;do
      echo "$(date -Is) start $m $rep $first"
      "${py[@]}" "$X/o08_loco.py" "$m" "$rep" --start "$first" --end "$((first+4))" ||
        "${py[@]}" "$X/o08_loco.py" "$m" "$rep" --start "$first" --end "$((first+4))"
    done
  done
fi
date -Is >"$X/status/loco_$m.done"
echo "$(date -Is) verified $m"
