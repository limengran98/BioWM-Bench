#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh" "$1"
m=$1
exec 9>"$X/status/seeds_$m.lock"
flock -n 9 || exit 3
echo $$ >"$X/status/seeds_$m.pid"
failed=0
for key in B_O01 E_O03 B_O02 B_O04 B_O06 E_O07novel B_O03 E_O09known E_O09all E_O10 E_O07known B_M04; do
  for rep in 2 3; do
    id="seeds_${m}_${key}_r${rep}"
    if [ -f "$X/status/$id.ok" ]; then continue; fi
    echo "$(date -Is) start $id"
    log=$X/logs/$id.log
    for attempt in 1 2; do
      if "${py[@]}" "$X/seedgrid.py" predict "$m" "$rep" "$key" >>"$log" 2>&1 &&
         "${base[@]}" "$X/seedgrid.py" score "$m" "$rep" "$key" >>"$log" 2>&1; then
        date -Is >"$X/status/$id.ok"
        echo "$(date -Is) verified $id"
        break
      fi
      echo "$(date -Is) failure $id attempt $attempt"
      tail -8 "$log"
    done
    if [ ! -f "$X/status/$id.ok" ]; then failed=1; fi
  done
done
if [ "$failed" = 0 ]; then date -Is >"$X/status/seeds_$m.done"; fi
exit "$failed"
