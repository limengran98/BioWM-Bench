#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh" "$1"
m=$1
exec 9>"$X/status/priors_$m.lock"
flock -n 9 || exit 3
echo $$ >"$X/status/priors_$m.pid"
test -s "$X/priors/coverage.csv"
failed=0
for rep in 1 2 3; do
  for key in E_O03 E_O07novel; do
    for kind in go gene; do
      id="prior_${m}_${kind}_${key}_r${rep}"
      if [ -s "$X/status/$id.ok" ]; then continue; fi
      log="$X/logs/$id.log"
      echo "$(date -Is) start $id"
      for attempt in 1 2; do
        if "${py[@]}" "$X/priors.py" predict "$m" "$kind" "$key" "$rep" >>"$log" 2>&1 &&
           "${base[@]}" "$X/priors.py" score "$m" "$kind" "$key" "$rep" >>"$log" 2>&1; then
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
done
if [ "$failed" = 0 ]; then date -Is >"$X/status/priors_$m.done"; fi
exit "$failed"
