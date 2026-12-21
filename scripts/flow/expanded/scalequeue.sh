#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh" "$1"
m=$1
[[ "$m" == "devo" ]] || { echo "The size study covers Devo only" >&2; exit 2; }
exec 9>"$X/status/scaling_$m.lock"
flock -n 9 || exit 3
echo $$ >"$X/status/scaling_$m.pid"
failed=0
run_stage(){
    local phase=$1
    if [ "$phase" = score ]; then
        "${base[@]}" "$X/scaling.py" score "$m" "$size" "$key"
    else
        "${py[@]}" "$X/scaling.py" "$phase" "$m" "$size" "$key"
    fi
}
for size in small medium large extended; do
  for key in B_O01 E_O08 B_O04 E_O04 E_O10; do
    id="scale_${m}_${size}_${key}"
    if [ -s "$X/status/$id.ok" ]; then continue; fi
    log=$X/logs/$id.log
    echo "$(date -Is) start $id"
    for phase in inner predict score; do
      ok=0
      for attempt in 1 2; do
        echo "$(date -Is) $phase $id #$attempt"
        if run_stage "$phase" >>"$log" 2>&1; then ok=1; break; fi
        echo "$(date -Is) failed attempt #$attempt $phase $id"
        tail -10 "$log"
      done
      if [ "$ok" != 1 ]; then failed=1;break;fi
    done
    if [ "$ok" = 1 ]; then
        date -Is >"$X/status/$id.ok"
        echo "$(date -Is) verified $id"
    fi
  done
done
if [ "$failed" = 0 ]; then
  date -Is >"$X/status/scaling_$m.done"
fi
exit "$failed"
