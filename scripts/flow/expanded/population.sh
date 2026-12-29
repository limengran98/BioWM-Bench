#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh" devo
export PYTHONHASHSEED=0
exec 9>"$X/status/population.lock"
flock -n 9 || exit 3
for item in base,B09 base,B10 cpa,B11 state,B13; do
  code=${item#*,}
  echo "$(date -Is) $code"
  if ! bash RUN_BIOWM.sh --python "${item%,*}" -- -u "$X/legacy_population.py" replay "$code" > "$X/logs/pop_$code.log" 2>&1; then tail -n 12 "$X/logs/pop_$code.log"; fi
done
"${base[@]}" "$X/legacy_population.py" collect
date -Is > "$X/status/population.done"
