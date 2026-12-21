#!/usr/bin/env bash
set -euo pipefail

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
payload="$project/persistent/biowm-share/payload"
pilot="$payload/pilot-runs/O09/b-known-condition-plate-v1"
batch="$payload/pilot-runs/O09/b-known-condition-plate-folds-v1"
image_python="$project/../miniconda3/envs/ops-image/bin/python"
gpu_python="$project/../miniconda3/envs/ops-reporter/bin/python"
membership="$payload/data/manifests/O09.frozen-plate-membership.json"
prepare=(--all-folds)
variant=()
parent=()
if [[ $# != 0 ]]; then
    [[ $# == 1 && $1 == --all-eligible-groups ]] || { printf '%s\n' 'Use zero arguments or --all-eligible-groups' >&2; exit 2; }
    parent=(--parent-root "$batch")
    batch="$payload/pilot-runs/O09/b-known-condition-plate-all-eligible-v1"
    prepare+=(--all-eligible-groups)
    variant=(--variant known_condition_plate_all_eligible_v1)
fi

mkdir -p "$batch/folds"
exec 9> "$batch/.cci-queue.lock"
flock -n 9

if [[ -f "$batch/verification.json" ]]; then
    exec "$gpu_python" -B -m biowm.o09_b_reference --verify-batch "$batch" --frozen-membership "$membership" "${variant[@]}" "${parent[@]}"
fi

if [[ $# == 0 && -f "$pilot/verification.json" ]]; then
    "$gpu_python" -B -m biowm.o09_b_reference --verify-root "$pilot"
    plate=$("$gpu_python" -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["query_plate"])' "$pilot/verification.json")
    if [[ ! $plate =~ ^plate[0-9]+$ ]]; then
        printf 'Invalid Tahoe pilot query plate %s\n' "$plate" >&2
        exit 1
    fi
    if [[ ! -e "$batch/folds/$plate" ]]; then
        staged=$(mktemp -d "$batch/.pilot-import.XXXXXXXX")
        cp -a "$pilot/inputs" "$pilot/primary" "$pilot/replay" "$pilot/verification.json" "$staged/"
        mv -T "$staged" "$batch/folds/$plate"
        printf 'Reused the verified pilot on %s\n' "$plate"
    fi
fi

"$image_python" -B -u scripts/prepare_tahoe_b_pilot.py --payload "$payload" --output "$batch" "${prepare[@]}"

for fold in "$batch"/folds/plate*; do
    for phase in primary replay; do
        if [[ ! -f "$fold/$phase/summary.json" ]]; then
            "$gpu_python" -B -u -m biowm.o09_b_reference --inputs "$fold/inputs" --output "$fold/$phase" "${variant[@]}"
        fi
    done
    printf 'Verify %s\n' "${fold##*/}"
    "$gpu_python" -B -m biowm.o09_b_reference --verify-root "$fold" "${variant[@]}"
done

"$gpu_python" -B -m biowm.o09_b_reference --verify-batch "$batch" --frozen-membership "$membership" "${variant[@]}" "${parent[@]}"
