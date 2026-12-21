#!/usr/bin/env bash
# Run one stage at a time in an independent copy under BioWM-Bench/persistent.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: bash run.sh initial|complete|additional|legacy|priors|scale|loco|diagnostics|archive" >&2
    exit 2
fi
stage=$1
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$here/../../RUN_BIOWM.sh" ]] || { echo "Missing external BioWM-Bench runtime" >&2; exit 1; }
(cd "$here" && sha256sum --quiet -c SHA256SUMS)
unset PYTHONOPTIMIZE
source "$here/expanded/env.sh" devo
S=$P/src
pin=$P/results_full/independent.sha256

fit_score() {
    local script=$1
    shift
    "${py[@]}" "$S/$script.py" predict "$model" "$@"
    "${base[@]}" "$S/$script.py" score "$model" "$@"
}

queue_models() {
    local method
    for method in devo cellflow; do
        bash "$X/$1.sh" "$method"
    done
}

case "$stage" in
    initial)
        [[ ! -e $pin && ! -e $P/results_full/evidence.json ]] ||
            { echo "First tranche already present. Use a fresh directory for a new fit." >&2; exit 1; }
        [[ -x $CF_ENV/bin/python ]] || { echo "Set CF_ENV to the CellFlow environment" >&2; exit 1; }
        "${base[@]}" -c 'import plates
for key in plates.SETS:
    for fold in range(1,15):
        plates.files(key,fold)'
        "${base[@]}" "$S/imaging.py" prepare devo run1 B_M04
        for model in devo cellflow; do
            source "$X/env.sh" "$model"
            fit_score pilot run1 B_O04 E_O04 B_O01 B_O02
            fit_score endpoint run1 B_O06
            fit_score imaging run1 B_M04
            fit_score guide run1 B_O03
            fit_score combo run1 E_O08
            fit_score donors run1 E_O10 --steps 3600
            for key in E_O03 E_O07novel E_O07known; do
                fit_score pooled run1 "$key"
            done
            for key in E_O09known E_O09all; do
                fit_score plates run1 "$key"
            done
            for rep in 2 3; do
                offset=$(((rep-1)*100000))
                fit_score replicate "run$rep" E_O04 --seed-offset "$offset"
                fit_score repeat_combo "run$rep" E_O08 --seed-offset "$offset"
            done
        done
        "${base[@]}" "$S/collect_full.py"
        (cd "$P/results_full" && sha256sum evidence.json | tee independent.sha256)
        ;;
    complete)
        (cd "$P/results_full" && sha256sum -c independent.sha256)
        read -r first_sha _ < "$pin"
        queue_models seedqueue
        "${base[@]}" "$X/primary.py" --reference-sha256 "$first_sha"
        "${base[@]}" "$X/diagnostics.py" --require-complete
        ;;
    archive)
        # Only for a restored copy of the original outputs, never a new fit.
        "${base[@]}" "$X/primary.py"
        "${base[@]}" "$X/diagnostics.py" --require-complete
        ;;
    additional)
        "${base[@]}" "$X/additional.py"
        # Skip the historical free-text narrative on new results.
        "${base[@]}" -c 'import o08_detail as d; d.report = lambda *args: None; d.main()'
        "${base[@]}" "$X/o08_extra.py"
        ;;
    legacy)
        "${base[@]}" "$X/legacy_diag.py"
        bash "$X/population.sh"
        bash "$X/legacy_endpoint.sh"
        "${base[@]}" "$X/legacy_genetic.py"
        "${base[@]}" -c 'import json,sys
with open(sys.argv[1]) as fp: audit=json.load(fp)
if (audit["included"],audit["failed"],audit["folds"])!=(13,[],56):
    raise RuntimeError("Incomplete genetic replay. Inspect legacy_genetic/coverage.csv")' "$X/legacy_genetic/audit.json"
        "${base[@]}" "$X/o08_rotation.py"
        ;;
    priors)
        "${base[@]}" "$X/priors.py" prepare
        queue_models priorqueue
        "${base[@]}" "$X/priors.py" summarize
        ;;
    scale)
        "${base[@]}" "$X/scaling.py" preflight
        bash "$X/scalequeue.sh" devo
        "${base[@]}" "$X/grid_evidence.py"
        ;;
    loco)
        if [[ ! -s $X/o08_loco/audit.json ]]; then
            "${base[@]}" "$X/o08_design.py"
        fi
        bash "$X/locoqueue.sh" simple
        queue_models locoqueue
        "${base[@]}" "$X/o08_rotation.py" --loco
        ;;
    diagnostics)
        "${base[@]}" "$X/extra_diag.py" --require-complete
        "${base[@]}" "$X/specificity_ext.py"
        "${base[@]}" "$X/export_assignments.py"
        "${base[@]}" "$X/geometry_checks.py"
        ;;
    *)
        echo "Unknown stage $stage" >&2
        exit 2
        ;;
esac
