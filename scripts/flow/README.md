# Reproducing the additional BioWM-Bench B and E experiments

## Two ways to check the results

**Check the released scores.** From the checkout root run
~~~bash
python -m scripts.build_expanded_catalog --check
python -m unittest discover -s tests -p test_external_populations.py
~~~
The first command checks the release catalog against the setting and paired
tables. The second checks the published external control validation records.
See [the population submission guide](../../docs/population-submissions.md)
to score arrays with an existing frozen payload. Numerical agreement on
saved outputs does not independently verify source observations.

**Fit models or replay checkpoints.** The remainder of this guide requires a
separate, compatible BioWM-Bench project and its complete original archive.
This directory contains the experiment code, configuration and package
records. The base project, observations, pretrained assets, historical
checkpoints, fitted parameters and prediction arrays are external inputs.
The manuscript's B and E correspond to the older project names A2 and B.

## External project and version checks

Copy this entire `flow` directory into a fresh `persistent/flow` under the
BioWM-Bench project root. Preserve file bytes and line endings. The scripts
locate the project two levels above `flow/` and write new results inside that
copy. Run the commands below from the **BioWM-Bench project root**.

```bash
P="$PWD/persistent/flow"
(cd "$P" && sha256sum -c SHA256SUMS)
sha256sum -c "$P/PROJECT_SHA256SUMS"
```

The first manifest covers files in this package. The second identifies
23 external inputs by digest, including the runtime archive, selected
benchmark modules, the paired group reference and the original O08 split.
It is a version check for the code and inputs used here. It covers only a
subset of the project. The project-wide Git revision was unavailable.
Resolve version mismatches against the original archive before interpreting
a comparison. The loaders also verify fold manifests and scoring controls.
The O09 descriptors point to the archived reference inputs and vehicle
matrices. Restore the paths recorded in those descriptors. The initial
stage verifies all 28 sets of O09 paths and digests before training begins.
Geometry checks require `scripts/reconstruction/common.py` and `geometry.py`
as well as `reports/reconstruction/energy_terms.tsv` and `geometry.csv`.

| External location | Required contents |
| --- | --- |
| `RUN_BIOWM.sh`, `biowm/`, `scripts/` | Project launchers, frozen task definitions, scoring routines, matched origins and specificity code |
| `persistent/BIOWM_RUNTIME.tar.gz` and `persistent/biowm-share/` | Original runtime, runtime-source revisions, caches and overlay packages |
| `persistent/biowm-share/payload/{runs,pilot-runs}/` | Per-fold inputs, truths, provenance, original metrics and archived checkpoints for replay |
| `persistent/biowm-share/payload/data/` | Source observations and acquisition manifests. O08 LOCO uses `manifests/O08.json` and the underlying files |
| `persistent/biowm-share/payload/models/pretrained/` | Archived GO graph and gene embeddings for the descriptor analyses and legacy replay |
| `reports/reconstruction/`, `reports/specificity/` | Original paired scores and frozen specificity panels, folds and budgets |

## Runtime

Use Linux with Bash, `flock`, GNU coreutils and a CUDA-compatible GPU. The
original Devo run records identify an NVIDIA H100 80 GB. GPU kernels,
library builds and hardware can affect the last digits. Keep Python
assertions enabled. The launcher runs methods sequentially.

* The BioWM base environment runs Devo, the nonlinear baselines and the
  scorers. Recorded versions include Python 3.10.20, PyTorch 2.3.1+cu121,
  NumPy 1.26.4, SciPy 1.11.4 and scikit-learn 1.7.2. `devo_env.txt` is a
  partial record. Use the base project's remaining dependencies.
* `src/devo/` contains the unmodified modules imported by our adapter from
  [Devo revision 73c5521](https://github.com/siyuh/Devo/tree/73c55218d143b5a271d628fce44335ef36e7827f).
  The [upstream MIT license](src/devo/LICENSE) and [revision](src/devo/REVISION.txt)
  accompany that code. The adapter fits the model on each training fold.
* CellFlow uses a separate Python 3.12 environment. `cellflow_freeze.txt`
  records the installed packages including `cellflow-tools==0.0.10`,
  `jax==0.12.2` and the CUDA 12 dependencies. The default environment
  location is `$P/.cellflow`. CellFlow repeats vary initialization and keep the trainer sampler seed at zero. To reuse an environment, export `CF_ENV` as
  its absolute directory before launching. To create a new one, run

```bash
export CF_ENV="$P/.cellflow"
python3.12 -m venv "$CF_ENV"
"$CF_ENV/bin/python" -m pip install -r "$P/cellflow_freeze.txt"
"$CF_ENV/bin/python" -c 'import cellflow, jax; print(jax.devices()); assert jax.devices("gpu")'
```

* Legacy replay uses the original base, CPA, State, GEARS and TxPert
  environments through `RUN_BIOWM.sh`. Restore their CUDA overlays and
  the archived CPA recovery site first. The genetic replay looks for this
  site in the project's standard `/tmp/biowm-share/runtime` cache.
  `expanded/legacy_genetic.py` records the seven upstream revision IDs.

## Independent training

Use a clean copy for each independent experiment. Keep the stages in order
for a complete run. A stage can be invoked separately once its inputs are
available. The queues write logs and completion markers to
`expanded/logs/` and `expanded/status/` and can resume interrupted work.
Never mix markers, fitted outputs or input archives from different runs.

```bash
set -e
bash "$P/run.sh" initial
bash "$P/run.sh" complete
bash "$P/run.sh" additional
bash "$P/run.sh" legacy
bash "$P/run.sh" priors
bash "$P/run.sh" scale
bash "$P/run.sh" loco
bash "$P/run.sh" diagnostics
```

| Stage | What to inspect under `persistent/flow/` |
| --- | --- |
| `initial` | Prepares common M04 inputs, fits both models on 61 folds and adds seeds 2 and 3 on E O04 and O08. The first 154 runs are checked and pinned in `results_full/independent.sha256`. Retain the printed digest separately. |
| `complete` | Adds the remaining seeds. `expanded/primary/audit.json` and `expanded/diagnostics/audit.json` check 366 runs over 14 panels, two models and three seeds. The usual width is 256 and batch size is 128, with 1,000 updates except 3,600 on E O10. |
| `additional` | Fits ExtraTrees and RBF kernel ridge once on each fold, 122 runs total. Computes O08 paired and sensitivity tables under `expanded/o08/`. The launcher skips the historical prose report for independent fits. |
| `legacy` | Replays the archived methods in their original environments. Inspect `coverage.csv` and `audit.json` under each `expanded/legacy_*/` directory. The four sets cover 6, 20, 8 and 13 settings for stored arrays, population, endpoints and genetics respectively. The original O08 rotation uses verified legacy endpoint predictions. |
| `priors` | Compares two descriptor families on E O03 and E O07 novel targets. Inspect `expanded/priors/coverage.csv` and `folds.csv` for the 108 runs. |
| `scale` | Devo only. Evaluate four width and update settings at 15 outer folds, with training-only validation. The 60 outer results use 12 identical first-seed predictions and 48 additional fits, with 60 separate inner fits. See `expanded/scaling/attempts.csv`. The smallest E O10 configuration uses 1,000 updates. |
| `loco` | Rebuilds and verifies the original O08 matrices before freezing 25 leave-one-combination-out folds. The two deep models each run three seeds and the other two methods each run once. Inspect `expanded/o08_loco/rotation/summary.csv` separately from `expanded/o08_rotation/summary.csv`. |
| `diagnostics` | Checks 122 nonlinear, 108 descriptor and 60 Devo budget evaluations with six metric and transform combinations. Inspect `expanded/extra_diag/` and `expanded/specificity_ext/`. The assignment export contains double-centered products for 28 additional tests. Use `reproducibility/combined_tests.py` with the original 21 tests to reconstruct the Holm family. |

The size study covers Devo alone. CellFlow integration became unstable in an
exploratory extension with larger models. No CellFlow size estimates enter
this package. The primary CellFlow comparison retains all 183 fits. The
launcher restricts the size queue and its diagnostic export to Devo. The
shared training routines still match the archived source. For an independent
run, use the new prediction hashes and execution times when regenerating the
evidence. The trained weights are external to this bundle.

For O08, the six permutations reuse three wells and their paired controls.
They are dependent views. LOCO reports 20 combinations with both components
seen and five with one unseen component separately. The LOCO design excludes
evaluation cells from training and feature fitting.

## Checking the original run archive

Only use the command below on a separate working copy containing the
original `runs/`, `results_full/evidence.json`, prepared inputs and all
original outputs. It regenerates the primary and diagnostic tables.

```bash
bash "$P/run.sh" archive
```

The original first-tranche file has SHA-256
`3474cf3a9515c6d4d46ce4ae2df1e411a40d84fc716e3273290b0472678b0cc2`.
It includes timings and checkpoint hashes. Independent fits generate a
different digest even when their summary scores agree. The default
`expanded/primary.py` check still requires this historical digest.
For a new fit, `complete` supplies the digest captured by `initial` via
`--reference-sha256`. Both modes check the full first tranche against the
final outputs, with `reference_mode` recorded in the audit. The independent
mode checks consistency within that run. It does not establish byte identity
to the historical archive.

The main model adapters preserve the experiment bytes. The
copied `expanded/primary.py` verifier adds the explicit digest option and
mode field. The shell environment uses local defaults for the CellFlow
environment and JAX cache. `run.sh` groups the original operations into
serial stages. Only share reviewed summary tables from a new run. Generated
manifests and logs can contain local paths.
