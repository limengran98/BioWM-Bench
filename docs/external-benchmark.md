# BioWM-Bench external evaluation

**Which results can I check?** `biowm benchmark reference` lists all 406 published settings from 23 sources. The paired tables support an audit of those scores. Refitting a historical model can require its own data, software and weights.

**Where can I score new predictions?** The main CLI covers 30 of 43 task–source pairs across 15 studies, including all 13 trajectory sources and all 10 forecast revision sources. Run `biowm benchmark support --json` for the current mapping. The modes differ in how users obtain the measurements.

- **included** covers six pairs using five derived panels installed with the package.
- **archive** covers five pairs from S04, S07 and S09 using pinned source archives. The table below lists these and the included pairs. [Reference and example submissions](external-validation.csv) record the original per-fold checks.
- **manifest** covers 19 more pairs using user-supplied files and the [trajectory preparation command](#additional-trajectory-sources). No individual measurements from these studies are redistributed here. [Fold validation](trajectory-validation.csv) reports CPU checks of the persistence submission.

**Additional routes in a source checkout.** [Population and transfer submissions](population-submissions.md) cover 10 additional task–source pairs that require a locally prepared frozen RNA payload. They also cover a second protocol for O09. [Location-policy replay](location-policies.md) covers the three remaining pairs in G using included tables and fixed forecasters. These two scripts are separate from the main CLI. In `benchmark support --json`, `external` lists the main CLI entries and `checkout` lists the supplemental routes. The [access matrix](access.csv) counts overlaps only once.

Each pair is a task and source, regardless of the number of models, holdouts or budgets tested. Neither these validation runs nor external submissions add to the 406 archived settings. Evaluation is local and reproducible, with public scoring code and readable labels. It does not enforce blind evaluation. Use `--paper-task` for paper letters and `--task` for the [original keys](../README.md#eight-tasks).

| Paper | Source | Folds | What the model submits | Reference mean |
|---|---|---:|---|---:|
| A | S04, S07 | 3, 4 | Four future readings | 0.228993, 0.457751 |
| B | M04 | 2 | Future population sample | 1.846474 |
| C | S09 | 3 | Terminal levels of 19 proteins | 1.222119 |
| D | S04, S07 | 3, 4 | Forecasts before and after a reading | 0.228993, 0.457751 after |
| E | O09 | 14 | Query samples before and after one support plate | 1.622874 |
| F | O09 | 14 | Query and retention samples at three budgets | 1.228012 |
| G | O09 | 14 | A fixed order for 16 of 32 plate measurements | 1.599959 |
| H | S02, M03 | 5, 3 | One future frame per decision | 0.356742, 0.910446 |

Each mean uses equal fold weights. A, C and D use normalized absolute error, B and G use energy distance, and E and F integrate query energy over budget. Only H rewards a higher value. Scores are comparable within the same task, source, protocol and information track. A and D reuse targets. Repeated folds across tasks are not independent replications.

## Try a new policy without downloading data

From the checkout, use Python 3.10 or later. The package includes the [five derived panels](../biowm/panels/NOTICE.md) used in B, E, F, G and H. The example reads the visible files and writes ordinary NumPy predictions. It never reads the held-out labels.

```bash
python -m pip install .
biowm benchmark support
biowm benchmark prepare --source S02 --paper-task H --included --output work/s02-h
python examples/external_predictions.py --bundle work/s02-h --output work/schedule
biowm benchmark score --bundle work/s02-h --paper-task H --predictions work/schedule \
  --model schedule-v1 --track controlled --output work/schedule.json
```

The example fits a linear policy to the known light schedule. In `summary`, the mean of `model` is **0.697503**, compared with **0.356742** for `reference`. The fixed-time policy learns one offset from training fields. No test peak labels are used to choose an offset. To run the fixed-time reference as your own submission, replace the Python example with `biowm benchmark baseline --bundle work/s02-h --output work/fixed` and score `work/fixed`.

## Prepare another task

Use a fresh directory for every output. Each of the following commands stands alone.

```bash
biowm benchmark prepare --source M04 --paper-task B --included --output work/m04-b
biowm benchmark prepare --source O09 --paper-task E --included --output work/o09-e
biowm benchmark prepare --source O09 --paper-task F --included --output work/o09-f
biowm benchmark prepare --source O09 --paper-task G --included --output work/o09-g
biowm benchmark prepare --source M03 --paper-task H --included --output work/m03-h
```

For C, install `python -m pip install '.[prepare]'` and obtain [Data_files.zip from Figshare](https://doi.org/10.6084/m9.figshare.27047617). The original archive is 4.79 GB. Use `biowm benchmark prepare --source S09 --paper-task C --archive /path/to/Data_files.zip --output work/s09-c`. You can also supply a directory containing the three extracted `cancerdata/d1.mat`, `d2.mat` and `d3.mat` files directly, or replace `--archive PATH` with `--download`. The reader checks all three members by SHA-256 and uses the original 19 marker columns. Allow about 4 GB of additional disk for extraction and the resulting bundle when starting with the ZIP. See [A and D](#trajectory-forecasts-and-revisions) for S04 and S07.

## Prediction contract for B, C and E–H

Adapt [the NumPy submission example](../examples/external_predictions.py). For fold `k`, read `fold-k/inputs.npz`, use only that fold's permitted training and reveal files, and write `fold-k.npz` in a separate prediction directory. Copy `id` into the submission. Each integer ID must appear exactly once. The other arrays must be finite and have the shapes below, where `N` is the number of IDs. Integer decisions are mandatory for G and H.

| Task | Submitted fields and shapes | Information and scoring rules |
|---|---|---|
| B | `population` (N, 128, 3) | Input `initial` uses the exact common-origin sample, in training SD units. `hours` gives elapsed time. Training `initial` and `future` are concatenated populations, partitioned by their `_size` arrays. Compare against up to 128 target cells. Average queries within wells, wells within days, then days. The reference carries the input distribution forward. |
| C | `protein` (N, 19) | Use `history` (151 frames), column order `markers` and raw protein units. Training files include `history`, `target`, `well` and `replicate`. Score observed targets only, normalized by training IQR divided by the standard normal IQR. Average over cells within well, wells within marker, then markers. The training median is the reference. |
| E | `query_0`, `query_1` each (16, 32, 128) | The known-condition protocol uses a held-out plate. Commit budget 0 from `fit`, `genes` and query `controls`. Only then read `reveal-1.npz`. The reference adds the support minus vehicle mean for each group to its query controls. The two budget errors have equal weights. |
| F | `query_0` through `query_2` and `retention_0` through `retention_2`, each (16, 32, 128) | Submit the initial forecasts before reading feedback. Read `reveal-1.npz` and `reveal-2.npz` in order, committing both forecasts at each step. Each contains `feedback` and `controls`. The two cohorts have separate `fit` and `controls` arrays, prefixed `retention_` for the old task. Rows index the two cohorts independently. Query weights are ¼, ½, ¼. Report retention separately. The frozen vehicle prediction is the reference. |
| G | `rank` (16, 2) | Columns identify candidate plates 1 and 2. Assign each rank 1 through 16 exactly once and zero elsewhere. Commit all ranks before disclosure. The scorer starts from the matched vehicle, applies the mean revealed residual within each group, and reports query energy after 0, 4, 8 and 16 readings. The primary score is at 16. The comparator uses the archived random order with the **same vehicle predictor**. The archived CPA and State comparisons use their own predictors. The 96 imaging location settings remain available for audit only through this interface. |
| H | `frame` (N,) | Choose a one-based offset 1–15 in S02 or 1–6 in M03. Inputs give the known `plan`, aggregate `history`, `unit`, `strain`, `channel` and `origin`. Training also provides `hits` per offset and `peaks`. The scorer counts clear peaks captured within one frame. Pool within field for S02 or within colony for M03, then average fields or average colonies within strain, strains and channels. This interface evaluates the final timing decision from aggregate histories. |

For B and E–G, energy is twice the mean cross-sample Euclidean distance minus the two within-sample means, including diagonal pairs. For E and F, the primary score is the trapezoidal average over the indicated budget interval. O09 uses fixed gene panels and anonymized group indices. It supports comparison on those matrices, including newly submitted orders in G. It does not recreate the full model-specific training pipelines.

Evaluation runs offline with no hidden-label server. Never read `labels.npz` for prediction, look ahead to later rows of the same trajectory, pool held-out information across folds, or use another task to recover future feedback. For blind assessment, an evaluator must withhold labels and stage each reveal separately. Scoring verifies IDs, file checksums and per-fold reference values. It cannot certify the training history or when a local file was read.

Use `--track controlled` for within-fold fitting. With external data or weights, use `--track open_pretrained --external-data "weights revision, sources, versions and known test exposure"`. The JSON report records fold scores, means, sample SDs and prediction hashes. For these six tasks a positive `advantage` always favors the submission. In A and D use the named nMAE and gain fields described below.

## Additional trajectory sources

For the 19 **manifest** pairs, run on Linux from a checkout, with Python 3.10+ and `python -m pip install '.[prepare]'`. Supply authorized copies of the upstream files. To see filenames, expected sizes, and links for a source, open its entry in [acquisition.json](../configs/acquisition.json) or use the first command below. Put the unmodified files for one source directly in a directory. For S09 use the original three `d1.mat`, `d2.mat` and `d3.mat` files inside `cancerdata/` instead of both ZIP archives.

| Sources | Paper task | Input frames | Future frames | Frames hidden before revision |
|---|---|---:|---:|---:|
| M01, M02, M05, M07, S01, S05, S06 | A, D | 8 | 4 | 1 |
| S02 | A, D | 15 | 15 | 5 |
| S08, S09 | A | 8 | 4 | — |
| M03 | A | 8 | 6 | — |

The M03 example requires just two published workbooks. The staging script checks the upstream files and creates symlinks, so keep the original files in place until preparation finishes. For a ready acquisition tree, skip staging and point `--archive` at its `payload` directory or at `payload/data/manifests/M03.json`. S08 is particularly large. Its largest fold requires 8,056,009 predictions. The validation run used a host with 240 GiB of memory and took about 12 minutes for preparation and scoring on CPU.

```bash
python -c "import json; print(json.load(open('configs/acquisition.json', encoding='utf-8'))['sources']['M03']['files'])"
python -m scripts.stage_trajectory_source --source M03 --raw /path/to/workbooks --output work/m03-source
biowm benchmark prepare --source M03 --paper-task A --archive work/m03-source/payload --output work/m03-a
biowm benchmark baseline --bundle work/m03-a --output work/m03-submission
biowm benchmark score --bundle work/m03-a --predictions work/m03-submission \
  --model persistence --track controlled --output work/m03-result.json
```

Expected mean `model_after_nmae` is **0.511740**. Replace the baseline step with your model, using one independent fit per fold. To evaluate revision, choose `--paper-task D` during preparation on a supported source. A task-specific manifest bundle records its key. Always prepare A and D separately.

- `fold-k/train.npz` supplies normalized `history`, `target`, the training statistics `center` and `scale`, and nested `groups`. S02 and M03 include a known `plan`. Histories have shape `(N, history_frames, channels)`. Missing readings are NaN. Each study retains its original time grid and grouped splits.
- In each `fold-k`, use `after.npz` for task A. For D, predict first from `before.npz`, commit those forecasts, then read `after.npz` and predict again with frozen parameters. Only the recent measurements differ. `labels.npz` is for the evaluator only. Never use other folds or future observations in overlapping windows for inference.
- Write `fold-k.npz` with integer `id` copied from the visible input and finite `after` forecasts in **normalized units**, shape `(N, horizon_frames, channels)`. For D include `before` of the same shape. Keep one row per ID even if some target values are missing. Match the channel order shown by the training array. See [the persistence implementation](../biowm/external_trajectories.py).
- nMAE averages observed frame and channel errors within each window, then windows per cell, cells per recording and recordings within the appropriate acquisition. Empty target windows contribute no score. S05 balances wells within a replicate and M03 balances colonies within an experiment. Each fold has equal weight. The scorer checks persistence for every fold against the [frozen reference values](../biowm/external_v2.json) before accepting the submitted scores. For D compare final error and `extra_gain_nmae` separately.

## Trajectory forecasts and revisions

The following raw-unit interface applies only to S04 and S07. Both support A and D in a single prepared bundle.

The paper calls these tasks **A** and **D**. Their original file keys are **A1** and **A4**. The archived v0.1.0 wheel only supports those keys. Install the current checkout to access all eight tasks.

The first two bundles reuse same-cell trajectory tasks from the BioWM-Bench report. At each origin, predict the same four future frames from eight history slots. A1 includes the reading at the origin. A4 requests a prediction with that reading withheld and another after it is revealed. Both predictions use the same fitted model.

| Source | Signal | Frame spacing | Held-out acquisition folds | Scored windows |
|---|---|---:|---:|---:|
| S04 `s04-a1-a4-v1` | ERK reporter ratio | 1 minute | 3 | 432,911 |
| S07 `s07-a1-a4-v1` | NF-κB activity | 6 minutes | 4 | 227,966 |

### Prepare the imaging data

Use Python 3.10 or later. The repository includes the [S04 data bundle](../release-assets/v0.1.0/s04-a1-a4-v1.zip). Scoring and writing predictions use NumPy on CPU. To install from the repository root, use the steps below.

```bash
python -m pip install .
python -m zipfile -e release-assets/v0.1.0/s04-a1-a4-v1.zip work/
biowm benchmark baseline --bundle work/s04-a1-a4-v1 --output work/persistence
biowm benchmark score --bundle work/s04-a1-a4-v1 --predictions work/persistence \
  --model persistence-v1 --track controlled --output work/persistence.json
```

To build the bundle from the original approximately 135 MB archive on Linux or macOS, run `python -m pip install '.[prepare]'`, then `biowm benchmark prepare --download --output work/s04-a1-a4-v1`. If you already have `Data.zip`, replace `--download` with `--archive /path/to/Data.zip`. Preparation reuses the existing adapter with pandas and PyTorch, verifies the archive's size and SHA-256, checks the frozen split and scoring cohort, and records checksums for the generated files. All CLI examples also work with `python -m biowm` in place of `biowm`.

To prepare S07, run `biowm benchmark prepare --source S07 --download --output work/s07-a1-a4-v1`. The approximately 45 MB archive comes from the authors' Zenodo record. Use `--bundle work/s07-a1-a4-v1` in the same baseline and scoring commands. [S07 source and terms](https://zenodo.org/records/6858118) · [S07 release specification](../biowm/release_s07_v1.json)

The persistence run should give A1 and A4 post-update nMAE **0.228993**, A4 pre-update nMAE **0.321961**, and an extra gain of **0**. To try a trainable model, run the NumPy example. Replace its model with your own and score the generated directory in the same way.

```bash
python examples/s04_linear.py --bundle work/s04-a1-a4-v1 --output work/linear
biowm benchmark score --bundle work/s04-a1-a4-v1 --predictions work/linear \
  --model example-ridge-v1 --track controlled --output work/linear.json
```

## Splits and arrays

Each bundle contains `manifest.json` and one directory per fold. S04 holds out **2020-06-25**, **2020-07-03**, and **2020-10-02** in order. S07 holds out **2019-12-03**, **2020-09-03**, **2020-09-06**, and **2020-09-09**. Each fold trains on the other complete acquisitions. Tune using only those training dates, grouped by acquisition, then fit on all training dates for the fold. Run each fold independently. The releases use public labels and public archives, so their scores support open reproduction. Record known exposure to these sources in externally pretrained models. [S04 release specification](../biowm/release_s04_v1.json) · [S07 release specification](../biowm/release_s07_v1.json)

| File inside each fold | Arrays and use |
|---|---|
| `train.npz` | `values` is a matrix of raw reporter readings, one trace per cell. `acquisition` gives the imaging date. S04 traces have 55 frames. If acquisitions differ in length, NaN pads the end of shorter traces and `frames` gives the source acquisition length per trace. |
| `after.npz` | `id` is the integer example ID, `origin_minute` is the last history timestamp, and `history` is a matrix with eight raw readings per example. A1 takes this view. |
| `before.npz` | Same IDs and timestamps as `after.npz`, with the origin frame hidden. Run A4 inference on each view separately. |
| `labels.npz` | Evaluator-only arrays `id`, `cell`, and four measured future values in `target`. This file is an input to scoring. |

NaN marks an unavailable measurement. If `d` is the release's frame spacing and `t` is the origin in minutes, history runs from `t−7d` through `t` and targets from `t+d` through `t+4d`. All test inputs are reporter measurements and their timestamps.

### Submit predictions

Write one file per fold, named `fold-1.npz` through `fold-3.npz` for S04 and through `fold-4.npz` for S07. Each contains `id` and `after`, and A4 also requires `before`. Each prediction array has shape `(number_of_ids, 4)` with finite values in **raw reporter units**, oldest target first. IDs must occur exactly once. Prediction rows may arrive in any order. Use `--task A1` to score only the fully observed view. A4 is the default.

Use `--track controlled` for models fitted and tuned within the provided fold. For external data or pretrained weights, use `--track open_pretrained --external-data "weights revision; data versions and known test exposure"`. Give the model and revision to `--model`. Score JSON records the input checksums, model, track, and every fold score. For a methods paper, report the track and attach the score JSON so results can be compared against the same release.

## Scoring and reference results

The evaluator normalizes with the mean and population SD from the training dates in each fold. It masks missing targets, averages observed errors within a window, averages windows within each cell, and weights cells equally within an acquisition. Reported means weight acquisitions equally. The reported sample SD describes spread among acquisitions. Positive post-update advantage means the model beats persistence. Positive extra gain means the model's reduction in nMAE exceeds the reduction achieved by persistence on the same inputs.

The S04 reference results below are three-acquisition means from the controlled-track runs in the report. For S07, use `biowm benchmark reference --source S07`. The A1 score is the A4 post-update score. Use post-update nMAE to compare predictive accuracy and extra gain to compare use of the new measurement. [Archived fold scores](report-figures/atlas_fold_source_data.tsv)

| Method | A4 before nMAE ↓ | A1 / A4 after nMAE ↓ | Extra gain ↑ |
|---|---:|---:|---:|
| Persistence | 0.3220 | 0.2290 | 0.0000 |
| ARX | 1.6352 | 0.2463 | 1.2959 |
| Linear Gaussian state space | 0.3717 | 0.2092 | 0.0696 |
| GRU | 0.3264 | 0.1457 | 0.0878 |
| TCN | 0.9581 | 0.1503 | 0.7149 |
| Transformer | 0.4464 | 0.1525 | 0.2010 |
| Latent ODE | 1.3776 | 0.1513 | 1.1350 |
| Neural CDE | 0.3558 | 0.1534 | 0.1094 |
| Latent SDE | 1.3943 | 0.1516 | 1.1497 |

This release derives from Dessauges et al., *Optogenetic actuator–ERK biosensor circuits identify MAPK network nodes that shape ERK dynamics*, Mendeley Data v2, under CC BY 4.0. The conversion selects the published S04 reporter table, keeps the original frame clock and labels, and packages the frozen forecast windows. [Source article](https://pmc.ncbi.nlm.nih.gov/articles/PMC9189677/) · [Data and license](https://doi.org/10.17632/st36dd7k23.2)

## Reference catalog for the full report

The default catalog adds 56 population and transfer settings, [96 location settings](../reports/decision_expanded/summary.csv) and [16 timing settings](../reports/decision_expanded/timing_settings.csv) to the 2026-12-06 snapshot. Use `biowm benchmark reference --archive-v1` for the original 238 settings. It covers 23 sources, 15 methods and 142 distinct source–method pairs. Different tasks or evaluation settings for a pair produce separate rows.

| Task | Formal results |
|---|---:|
| A1 Same-cell trajectories | 104 |
| A2 Population distribution forecasts | 48 |
| A3 Paired protein endpoints | 3 |
| A4 Observation updates | 80 |
| B Perturbation and background transfer | 55 |
| C Fixed feedback correction | 2 |
| D Plate and imaging selection | 98 |
| H Measurement timing | 16 |
| **Total** | **406** |

Query timing with `biowm benchmark reference --paper-task H`. Peak capture is a fraction and higher is better. The primary comparison uses an offset fixed from training data. A second reference uses the stimulus schedule. See [scoring](../reports/README.md#measurement-timing).

For population prediction (B, file key A2), `biowm benchmark reference --paper-task B` returns 48 settings. Compare scores on matched initial samples and evaluation draws. Different methods can use different draws even on the same source.

The installable catalog exposes published model scores, the corresponding controls, and paired differences. Each result also carries its measurement stages where available, such as A4 before, after and gain. The group-level evidence includes the 48 supplemental comparisons. The following downloads cover the December 6 snapshot. [Historical reference results ZIP](../release-assets/v0.1.0/biowm-report-reference-results-2026-12-06.zip) · [Chinese results report](BioWM-Bench-中文结果.pdf) · [Reference catalog JSON](../biowm/reference_results_v1.json) · [Formal results TSV](report-figures/formal_source_data.tsv) · [Group-level scores TSV](report-figures/atlas_fold_source_data.tsv)

```bash
biowm benchmark reference > reference-results.json
biowm benchmark reference --task A2 --source O04
biowm benchmark reference --task A4 --source S04 --method B03
```

`benchmark reference` reads official runs from the report. Use `benchmark score` with a versioned task bundle to evaluate a new model. For other sources and tasks, the repository documents their frozen historical runs and source-specific entry points. [Source-specific evaluation and reproduction](development-history.zh-CN.md#运行和复跑)
