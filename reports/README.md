# Reading the benchmark results

[Overview](../README.md) · [中文分析报告](reconstruction/README.md) · [Original catalog](../biowm/reference_results_v1.json) · [Location scores](../biowm/measurement_results_v2.json) · [Paired statistics](reconstruction/paired_statistics.tsv) · [Group scores](reconstruction/paired_groups.csv)

**One setting** identifies the source, method, task and test condition. Its identifier, such as `F150`, connects the catalog to the score tables. Each setting contains one or more held-out groups. Across 350 settings there are 142 distinct source–method pairs and 1,351 group scores. The [original 238](reconstruction/paired_statistics.tsv) contribute 967 scores and [96 location settings](decision_expanded/summary.csv) contribute [320 fold scores](decision_expanded/folds.csv). [16 timing settings](decision_expanded/timing_settings.csv) contribute [64 scores](decision_expanded/timing_replicates.csv). Groups recur across settings.

## Measurement decisions

[114 decision settings](decision_expanded/decision_index.csv) · [Protocol](decision_expanded/protocol.md) · [All contrasts](decision_expanded/contrasts.csv) · [Later rounds](decision_expanded/later_summary.csv) · [Audit](decision_expanded/verification.json) · [中文报告](decision_expanded/README.md)

**On plates**, F237 and F238 use Tahoe-100M. Sampling each of 16 groups once reduced CPA energy distance from 8.46 to 6.89. For State the paired reduction was −0.01. **In imaging**, R001–R096 cross three sources, eight forecasters, two histories and two budgets. These include the initial 18 pilot settings. The [16 timing settings](decision_expanded/timing_settings.csv) use the fraction of clear peaks captured.

We choose where to reveal the eighth frame and score the next four at all locations. Single decisions restore seven frames of recorded history. Sequential decisions advance four frames and hide optional readings the policy skipped. Each policy can choose one location or half, rounded down. We compute expected error for uniform sampling at the same budget.

The primary comparison for the expansion uses the GRU forecaster with disagreement among GRU, TCN and Transformer. With one location per round, sequential selection reduced nMAE by **1.514%** for S05 (2/2 folds), **0.532%** for S06 (3/4) and **0.071%** for S07 (2/4) relative to random. Using the preceding optional frame for ranking changed 74 of 439 later choices and increased error slightly in all three studies.

| History | Budget | Change beats random | Disagreement beats random | Change beats disagreement | Feedback helps change | Feedback helps disagreement |
|:---|:---|---:|---:|---:|---:|---:|
| Single | One | 23 | 21 | 17 | — | — |
| Single | Half | 23 | 22 | 17 | — | — |
| Sequential | One | **24** | 23 | 20 | 17 | 6 |
| Sequential | Half | 23 | 19 | 20 | 16 | 7 |

Each number counts strict wins among 24 source–forecaster pairs after averaging the held-out folds within each source. Change uses a single forecaster's expected absolute departure from the latest observation. Disagreement uses the same three models for every forecaster. Feedback comparisons hide the previous optional reading only for ranking. Each policy retains its own observation history for forecasting.

We replayed 484 choices across 43 batches from 24 acquisitions. Two S07 rounds lacked a valid outcome for at least one location. We retained their choices and scored the same 482 rounds for every policy. Two to four folds per source and reuse of outcomes limit inference. These retrospective results do not establish performance in a prospective experiment.

In `biowm benchmark reference`, `disagreement` is the primary series for R001–R096. `own` uses predicted change, `recent` uses observed change and `fixed` retains the first ranking. `blind` and `own_blind` hide the previous optional image when ranking. Each series compares against random sampling. Use the [contrast table](decision_expanded/contrasts.csv) for direct feedback comparisons.

## What changes with the reference predictor?

For the original 238 settings, each cell below counts settings in which the **model** had lower mean error than the indicated predictor. “Both” requires a lower mean error than each predictor in the same setting. The additional predictors were examined after the original evaluation. These comparisons are exploratory.

| Task | Additional predictor | Settings | Beats original | Beats additional | Beats both |
|:---|:---|---:|---:|---:|---:|
| A · Cell trajectories | Direct multi-step ridge regression | 104 | 67 | 57 | **50** |
| B · Cell populations | Mean drift | 24 | 0 | 6 | 0 |
| C · Protein levels | Ridge regression on 151 frames | 3 | 0 | 3 | 0 |
| D · Forecast revision | Direct multi-step ridge regression | 80 | 60 | 49 | **45** |
| E · Transfer | Shift estimated from training controls | 23 | 11 | 0 | 0 |
| F · Feedback | Shift with cumulative residual correction | 2 | 0 | 0 | 0 |
| G · Plate selection | Shift under the same coverage-first order | 2 | 1 | 0 | 0 |

For cell trajectories, 67 of 104 settings beat the original reference. In 17 of those 67, direct ridge regression achieved lower error than the model. This leaves 50 settings where the model beat both. Examine the [individual comparisons](reconstruction/comparisons.csv) and the [source-level summaries](reconstruction/by_source.csv) to see which experiments contributed.

- **B** pairs four methods with six sources. Within each setting the model and persistence start from the same latest sample and are scored against the same held-out data. Carrying the latest distribution forward gave a lower mean energy distance in all 24 settings. See the [setting means](reconstruction/paired_statistics.tsv).
- **A and D** overlap when the new reading restores the input used by A. Their wins cannot be added as independent observations.
- **F and the plate subset of G** use O09. For these two G settings the original comparison changes the measurement order. The additional comparison holds that order fixed and changes the predictor.

## Measurement timing

H001–H008 use optoFGFR (S02), with one image per field in the next 15 minutes. H009–H016 use yeast stress (M03), with one frame per colony and channel out of six. At each decision the trajectory predictions vote for times within one frame of their peaks. The fixed comparator chooses the best constant offset on training data. The direct comparator uses the known stimulus schedule to estimate capture at each offset.

The score is the fraction of clear peaks captured within one frame, **higher is better**. The CLI returns fractions, with paired advantage defined as model minus reference. S02 averages field rates within replicate. M03 first pools counts within each colony, then averages colonies within strain, strains within channel and channels within replicate. Each replicate has equal weight. Two channels do not create extra replicates. The 16 settings reuse eight forecasters from task A. Both comparators are references.

This retrospective analysis was added after inspecting the outcomes. It reuses held-out records from task A and is descriptive. Run `python -m scripts.decision_index` to rebuild the index and score catalog from the field and colony counts. Run `python -m unittest discover -s tests -p test_manuscript.py` to check task H and its comparison with A.

## Method coverage

Numbers count settings. A dash means the archive has no setting for that method and task. Task letters follow the [overview](../README.md#eight-tasks). Files use the original keys in the second row.

| ID | Method | A | B | C | D | E | F | G | H |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| | File key | `A1` | `A2` | `A3` | `A4` | `B` | `C` | `D` | `H` |
| B01 | ARX | 13 | — | — | 10 | — | — | 12 | 2 |
| B02 | LGSSM | 13 | — | — | 10 | — | — | 12 | 2 |
| B03 | GRU | 13 | — | 1 | 10 | — | — | 12 | 2 |
| B04 | TCN | 13 | — | — | 10 | — | — | 12 | 2 |
| B05 | Transformer | 13 | — | 1 | 10 | — | — | 12 | 2 |
| B06 | LatentODE | 13 | — | — | 10 | — | — | 12 | 2 |
| B07 | NeuralCDE | 13 | — | 1 | 10 | — | — | 12 | 2 |
| B08 | LatentSDE | 13 | — | — | 10 | — | — | 12 | 2 |
| B09 | scNODE | — | 6 | — | — | 1 | — | — | — |
| B10 | MIOFlow | — | 6 | — | — | 1 | — | — | — |
| B11 | CPA | — | 6 | — | — | 7 | 1 | 1 | — |
| B12 | GEARS | — | — | — | — | 3 | — | — | — |
| B13 | State | — | 6 | — | — | 7 | 1 | 1 | — |
| B14 | TxPert | — | — | — | — | 2 | — | — | — |
| B15 | scLAMBDA | — | — | — | — | 2 | — | — | — |
| | **Settings** | **104** | **24** | **3** | **80** | **23** | **2** | **98** | **16** |

## From one score to its uncertainty

1. Find the setting ID in the [catalog](../biowm/reference_results_v1.json) or [paired statistics](reconstruction/paired_statistics.tsv). The `series` column identifies the comparison used in the follow-up analysis.
2. Filter [paired_groups.csv](reconstruction/paired_groups.csv) by that ID. Subtract the model error from each reference error within the same group. Positive values favor the model.
3. Average the differences with equal weight per group. The sample SD describes variation across held-out groups with fitted weights fixed. `F221` and `F224` each have one group, so their SD is undefined.
4. For the eight main comparisons, see [95% intervals](reconstruction/paired_intervals.tsv). Each uses 20,000 paired resamples of the relevant sources, plates or replicates. The [task-level tests](reconstruction/by_task.csv) use Holm adjustment across the original seven tests for A–G.

## Evidence and follow-up analyses

| Directory | Contents |
|---|---|
| [reconstruction](reconstruction/README.md) | Reference predictors, forecast timing, matched comparisons and uncertainty estimates |
| [specificity](specificity/README.md) | Transfer accuracy, condition label permutations and target masking |
| [icml_followup](icml_followup/) | S02 and S13 follow-up protocols and grouped results |
| [exploratory](exploratory/) | Additional checks for S02 and transfer with no support examples |

Run the [offline checks](../scripts/README.md#offline-checks) to verify the tables against the archived evidence.
