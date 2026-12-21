# Reading the benchmark results

[Overview](../README.md) · [406 settings](expanded/settings_406.csv) · [1,595 paired group scores](expanded/paired_1595.csv) · [Task summaries](expanded/overview.csv) · [Method IDs](../configs/evaluated_methods.json) · [Offline checks](../scripts/README.md#offline-checks)

The current release evaluates **19 methods** across **23 sources** and **eight tasks**. A setting identifies a source, method, task and evaluation protocol. The 406 settings cover 182 distinct source–method pairs and 43 task–source pairs. A held-out group contributes one paired score for a setting. The same cells, acquisition days, donors or plates may contribute to several settings. To submit new predictions, see [external scoring coverage](../docs/external-benchmark.md).

## Release history

| Catalog | Included settings | Total settings | Paired group scores | CLI option |
|---|---|---:|---:|---|
| Original | [F001–F238](../biowm/reference_results_v1.json) | 238 | 967 | `--archive-v1` |
| 0.5.0 | F plus [96 location settings](../biowm/measurement_results_v2.json) and [16 timing settings](../biowm/timing_results.json) | 350 | 1,351 | `--archive-v2` |
| **0.6.0** | All of 0.5.0 plus [X001–X056](../biowm/expanded_results.json) | **406** | **1,595** | Default |

The original snapshot preserves the historical primary series. Release 0.5.0 and the current catalog use the common starting sample for task B. The [original paired statistics](reconstruction/paired_statistics.tsv) and [group table](reconstruction/paired_groups.csv) cover F001–F238. The 96 location settings contribute [320 fold scores](decision_expanded/folds.csv), and the 16 timing settings contribute [64 replicate scores](decision_expanded/timing_replicates.csv).

The [56 additional settings](expanded/new_settings.csv) evaluate Devo, CellFlow, ExtraTrees and RBF-KRR on six population forecasts and eight transfer protocols per method. For each of their [244 group scores](expanded/new_pairs.csv), average the three seed scores for each flow model within that group before averaging across groups. ExtraTrees and RBF-KRR each use a single fit per group. The CellFlow results use the main configuration. No exploratory scaling run contributes an extra setting.

~~~bash
python -m biowm benchmark summary
python -m biowm benchmark methods
python -m biowm benchmark reference --paper-task E --source O09 --method CellFlow --groups
python -m biowm benchmark summary --archive-v2
python -m biowm benchmark summary --archive-v1
~~~

The CellFlow query returns separate scores for all O09 queries and the original subset. The two groups of queries share the same 14 plates.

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

Each count is the number of settings in which the evaluated method strictly outperformed the specified reference on the mean held-out score. Lower error wins in A–G. Higher peak capture wins in H. For location selection the evaluated strategy ranks sites by model disagreement. The two parts of G use different outcomes and references.

| Task | First reference | Second reference | Settings | Beats first | Beats second | Beats both |
|:---|:---|:---|---:|---:|---:|---:|
| A · Cell trajectories | Latest reading | Full-history ridge | 104 | 67 | 57 | 50 |
| B · Cell populations | Latest distribution | Mean drift | 48 | 5 | 15 | 1 |
| C · Protein levels | Training median | Ridge on 151 frames | 3 | 0 | 3 | 0 |
| D · Forecast revision | Latest reading | Full-history ridge | 80 | 60 | 49 | 45 |
| E · Transfer | Matched controls or training mean | Shifted controls | 55 | 31 | 15 | 10 |
| F · Feedback | Vehicle controls | Shift with feedback correction | 2 | 0 | 0 | 0 |
| G · Plate order | Random order | Shift with coverage first | 2 | 1 | 0 | 0 |
| G · Imaging locations | Random sites | Predicted change | 96 | 85 | 22 | 22 |
| H · Imaging time | Fixed time | Stimulus schedule | 16 | 7 | 0 | 0 |
| **Total** | | | **406** | **256** | **161** | **128** |

The method beat both references on 128 settings, exactly one on 161 settings and neither on 117. These counts weight settings equally. Some reference predictors were added after inspecting the first results, so comparisons are exploratory.

- **A and D** share prediction targets. D restores the most recent observations and scores the revised forecast. The final error can repeat the corresponding A result. To assess the value of new observations, compare the reduction in model error with the reduction for persistence. Cross-source [pair orderings](expanded/cross_source_pairs.csv) record whether each method ever led on a matched source. This frequency alone does not estimate the loss from choosing a model for another study.
- **B** pairs eight methods with six sources. Each method and its persistence reference start from the same sample. Of the 24 historical settings, none beat persistence. After adding 24 settings, Devo on TRAPS-seq (X022, O06) was the only method–source pair to outperform both references. The comparison covers two held-out times.
- **E** tests six sources under eight protocols. The 55 settings include two distinct transfer tests on PerturbSci and two overlapping query sets on Tahoe-100M. The median source-level ratio of model to shifted-control error AUC was 1.15. Each source contributes its own median ratio. [Source summaries](expanded/source_ratios.csv) and the [seven sign tests](expanded/source_tests.csv) report the corresponding units and multiplicity adjustment.
- **F and the plate subset of G** share O09. In plate selection, the first comparison varies the order of measurement. The second keeps the order fixed and changes the predictor.

### Identifying interventions

At zero support, 49 of the 55 transfer settings had at least two interventions in a common test context. A model scored higher than shifted controls on pair assignment in 14 of these settings. Two comparisons, X047 and X048, remained significant at 0.05 after Holm correction across all 49 tests. Both use the same seven eligible Tahoe-100M plates. The [assignment table](expanded/assignment49.csv) reports 20,000 permutations per setting. Use `holm_49` for this release. Where present, `holm_21` describes the earlier test family.

## Measurement timing

H001–H008 use optoFGFR (S02), with one image per field in the next 15 minutes. H009–H016 use yeast stress (M03), with one frame per colony and channel out of six. At each decision the trajectory predictions vote for times within one frame of their peaks. The fixed comparator chooses the best constant offset on training data. The direct comparator uses the known stimulus schedule to estimate capture at each offset.

The score is the fraction of clear peaks captured within one frame, **higher is better**. The CLI returns fractions, with paired advantage defined as model minus reference. S02 averages field rates within replicate. M03 first pools counts within each colony, then averages colonies within strain, strains within channel and channels within replicate. Each replicate has equal weight. Two channels do not create extra replicates. The 16 settings reuse eight forecasters from task A. Both comparators are references.

This retrospective analysis was added after inspecting the outcomes. It reuses held-out records from task A and is descriptive. Run `python -m scripts.decision_index` to rebuild the index and score catalog from the field and colony counts. Run `python -m unittest discover -s tests -p test_manuscript.py` to check task H and its comparison with A.

## Method coverage

Numbers count settings. A dash means the archive has no setting for that method and task. Task letters follow the [overview](../README.md#eight-tasks). The CLI accepts the original keys in the second row via `--task`. The release CSVs and `--paper-task` use the paper letters in the header. Run `python -m biowm benchmark methods` for the source list and count for each method.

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
| B16 | Devo | — | 6 | — | — | 8 | — | — | — |
| B17 | CellFlow | — | 6 | — | — | 8 | — | — | — |
| B18 | ExtraTrees | — | 6 | — | — | 8 | — | — | — |
| B19 | RBF-KRR | — | 6 | — | — | 8 | — | — | — |
| | **Settings** | **104** | **48** | **3** | **80** | **55** | **2** | **98** | **16** |

## From one score to its uncertainty

1. Look up the setting ID in [settings_406.csv](expanded/settings_406.csv). The `first` and `second` columns name the two references. For example, F150 evaluates GRU on S04 in task D.
2. Filter [paired_1595.csv](expanded/paired_1595.csv) by ID. A group label is local to its setting. For each held-out group, subtract the model error from the corresponding reference error. For peak capture, subtract the reference score from the model score. A positive difference favors the model.
3. Average the paired differences with equal weight per group. The sample SD describes variation across groups. The six single-group settings F221, F224 and X033–X036 have no estimable group SD.
4. To compare a model against the second reference across sources, inspect the [source ratios](expanded/source_ratios.csv) and [updated tests](expanded/source_tests.csv). The seven tests include A–F and G on plates, covering 294 settings. None passed a 0.05 threshold after Holm correction. The [earlier intervals](reconstruction/paired_intervals.tsv) and [earlier tests](reconstruction/by_task.csv) use the original 238 settings. Their B and E aggregates predate the four new methods.

The installed scorer also returns the group scores. For example, run `python -m biowm benchmark reference --paper-task D --source S04 --method GRU --groups`. In the resulting JSON, `comparison.groups` contains the model score and both matched references for each of the three held-out dates.

## Evidence and follow-up analyses

| Directory | Contents |
|---|---|
| [expanded](expanded/) | Current setting and group scores, matched references, source tests and intervention assignment |
| [reconstruction](reconstruction/README.md) | Original 238 settings, reference predictors, forecast timing, matched comparisons and uncertainty estimates |
| [specificity](specificity/README.md) | Original transfer analysis, condition label permutations and target masking |
| [icml_followup](icml_followup/) | S02 and S13 follow-up protocols and grouped results |
| [exploratory](exploratory/) | Additional checks for S02 and transfer with no support examples |

Run the [offline checks](../scripts/README.md#offline-checks) to verify the tables against the archived evidence.
