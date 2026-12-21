# Results and reproducibility • BioWM-Bench 0.6.0

Each [setting](settings_406.csv) has a unique ID. It identifies the task, source, method and protocol. The [paired table](paired_1595.csv) includes one row per setting and held-out group, with identical outcomes for the competing predictions. A–G minimize error. H maximizes peak capture. A and D share targets. Seeds, methods, overlapping protocols and experiment groups do not constitute independent studies.

| Scope | Records and what they measure |
|---|---|
| All eight tasks | [406 settings](settings_406.csv), [1,595 paired groups](paired_1595.csv), [reference counts](overview.csv) |
| B and E expansion | [56 settings](new_settings.csv) and [244 paired groups](new_pairs.csv) across 14 protocols. In the merged catalog these carry X identifiers. |
| Devo and CellFlow | [366 fits](primary/folds.csv), three initialization seeds per method and fold. Scores are averaged within each fold first. [Setting means](primary/summary.csv) |
| ExtraTrees and RBF-KRR | [122 fits](additional/folds.csv), one per method and fold. [Setting means](additional/summary.csv) |
| Additional controls | [Time records](compute.csv), [descriptor sensitivity](priors/summary.csv), [Devo training budgets](scaling/summary.csv), [alternate scorers](robustness_103.csv). No extra settings are counted. |
| Cross-source analysis | [Method pairs](cross_source_pairs.csv), [matched source counts](cross_task_summary.csv), [source ratios](source_ratios.csv), [sign tests](source_tests.csv) |
| Intervention assignment | [49 permutation tests](assignment49.csv), [matched panel scores](matched_panels.csv), [joint comparisons](comparison_49.csv). The eligible groups are shared between the two metrics in the joint comparison. |
| Other comparisons | [Ridge fits](ridge.csv), [before and after](revision.csv), [plate intervals](feedback_intervals.csv), [timing](timing_summary.csv) |

### Check an external result or reproduce a published score

Use the [access matrix](../../docs/access.csv) to identify the route for each source and task. For command-line examples see [external evaluation](../../docs/external-benchmark.md), [RNA submissions](../../docs/population-submissions.md) and [location policies](../../docs/location-policies.md). Scripts run locally. Some paths use upstream files or a previously prepared payload. The public validation files contain scores and checksums and do not replace the data needed for a new run.

Run these checks at the repository root using Python 3.10+ and NumPy.

~~~bash
python -m scripts.build_expanded_catalog --check
python -m scripts.check_release
python reports/expanded/check.py
python -m unittest discover -s tests
~~~

The first command compares the CLI catalog with the released CSVs. The second checks 488 method runs against 244 added group scores and verifies the access matrix and validation records. The third reproduces descriptive results and rewrites comparison_49.csv and trajectory_13.csv from existing group data. For model fitting see the [original code, training schedules and input dependencies](../../scripts/flow/README.md). Reproducing table aggregates does not entail refitting models or independently collecting experimental data.

The [archived 238-setting comparison](../reconstruction/README.md), [location and timing additions](../decision_expanded/README.md) and snapshots in the downloads directory preserve historical denominators. Use the files above for current coverage.
