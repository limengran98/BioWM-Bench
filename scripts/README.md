# Reproducing BioWM-Bench

[Overview](../README.md) · [Scoring guide](../docs/external-benchmark.md) · [Results](../reports/README.md) · [Historical runs](../docs/development-history.zh-CN.md#运行和复跑)

Run the commands below from the repository root. The Python package contains the scorer and reference catalog. The checkout also includes the tests, analysis scripts and archived tables.

## Rebuild the current catalog

The [setting table](../reports/expanded/settings_406.csv) gives one row per evaluation. The [group table](../reports/expanded/paired_1595.csv) gives one row per setting and held-out group, including the scores of both matched references. The [evaluated method registry](../configs/evaluated_methods.json) maps B01–B19 to the names in these files.

~~~bash
python -m scripts.build_expanded_catalog --check
python -m biowm benchmark summary
python -m biowm benchmark methods
python -m biowm benchmark reference --paper-task B --method Devo --source O06 --groups
~~~

The check requires only the Python standard library. It verifies the 406 setting IDs, the 1,595 group records and their means, matches the previous 350 primary scores and regenerates the 56 added records in memory. It compares these records and the complete group data with the JSON files included in the wheel. To **rewrite** those two files in a working copy, run `python -m scripts.build_expanded_catalog` without `--check`. This reconstructs score summaries from the archived tables. It does not fit the models or reproduce predictions from raw observations.

For historical comparisons, `python -m biowm benchmark summary --archive-v2` selects the 350 settings released in 0.5.0. Use `--archive-v1` for the 238 original settings and their historical primary series. Both options also work with `benchmark reference`. The `--groups` flag applies only to the current release.

## Measurement decisions

From a clean checkout, recompute the policy comparisons from archived H100 outputs, join them with the two plate settings and export the installable scores.

```bash
python -m scripts.decision_audit
python -m scripts.decision_index
python -m scripts.build_measurement_catalog
python -m biowm benchmark reference --paper-task G --source S05 --method B03
```

The first three commands rewrite derived files. The audit checks both runs, 123,904 actions and 17,352 pilot scores. The [protocol and GPU instructions](../reports/decision_expanded/README.md) cover full replay, which requires the original data, frozen weights, GPU dependencies and an H100. The public tables support offline verification without these inputs.

## Offline checks

With the project and NumPy installed, run the following commands locally. These checks require neither a training dataset nor a GPU.

```bash
python -m unittest discover -s tests -v
python -m scripts.reconstruction.verify
python -m biowm benchmark summary
```

The manuscript tests compare every default catalog series with the paired score tables. They also check the split between settings and groups, the two forecast origins, overlap between prediction and revision, and the effect of hiding the last optional image. The historical reconstruction verifier checks the 44 original CSV files against their recorded checksums, the reference catalog, the archived group scores and the energy-distance terms. For the downloads, use the following command on Linux.

```bash
(cd release-assets/v0.1.0 && sha256sum -c SHA256SUMS)
```

For a full scoring example, follow the [S04 walkthrough](../README.md#score-a-prediction) and compare the output with the expected errors. The [example model](../examples/s04_linear.py) shows how to write predictions for each held-out acquisition.

## Where to find each analysis

| Goal | Code | Saved results |
|---|---|---|
| Inspect all evaluated tasks and methods | [Catalog](../biowm/catalog.py) | [406 settings](../reports/expanded/settings_406.csv) |
| Rebuild added B and E results and all paired group records | [Catalog builder](build_expanded_catalog.py) | [56 additions](../biowm/expanded_results.json) and [1,595 paired scores](../reports/expanded/paired_1595.csv) |
| Compare model and reference errors across sources | [Source ratios](../reports/expanded/source_ratios.csv) | [Seven updated sign tests](../reports/expanded/source_tests.csv) |
| Understand the external scorer | [Scoring functions](../biowm/external_benchmark.py) | [Release specifications](../biowm/release_s04_v1.json) |
| Reconstruct measurement timing from field and colony counts | [Task H](timing_catalog.py) | [16 timing settings](../reports/decision_expanded/timing_settings.csv) |
| Compare simple predictors in the original 238 settings | [Reconstruction scripts](reconstruction/) | [Paired tables](../reports/reconstruction/) |
| Recreate original group differences and intervals | [Uncertainty estimation](reconstruction/uncertainty.py) | [Intervals](../reports/reconstruction/paired_intervals.tsv) |
| Recreate the original transfer analysis | [Specificity analysis](specificity/) | [Summary and protocol](../reports/specificity/README.md) |
| Check the S02 and S13 follow-ups | [Analysis script](icml_followup.py) | [Grouped results](../reports/icml_followup/) |

## Training and cluster jobs

Full training and inference depend on source-specific archives, frozen splits, matching software environments and, for some analyses, saved weights. The repository includes the S04 scoring bundle. Other raw datasets, cluster volumes and training checkpoints must be prepared separately. Review the [dataset registry](../configs/datasets.json), [runtime definitions](../configs/method_runtimes.json) and [implementation audit](../docs/implementation-audit.md) before launching jobs.

The [four-GPU](run_acp_h100.py) and [two-GPU](run_acp2_h100.py) coordinators were written for a shared H100 cluster. The four-GPU coordinator uses a deployment's pinned resume script if present, otherwise it loads [the bundled runner](resume_h100_folds.py). [Cluster setup and recovery](../docs/acp4-h100.md) describes the original environment.

On Linux with PyTorch installed, exercise the coordinators with temporary files and mocked jobs.

```bash
PYTHONPATH=.:scripts python -m unittest discover -s scripts -p 'test_acp*h100.py'
```

The earlier 35-source registry and the 15 methods define 525 candidate pairs. `python -m biowm summary` describes that planning registry. Use `python -m biowm benchmark summary` for the 406 evaluated settings and `python -m biowm benchmark methods` for the 19 evaluated methods.
