# Reproducing BioWM-Bench

[Overview](../README.md) · [Scoring guide](../docs/external-benchmark.md) · [Results](../reports/README.md) · [Historical runs](../docs/development-history.zh-CN.md#运行和复跑)

Run the commands below from the repository root. The Python package contains the scorer and reference catalog. The checkout also includes the tests, analysis scripts and archived tables.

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

The manuscript tests compare every default catalog series with the paired score tables. They also check the split between settings and groups, the two forecast origins, overlap between prediction and revision, and the effect of hiding the last optional image. The reconstruction verifier checks the 44 CSV files against their recorded checksums, the reference catalog, the archived group scores and the energy-distance terms. For the downloads, use the following command on Linux.

```bash
(cd release-assets/v0.1.0 && sha256sum -c SHA256SUMS)
```

For a full scoring example, follow the [S04 walkthrough](../README.md#score-a-prediction) and compare the output with the expected errors. The [example model](../examples/s04_linear.py) shows how to write predictions for each held-out acquisition.

## Where to find each analysis

| Goal | Code | Saved results |
|---|---|---|
| Inspect task labels and archived scores | [Catalog](../biowm/catalog.py) | [Reference results](../biowm/reference_results_v1.json) |
| Understand the external scorer | [Scoring functions](../biowm/external_benchmark.py) | [Release specifications](../biowm/release_s04_v1.json) |
| Reconstruct measurement timing from field and colony counts | [Task H](timing_catalog.py) | [16 timing settings](../reports/decision_expanded/timing_settings.csv) |
| Compare simple predictors in the original 238 settings | [Reconstruction scripts](reconstruction/) | [Paired tables](../reports/reconstruction/) |
| Calculate group differences and intervals | [Uncertainty estimation](reconstruction/uncertainty.py) | [Intervals](../reports/reconstruction/paired_intervals.tsv) |
| Test whether predictions distinguish perturbations | [Specificity analysis](specificity/) | [Summary and protocol](../reports/specificity/README.md) |
| Check the S02 and S13 follow-ups | [Analysis script](icml_followup.py) | [Grouped results](../reports/icml_followup/) |

## Training and cluster jobs

Full training and inference depend on source-specific archives, frozen splits, matching software environments and, for some analyses, saved weights. The repository includes the S04 scoring bundle. Other raw datasets, cluster volumes and training checkpoints must be prepared separately. Review the [dataset registry](../configs/datasets.json), [runtime definitions](../configs/method_runtimes.json) and [implementation audit](../docs/implementation-audit.md) before launching jobs.

The [four-GPU](run_acp_h100.py) and [two-GPU](run_acp2_h100.py) coordinators were written for a shared H100 cluster. The four-GPU coordinator uses a deployment's pinned resume script if present, otherwise it loads [the bundled runner](resume_h100_folds.py). [Cluster setup and recovery](../docs/acp4-h100.md) describes the original environment.

On Linux with PyTorch installed, exercise the coordinators with temporary files and mocked jobs.

```bash
PYTHONPATH=.:scripts python -m unittest discover -s scripts -p 'test_acp*h100.py'
```

The earlier 35-source registry and the 15 methods define 525 candidate pairs. `python -m biowm summary` describes that planning registry. Use `python -m biowm benchmark summary` for the 350 evaluated settings.
