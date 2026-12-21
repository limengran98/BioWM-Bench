![BioWM-Bench — A benchmark for biological world models. 23 experimental sources, 8 tasks, 15 methods, 350 evaluation settings.](docs/assets/biowm.svg)

<p align="center">
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <a href="#eight-tasks">Tasks</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="reports/README.md">Results</a> &nbsp;·&nbsp;
  <a href="docs/external-benchmark.md">Evaluate your model</a> &nbsp;·&nbsp;
  <a href="scripts/README.md">Reproduce</a>
</p>

**Can a biological world model forecast a change, revise its prediction and decide what to measure next?** BioWM-Bench tests these questions separately, using the same held-out outcomes for each method and its references.

The benchmark draws on **23 experimental sources**. We match each method to the inputs it can use and the outcomes the experiment can verify. This gives **142 distinct source–method pairs** across **15 methods**. A pair can support several tasks or test conditions, yielding **350 evaluation settings**.

## Eight tasks

| Task | Experimental question | Sources | Methods | Settings | File key |
|:---|:---|---:|---:|---:|:---:|
| **A** · Cell trajectories | How will the signal in the same cell change? | 13 | 8 | 104 | `A1` |
| **B** · Cell populations | How will the distribution of cell states change? | 6 | 4 | 24 | `A2` |
| **C** · Protein levels | What final protein level does the earlier trajectory predict? | 1 | 3 | 3 | `A3` |
| **D** · Forecast revision | How much does one new reading improve the forecast? | 10 | 8 | 80 | `A4` |
| **E** · Transfer | How accurate are predictions under a new condition? | 6 | 7 | 23 | `B` |
| **F** · Feedback | Can observed errors improve later predictions? | 1 | 2 | 2 | `C` |
| **G** · Measurement selection | Which group or imaging location should we measure next? | 4 | 10 | **98** | `D` |
| **H** · Measurement timing | When should we take a single image to capture a signaling peak? | 2 | 8 | **16** | `H` |
| **Total** | **Distinct sources and methods across tasks** | **23** | **15** | **350** | |

**131** prediction settings · **105** adaptation and transfer settings · **114** measurement decisions

[Method coverage](reports/README.md#method-coverage) · [Original 238 settings](reports/reconstruction/paired_statistics.tsv) · [96 imaging settings](reports/decision_expanded/summary.csv) · [All 98 decisions](reports/decision_expanded/decision_index.csv) · [16 timing settings](reports/decision_expanded/timing_settings.csv)

## Does the last image help choose the next one?

Imagine a microscope with time for one extra image per round. We replayed **43 batches** from three studies, then scored the next four frames at every location. In **24 of 24** source–forecaster pairs, prioritizing the largest predicted change beat uniform random sampling on average. The error reductions ranged from **0.025% to 4.811%**.

| Sequential decisions · one location per round | Beats random | Benefits from using the last optional image to rank locations |
|:---|---:|---:|
| Largest predicted change | **24/24** | **17/24** |
| Disagreement among GRU, TCN and Transformer | 23/24 | 6/24 |

Both strategies use all acquired observations to forecast. The last column hides the preceding optional image only when computing priorities. Each pair shares experimental data across budgets and policies. The [results guide](reports/README.md#measurement-decisions) details the primary GRU comparison, both budgets and the limits of this retrospective analysis.

[Policy comparisons and fold SDs](reports/decision_expanded/contrasts.csv) · [Fold scores](reports/decision_expanded/folds.csv) · [Offline checks](scripts/README.md#measurement-decisions)

## Does the most accurate forecaster choose the best time to image?

Across both studies, GRU had the lowest trajectory error in A. When each model used its predicted peaks to choose one image in H, Latent ODE captured the most peaks among the eight forecasters.

| Study | GRU | Latent ODE | Fixed time | Direct choice from the stimulus schedule |
|:---|---:|---:|---:|---:|
| optoFGFR | 52.87% | 53.72% | 35.67% | **69.75%** |
| Yeast stress | 64.23% | 80.12% | 91.04% | **91.12%** |

Entries show mean capture of clear peaks. A time fixed using the training data already captured most yeast peaks. [Scoring and scope](reports/README.md#measurement-timing) · [Replicate scores](reports/decision_expanded/timing_replicates.csv)

```bash
python -m biowm benchmark reference --paper-task H
```

## Quickstart

Use **Python 3.10+**. The catalog and example scorer require only NumPy. Run the commands from a fresh checkout.

```bash
git clone https://github.com/limengran98/BioWM-Bench.git
cd BioWM-Bench
python -m pip install .
biowm benchmark summary
biowm benchmark support
biowm benchmark reference --paper-task D --source S04 --method B03
```

The last command retrieves the GRU forecast for an ERK reporter. Across three held-out imaging dates, the mean normalized absolute error after the new reading was **0.1457** for the GRU and **0.2290** for persistence, which repeats the last observation. The [paired table](reports/reconstruction/paired_statistics.tsv) also reports **0.2113** for direct ridge regression. Look up `F150` to see the differences and their variation across dates.

> Use `--paper-task` for letters A–H and `--task` for the original file keys. For example, `--paper-task D` and `--task A4` both select forecast revision. The archived [v0.1.0 wheel](release-assets/v0.1.0/) uses the original keys only. Query the four location settings for a pair with `biowm benchmark reference --paper-task G --source S05 --method B03`. Add `--archive-v1` to `benchmark summary` or `benchmark reference` to reproduce the original catalog.

### Score a prediction

**All eight tasks accept new submissions.** `biowm benchmark reference` queries **350 archived settings from 23 sources**. `biowm benchmark support` lists the **11 task–source pairs** that accept external predictions or decisions. These cover seven studies. The archive contains 43 pairs in total. Reproducing a historical fit can require additional data and weights.

| Tasks | Sources accepting submissions | Data access |
|---|---|---|
| A · Trajectories, D · Forecast revision | S04, S07 | S04 bundle in the repository, S07 from Zenodo |
| B · Populations, C · Protein endpoints | B on M04, C on S09 | M04 included, S09 from Figshare |
| E · Transfer, F · Feedback, G · Selection | O09 | 14 plate folds included. E covers known conditions on new plates. G scores fixed plate measurement orders. |
| H · Timing | S02, M03 | Training counts, past observations and stimulus schedules included |

For the 96 imaging location settings in G, the release supports auditing archived decisions only. See the [scoring guide](docs/external-benchmark.md) and [NumPy examples for B, C and E–H](examples/external_predictions.py). The following example uses the bundled S04 data.

```bash
python -m zipfile -e release-assets/v0.1.0/s04-a1-a4-v1.zip work/
biowm benchmark baseline --paper-task D --bundle work/s04-a1-a4-v1 \
  --output work/persistence
biowm benchmark score --paper-task D --bundle work/s04-a1-a4-v1 \
  --predictions work/persistence --model persistence-v1 \
  --track controlled --output work/score.json
```

The persistence baseline should give **0.321961** before the reading and **0.228993** after it. Both forecasts target the same four future frames. To evaluate a trained model, adapt the [NumPy example](examples/s04_linear.py) and follow the [prediction format and scoring guide](docs/external-benchmark.md).

## Reading the results

Each setting pairs the method and its reference on the same held-out groups. In A–G, lower mean error wins. In H, higher mean peak capture wins. The [results guide](reports/README.md) compares the original references with additional simple predictors and shows where the conclusion changes.

**Population prediction (B).** In all 24 settings, carrying forward the latest measured distribution gave a lower mean energy distance than the model. Each setting pairs one source with one method and averages both errors over the same held-out groups.

For revision (D), a positive extra gain means the model's error fell more than persistence error. It can still have a larger final error.

Groups may recur across methods, and tasks A and D share some outcomes. Compare methods **within each task** and inspect the [uncertainty intervals](reports/reconstruction/paired_intervals.tsv) before generalizing across sources.

## Repository guide

| Start here | What you will find |
|---|---|
| [`biowm/`](biowm/) · [`configs/`](configs/) | Scoring, model implementations, source definitions and task protocols |
| [`examples/`](examples/) · [`release-assets/`](release-assets/v0.1.0/) | A trainable example, the S04 bundle and archived downloads with checksums |
| [`reports/`](reports/README.md) | Results by task and method, paired comparisons and follow-up analyses |
| [`scripts/`](scripts/README.md) · [`tests/`](tests/) | Reproduction commands, statistical checks and cluster runners |
| [Source audits](docs/implementation-audit.md) · [Development history](docs/development-history.zh-CN.md) | Eligibility decisions, original experiment records and cluster instructions |

Data usage terms vary by source. See the [dataset registry](configs/datasets.json), [included panel credits](biowm/panels/NOTICE.md) and the [S04 attribution and S07 source record](docs/external-benchmark.md) before redistributing data.
