# External predictions for population forecasts and transfer

This source-checkout route scores an external method on the **same 13 RNA protocols and 59 folds** used for the additional methods. It covers five B sources and six E sources. O09 E also has an included CLI panel for the known-condition subset. Use the [main CLI](external-benchmark.md) for the M04 imaging population. The [validation records](population-validation.json) contain each control score, reference value, budget curve and input manifest digest.

## Data and access

**Requires a locally prepared BioWM payload.** This checkout contains the scorer, adapters and archived numerical scores. It does not contain frozen RNA matrices for all studies. Downloading the repository alone does not recreate these folds. The example below assumes an existing payload with matching files under `runs/`. See the [source registry](../configs/datasets.json), [original preparation workflows](development-history.zh-CN.md), [storage layout](storage.md) and [reproduction notes](../scripts/flow/README.md). The read-only inputs are constrained by source terms. Never send the full payload or its held-out outcomes to a prediction provider.

| Protocol key | Fold identifiers | Directory inside runs/ |
|---|---|---|
| B_O01 | 480, 600 | O01/a2-a549-v1 |
| B_O02 | 60, 120 | O02/a2-kcl-v1 |
| B_O03 | 1, 2 | O03/a2-untargeted-v1 |
| B_O04 | 5760, 7200 | O04/a2-timecourse-wells-v1 |
| B_O06 | 360, 960 | O06/a2-endpoint-pool-v1 |
| E_O03 | 1–6 | O03/b-untargeted-v1 |
| E_O04 | 1–5 | O04/b-pulse-duration-v1 |
| E_O07known | 1 | O07/b-whole-known-target-v1 |
| E_O07novel | 1–3 | O07/b-whole-v1 |
| E_O08 | 1–3 | O08/b-combinations-v1 |
| E_O09known | 1–14 | O09/b13-state-known-plate-v1 |
| E_O09all | 1–14 | O09/b13-state-all-eligible-plate-v1 |
| E_O10 | 1–3 | O10/b-controlled-donor-v1 |

O09 descriptors also reference vehicle matrices and fold inputs. Keep the files they identify available. The two O09 protocols share plates. The [frozen loaders](../scripts/flow/src) check file digests against the local manifests. The scorer also checks each reconstructed control against the independent [released fold table](../reports/expanded/new_pairs.csv). Run Python with assertions enabled. The original evaluator used Python 3.10, NumPy 1.26.4 and SciPy 1.11.4.

## Submit one model

From the repository root, run these commands with new output paths. Preparation and scoring run on the evaluator side. Only the inputs directory is needed to produce predictions. The example copies the supplied controls as a baseline.

~~~bash
python -m pip install '.[population]'
P=/path/to/payload
K=B_O01
python scripts/external_populations.py prepare --key "$K" --payload "$P" --output work/input
python scripts/external_populations.py baseline --inputs work/input --output work/pred
python scripts/external_populations.py score --key "$K" --payload "$P" --model carry-v1 --predictions work/pred --output work/score.json
~~~

Replace the baseline command with a model. Save one floating NumPy array per fold using the matching filename and exactly the shape and ordering of `controls`. Keep train and test folds separate. The input also includes `protocol`, `fold` and protocol-specific training arrays. Fit using only that fold's training data. Do not use query or support outcomes, even if present on your machine. For example, given a function predict that consumes one visible fold:

~~~python
from pathlib import Path
import numpy as np

out = Path("work/my_model")
out.mkdir(parents=True, exist_ok=False)
for file in sorted(Path("work/input").glob("fold-*.npz")):
    with np.load(file, allow_pickle=False) as z:
        prediction = np.asarray(predict(dict(z)), dtype=float)
        assert prediction.shape == z["controls"].shape
        np.save(out / (file.stem + ".npy"), prediction, allow_pickle=False)
~~~

- B uses the experimental time or replicate split. In O03, the first axis indexes guide groups. Elsewhere, each draw uses the same last observed time point. B predictions are scored by energy distance.
- E_O03, E_O07 and E_O08 concatenate query and support controls in that order. Split boundaries follow `panel_sizes`. Fit arrays and condition labels are supplied. E_O04 uses a shared starting population. E_O09 arrays pair query and support controls along the second axis. E_O10 includes a donor's measured PBS in column zero, which must be preserved.
- E submissions are **initial** predictions. The evaluator applies the same support corrections, budget nodes and clipping convention as the archived comparison. It integrates energy distance over budget and divides by the largest budget. It does not evaluate arbitrary online adaptation rules. The [scoring code](../scripts/flow/expanded/diagnostics.py) specifies each transformation.
- Results average held-out folds equally. Inputs, controls and predictions remain local. This is an offline evaluation, with no protection against an evaluator who accesses the held-out data.

## Verify all panels

~~~bash
python scripts/external_populations.py validate --payload "$P" --output work/check.json
~~~

All 59 control scores matched the released values in the CPU check. File-based end-to-end control submissions also scored 0.1565690071 for B_O01 and 2.6040851525 for E_O07novel. These checks test scoring and formatting. No new settings enter the 406 archived comparisons.
