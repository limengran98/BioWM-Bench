# Evaluate a new imaging-location policy (Task G)

Use a local Python function to choose locations for optional imaging. The evaluator follows **your choices** through all 96 settings with the eight archived forecasters. Each score measures prediction error over the next four frames at all candidate locations. Lower nMAE is better.

## Quick start

Run from the repository root with Python 3.10 or later. The commands use the standard library and the checked-in [decision archive](../reports/decision_expanded/). They do not require a GPU, model weights or a new fit.

~~~sh
python scripts/external_locations.py --policy examples/your_location_policy.py --output results/locations.csv
~~~

Copy [the example](../examples/your_location_policy.py) and edit its `select` function. A simple rule that ranks the two latest routine measurements by their absolute difference looks like this.

~~~python
def select(view):
    order = sorted(view.candidates, key=lambda c: (-c.recent, c.unit))
    return [c.unit for c in order[:view.k]]
~~~

Pass the path to your file with `--policy`. You can also pass `own`, `disagreement` or `recent` to run a built-in rule. The module executes locally with your Python process's permissions. Run only code you trust.

The Python API accepts the same callback directly.

~~~python
from scripts.external_locations import evaluate
from examples.your_location_policy import select

scores = evaluate(select)
print(scores[0])
~~~

## What a policy may use

The function receives one immutable view per decision. Return a list or tuple of exactly `view.k` distinct string IDs from the current set. An unknown ID, duplicate, wrong count or invalid return type stops the evaluation. Keep the rule deterministic and use only the supplied view. Do not carry information across settings or read outcome tables in your callback.

| Field | Meaning |
|---|---|
| `view.model` | Fixed forecaster, B01 through B08 |
| `view.mode` | `single` restores recorded history each round. `multi` uses this policy's own preceding choices. |
| `view.budget`, `view.k` | `one` means one location. `half` means half the candidate count, rounded down. |
| `view.origin` | Within-batch frame index, starting at 7 and advancing by four |
| `view.candidates` | Tuple of eligible locations, sorted by string ID |
| `c.unit` | Location ID within the batch. Built-in policies break ties by that string. |
| `c.priority` | Current forecaster's predicted change from the latest routine reading |
| `c.disagreement` | Pairwise prediction disagreement among GRU, TCN and Transformer |
| `c.recent` | Absolute change between the two most recent routine readings |
| `c.history_visible` | Whether the previous optional frame is permitted in the current history. Natural missingness is preserved. |

The callback receives the priority and disagreement **only for the applicable history**. The current optional reading, future observations, availability flags, losses and scores of alternative actions are excluded. Eligibility uses routine observations made before selection. A unit absent from the immediately preceding multi-round choice has its previous optional frame masked. The first round starts with the recorded history. A batch starts afresh.

## What the score means

The three sources are S05 (wells), S06 (locations on a slide) and S07 (fields of view). For each source, the eight forecasters, two budgets and two history modes yield 32 settings. Every policy faces 484 rounds across 43 batches for each forecaster, budget and mode, including two unscorable S07 rounds. The latter still propagate actions to the next round. The evaluator scores the remaining 482 rounds.

For each location, the fixed forecaster has four recorded losses, corresponding to whether the prior optional frame was permitted and whether the current image is selected. The scorer chooses the appropriate entry after receiving the action. Location errors are averaged within each valid round, then equally across rounds within a batch, batches within an acquisition, acquisitions within a fold and folds within a source. See the [protocol](../reports/decision_expanded/protocol.md) for the acquisition schedule and eligibility criteria.

The CSV contains one row per `mode, budget, model, source`, plus the fold count, your `nMAE`, the archived `random`, `own` and `disagreement` errors, and percentage improvement relative to random. Positive improvement means lower error. The random reference is the exact expectation under independent uniform selection without replacement at each round. The 96 settings share measurements and should not be treated as independent experiments.

## Verification

~~~sh
python scripts/external_locations.py --validate --output results/location-validation.csv
python -m unittest discover -s tests -p test_external_locations.py
~~~

Validation checks file digests, both built-in policies' per-round actions and history masks, round losses, 320 fold scores per policy and 96 final means per policy. The [validation CSV](location-validation.csv) includes replayed and archived errors with absolute differences. The largest discrepancy in either rule's setting means is below 1e-12. [Original rollout](../scripts/decision_rollout.py) and [aggregation audit](../scripts/decision_audit.py) document the original calculations.

## Scope

This is open, retrospective evaluation of a new **selection policy** on fixed forecasts. The local data include possible outcomes so the evaluator can replay new choices. There is no hidden test server or security sandbox. Do not tune on test labels or use stored losses to choose locations. Replacing the forecaster, requesting a different observation schedule, or testing a policy that requires raw images needs additional data and computation. Plate selection follows a separate protocol.

## 中文说明

复制示例中的 `select(view)`，只根据当前提供的优先级、模型分歧、近期变化和位置标识返回恰好 `view.k` 个不同的候选位置。多轮回放沿用该策略自己的上轮选择。评分覆盖所有候选位置，误差越低越好。此接口可测试新的选点规则，沿用八个既有预测器。它属于本地开放回放，评测数据含有评分所需的历史结果，请勿读取这些结果来选点或调参。
