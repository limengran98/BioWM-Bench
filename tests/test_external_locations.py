import math
import unittest
from pathlib import Path

from scripts import external_locations as loc


def row(unit, value, scored=1):
    # A previously hidden location has a deliberately different priority.
    return dict(unit=unit, priority_B03_0=value, priority_B03_1=value + 10,
                spread_0=0.1, spread_1=0.2, recent=0.5, scored=scored, measured=1,
                loss_B03_00=1, loss_B03_01=2, loss_B03_10=3, loss_B03_11=4)


class ExternalLocationsTest(unittest.TestCase):
    def test_only_visible_priorities_and_unscored_history(self):
        views = []

        def policy(view):
            views.append(view)
            return loc.BUILTINS["own"](view)

        rounds = {7: [row("2", 3), row("10", 3, scored=0), row("4", 1)],
                  11: [row("10", 1), row("2", 5), row("4", 3)]}
        first, second = loc.rollout(rounds, "B03", "multi", "half", policy)
        self.assertIsNone(first[-1])
        # Lexical tie-break and floor(3/2) pick "10", even though unscored.
        self.assertEqual(first[3], {"10"})
        self.assertEqual(second[2], {"10"})
        self.assertEqual(second[3], {"10"})
        self.assertEqual(second[-1], (4+1+1)/3)
        visible, hidden, _ = views[1].candidates
        self.assertEqual(visible, loc.Candidate("10", 11, 0.2, 0.5, True))
        self.assertEqual(hidden, loc.Candidate("2", 5, 0.1, 0.5, False))
        self.assertEqual(set(hidden._fields),
                         {"unit", "priority", "disagreement", "recent", "history_visible"})
        self.assertEqual(set(views[1]._fields),
                         {"model", "mode", "budget", "origin", "k", "candidates"})
        with self.assertRaises(AttributeError):
            hidden.priority = 999

    def test_single_resets_and_multi_tracks_own_previous_actions(self):
        rounds = {7: [row("a", 7), row("b", 3)],
                  11: [row("a", 1), row("b", 3)]}
        own = loc.BUILTINS["own"]
        single = list(loc.rollout(rounds, "B03", "single", "one", own))
        multi = list(loc.rollout(rounds, "B03", "multi", "one", own))
        self.assertEqual(single[-1][2], {"a", "b"})
        self.assertEqual(single[-1][3], {"b"})
        self.assertEqual(multi[-1][2], {"a"})
        self.assertEqual(multi[-1][3], {"a"})
        alternate = list(loc.rollout(rounds, "B03", "multi", "one", lambda view: ["b"]))
        self.assertEqual(alternate[-1][2], {"b"})

    def test_returning_location_cannot_reuse_older_measurement(self):
        rounds = {7: [row("a", 7), row("b", 3), row("c", 1)],
                  11: [row("b", 3), row("c", 1)],
                  15: [row("a", 7), row("b", 3)]}
        choices = list(loc.rollout(rounds, "B03", "multi", "one", loc.BUILTINS["own"]))
        self.assertEqual([r[2] for r in choices], [{"a", "b", "c"}, set(), {"b"}])

    def test_no_budget_or_identity_violations(self):
        view = loc.Round("B03", "single", "half", 7, 2,
                         tuple(loc.Candidate(k, 1, 2, 3, True) for k in "abcd"))
        for invalid in (["a"], ["a", "b", "c"], ["a", "a"], ["a", "e"], [0, 1], "ab"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                loc.choose(lambda v: invalid, view)

    def test_parent_mean_is_not_pooled(self):
        groups = {("a", 1): 0, ("a", 2): 0, ("b", 1): 1}
        self.assertEqual(loc.collapse(loc.collapse(groups))[()], 0.5)

    def test_full_replay_matches_actions_folds_and_means(self):
        rows = loc.validate()
        self.assertEqual(len(rows), 96)
        self.assertEqual(sum(row["folds"] for row in rows), 320)
        for row in rows:
            for rule in ("own", "disagreement"):
                self.assertLess(row[rule + "_abs_diff"], 1e-12)

    def test_external_file_scores_all_settings(self):
        example = Path(__file__).resolve().parents[1] / "examples/your_location_policy.py"
        scores = loc.evaluate(loc.load_policy(str(example)))
        self.assertEqual(len(scores), 96)
        self.assertTrue(all(math.isfinite(r["nMAE"]) for r in scores))
        # The submitted policy can produce scores different from both references.
        self.assertTrue(any(r["nMAE"] not in (r["own"], r["disagreement"]) for r in scores))


if __name__ == "__main__":
    unittest.main()
