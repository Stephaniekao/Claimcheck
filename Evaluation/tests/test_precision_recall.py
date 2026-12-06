"""python -m unittest discover Evaluation/tests"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import precision_recall as P  # noqa: E402
from claimcheck_baseline import metrics as M  # noqa: E402


def toy(n_answers: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    answer = np.repeat(np.arange(n_answers), 3)
    pos = rng.random(len(answer)) < 0.1
    risk = np.round(np.where(pos, rng.random(len(answer)) * .6 + .4, rng.random(len(answer)) * .8), 2)  # ties on purpose
    return pd.DataFrame({"pos": pos, "risk": risk, "answer": answer})


class Bootstrap(unittest.TestCase):
    def test_identity_draw_equals_metrics_average_precision(self):
        d = toy()
        b = P.Bootstrap(d, np.random.default_rng(1))
        b.draws = np.arange(len(b.answers))[None, :].repeat(P.N_BOOT, 0)  # every answer exactly once
        gold = pd.Series(np.where(d.pos, "Unsupported", "Supported"))
        self.assertAlmostEqual(b.auprc()[0], M.average_precision(gold, d.risk), places=12)

    def test_threshold_comes_from_validation_only(self):
        val, test = toy(seed=2), toy(seed=3)
        r = P.evaluate(val, test, np.random.default_rng(0))
        self.assertEqual(r["validation_threshold"], P.threshold_on_validation(val))
        self.assertGreaterEqual(r["validation_recall_at_threshold"], P.TARGET_RECALL)
        flagged = test.risk >= r["validation_threshold"]
        self.assertEqual(r["test_flagged"], int(flagged.sum()))
        lo, hi = r["test_precision_ci95"]
        self.assertLessEqual(lo, r["test_precision"])
        self.assertLessEqual(r["test_precision"], hi)


if __name__ == "__main__":
    unittest.main()
