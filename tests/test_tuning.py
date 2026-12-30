"""Tests for stratification, validation-only tuning and dataset integrity."""
from pathlib import Path
import hashlib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.tuning import (
    DEFAULT_RATES, DEFAULT_TUNING_SEEDS, stratified_kfold,
    tune_learning_rates, tune_dataset,
)


class TuningTests(unittest.TestCase):
    """Check all new functionality with deterministic synthetic data."""

    def setUp(self):
        """Generate imbalanced binary data, treated as the outer training set."""
        rng = np.random.default_rng(42)
        self.y = np.array([0] * 23 + [1] * 9)
        self.X = rng.normal(size=(len(self.y), 4))
        self.X[:, 0] += self.y * 1.5

    def test_stratified_folds_partition_and_balance(self):
        """All rows appear in one validation fold and classes are balanced."""
        folds = stratified_kfold(self.y, 3, 42)
        all_va = np.concatenate([va for _, va in folds])
        np.testing.assert_array_equal(np.sort(all_va), np.arange(len(self.y)))
        counts = []
        sizes = []
        for tr, va in folds:
            self.assertEqual(len(np.intersect1d(tr, va)), 0)
            self.assertEqual(len(tr) + len(va), len(self.y))
            counts.append(np.bincount(self.y[va], minlength=2))
            sizes.append(len(va))
        self.assertTrue(np.all(np.ptp(counts, axis=0) <= 1))
        self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_same_seed_same_folds(self):
        """Seed 42 reproduces the exact fold ordering and membership."""
        a = stratified_kfold(self.y, 3, 42)
        b = stratified_kfold(self.y, 3, 42)
        for (x1, x2), (y1, y2) in zip(a, b):
            np.testing.assert_array_equal(x1, y1)
            np.testing.assert_array_equal(x2, y2)

    def test_invalid_fold_inputs(self):
        """Reject too many folds, missing classes or non-integer labels."""
        for labels, folds in ((self.y, 10), (self.y, 1),
                              ([0, 0, 0], 2), ([0, 1.5, 0, 1], 2)):
            with self.subTest(labels=labels, folds=folds):
                with self.assertRaises(ValueError):
                    stratified_kfold(labels, folds)

    def test_preprocessing_is_fold_specific(self):
        """Verify that preprocessing receives disjoint raw fold rows."""
        frame = pd.DataFrame(self.X, index=np.arange(len(self.y)) + 100)
        seen = []
        def preprocess(tr, va):
            """Fit mean/standard deviation on training rows only for this test."""
            self.assertEqual(len(set(tr.index) & set(va.index)), 0)
            seen.append((set(tr.index), set(va.index)))
            mean, std = tr.mean(), tr.std(ddof=0).replace(0, 1)
            ztr, zva = (tr - mean) / std, (va - mean) / std
            np.testing.assert_allclose(ztr.mean(), 0, atol=1e-12)
            return ztr, zva
        results = tune_learning_rates(frame, self.y, "A", "binary", "gd",
                                      n_splits=2, max_epochs=1, prepare_fold=preprocess)
        self.assertEqual(len(seen), 2)
        for fold, (tr, va) in zip(results["folds"], seen):
            self.assertEqual(tr, {i + 100 for i in fold["train_indices"]})
            self.assertEqual(va, {i + 100 for i in fold["validation_indices"]})

    def test_default_grid_and_tuning_seeds(self):
        """The default grid is logarithmic and uses five non-final seeds."""
        self.assertGreaterEqual(len(DEFAULT_RATES), 6)
        np.testing.assert_allclose(np.diff(np.log(DEFAULT_RATES)),
                                   np.diff(np.log(DEFAULT_RATES))[0])
        self.assertGreaterEqual(len(DEFAULT_TUNING_SEEDS), 5)
        self.assertFalse(set(DEFAULT_TUNING_SEEDS) & set(range(1, 31)))

    def test_invalid_grid_and_repetitions(self):
        """Reject fewer than six rates, non-log grids, or reused final seeds."""
        for kwargs in ({"rates": [0.01, 0.1]}, {"rates": [1, 2, 3, 4, 5, 6]},
                       {"seeds": (1, 2, 3, 4, 5)}, {"seeds": (101, 102, 103)},
                       {"seeds": (101, 102, 103, 104, 104)}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    tune_learning_rates(self.X, self.y, "A", "binary", "gd", **kwargs)

    def test_no_bfgs_learning_rate(self):
        """BFGS is deliberately excluded from learning-rate tuning."""
        with self.assertRaises(ValueError):
            tune_learning_rates(self.X, self.y, "A", "binary", "bfgs")

    def test_all_runs_retained_and_reproducible(self):
        """Verify all 6*5*2 runs, the criterion and same-seed reproducibility."""
        results = [tune_learning_rates(self.X, self.y, "A", "binary", "adam",
                                       n_splits=2, max_epochs=2) for _ in range(2)]
        a, b = results
        self.assertEqual(len(a["runs"]), 60)
        self.assertEqual(len(a["summary"]), 6)
        self.assertEqual(a["best_learning_rate"], b["best_learning_rate"])
        for x, y in zip(a["runs"], b["runs"]):
            self.assertEqual(x["seed"], y["seed"])
            self.assertEqual(x["fold"], y["fold"])
            self.assertEqual(x["best_validation_ce"], y["best_validation_ce"])
            self.assertEqual(x["history"]["val_loss"], y["history"]["val_loss"])
            self.assertLessEqual(x["gradient_evaluations"], 2)
        self.assertEqual(a["best_median_validation_ce"],
                         min(x["median_validation_ce"] for x in a["summary"]))
        for summary in a["summary"]:
            expected = []
            for seed in DEFAULT_TUNING_SEEDS:
                runs = [r for r in a["runs"] if r["seed"] == seed
                        and r["learning_rate"] == summary["learning_rate"]]
                self.assertEqual(len(runs), 2)
                expected.append(np.average([r["best_validation_ce"] for r in runs],
                                           weights=[r["n_validation"] for r in runs]))
            self.assertAlmostEqual(summary["median_validation_ce"], np.median(expected))

    def test_failed_trials_penalized_and_pairing(self):
        """The best failed rate cannot win; initialization is paired across rates."""
        initial = {}
        def fake_trainer(theta, layers, Xtr, Ytr, Xva, Yva, task, opts):
            """Record initial weights and simulate failure of the smallest rate."""
            key = (opts["seed"], Xtr.tobytes())
            if key in initial:
                np.testing.assert_array_equal(theta, initial[key])
            else:
                initial[key] = theta.copy()
            fail = opts["learning_rate"] == DEFAULT_RATES[0]
            val = .001 if fail else .1
            return theta.copy(), {
                "best_val_loss": val, "failed": fail, "diverged": fail,
                "status": "numerical_failure" if fail else "budget_exhausted",
                "n_evals": 1.0, "elapsed_time": .001, "val_loss": [val],
            }
        with patch("src.tuning.train_gradient_descent", side_effect=fake_trainer):
            result = tune_learning_rates(self.X, self.y, "A", "binary", "gd",
                                         n_splits=2, max_epochs=1)
        self.assertEqual(result["summary"][0]["failed_runs"], 10)
        self.assertTrue(np.isinf(result["summary"][0]["median_validation_ce"]))
        self.assertEqual(result["best_learning_rate"], DEFAULT_RATES[1])
        self.assertEqual(len(initial), 10)

    def test_dataset_all_architectures_algorithms_multiclass(self):
        """Run all six tuning combinations for multiclass on shared folds."""
        y = np.arange(len(self.y)) % 3
        calls = []
        def transform(tr, va):
            """Identity transformation, tracking how often fold fitting occurs."""
            calls.append(1)
            return tr, va
        result = tune_dataset(self.X, y, "multiclass", n_splits=2, max_epochs=1,
                              prepare_fold=transform)
        self.assertEqual(set(result), {(a, m) for a in "ABC" for m in ("gd", "adam")})
        self.assertEqual(len(calls), 2)
        reference_folds = result[("A", "gd")]["folds"]
        for key, values in result.items():
            self.assertEqual(values["folds"], reference_folds)
            self.assertEqual(len(values["runs"]), 60)
            self.assertIn(values["best_learning_rate"], DEFAULT_RATES)
            self.assertTrue(np.isfinite(values["best_median_validation_ce"]))
            self.assertTrue(all(not r["failed"] for r in values["runs"]))


class OriginalDatasetTests(unittest.TestCase):
    """Confirm the included raw files exactly match the required UCI datasets."""

    data = Path(__file__).resolve().parents[1] / "data"

    def test_bank_original(self):
        """Bank small sample has the expected schema, target counts and checksum."""
        path = self.data / "bank.csv"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde")
        bank = pd.read_csv(path, sep=";")
        self.assertEqual(bank.shape, (4521, 17))
        self.assertEqual(bank.y.value_counts().to_dict(), {"no": 4000, "yes": 521})
        self.assertIn("duration", bank.columns)  # source preserved; not a model feature

    def test_ctg_original(self):
        """CTG original file has 21 transformed features and 2126 valid target labels."""
        path = self.data / "CTG.xls"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "d6aa62e82625e59f9d5b05bc8fc52af9ea67bdf2a23f1faca8511d5618fcb421")
        sheet = pd.read_excel(path, sheet_name="Data", header=1)
        valid = sheet[sheet["NSP"].isin([1, 2, 3])]
        self.assertEqual(len(valid), 2126)
        self.assertEqual(valid.NSP.value_counts().to_dict(), {1: 1655, 2: 295, 3: 176})
        features = valid.iloc[:, 10:31]
        self.assertEqual(features.shape, (2126, 21))
        self.assertNotIn("CLASS", features.columns)
        self.assertTrue(np.all(np.isfinite(features.to_numpy(dtype=float))))


if __name__ == "__main__":
    unittest.main(verbosity=2)
