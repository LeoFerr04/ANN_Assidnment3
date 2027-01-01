"""Integration tests for the resumable study; only artificial holdout rows are scored."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import data as D, tuning as T, experiments as E, network as N


def artificial_bundle():
    """Deterministic three-class data with the exact production data interfaces."""
    rng = np.random.default_rng(42)
    y = np.tile([0, 0, 0, 1, 2], 18)
    frame = pd.DataFrame(rng.random((len(y), 21)), columns=D.CTG_FEATURES)
    frame["Tendency"] = 0
    frame["LB"] += y * 0.3
    split = D.stratified_split(y)
    outer = split["train"]
    folds = [{"train": outer[a], "validation": outer[b]}
             for a, b in T.stratified_kfold(y[outer], 5, 42)]
    prepared = D.prepare_split(frame, y, split, "ctg")
    folded = [D.prepare_split(frame, y, f, "ctg") for f in folds]
    def worker(p):
        """Keep only training/validation data in worker context."""
        return {k: {"X": p[k]["X"], "y": p[k]["y"]} for k in ("train", "validation")} | {"weights": p["weights"]}
    return {"dataset": "ctg", "frame": frame, "y": y, "split": split, "folds": folds,
            "source_hash": "artificial-developer-test-only", "prepared": prepared,
            "worker_context": {"dataset": "ctg", "final": worker(prepared),
                               "folds": [worker(p) for p in folded]}}


def demo_rates():
    """Grid endpoints for development tests only."""
    return {(a, m): (1e-4 if m == "GD" else 1e-5)
            for a in "ABC" for m in ("GD", "Adam")}


class ExperimentTests(unittest.TestCase):
    """Check the protocol, saved records, resumption and plots."""

    def setUp(self):
        """Build a compact synthetic fixture."""
        self.bundle = artificial_bundle()
        self.plan = D.study_plan("ctg", budget=2, selected=demo_rates())
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)

    def tearDown(self):
        """Remove temporary test checkpoints and figures."""
        self.temp.cleanup()

    def test_schedule_counts(self):
        """Two datasets imply 1800 tuning + 540 final + 180 weighted runs."""
        for dataset in E.DATASETS:
            plan = D.study_plan(dataset)
            self.assertEqual([len(plan[k]) for k in ("tuning", "final", "imbalance")],
                             [900, 270, 90])
            self.assertEqual({j["budget"] for phase in plan.values() for j in phase}, {500})
            self.assertEqual({j["seed"] for j in plan["tuning"]}, set(range(31, 36)))
            self.assertEqual({j["seed"] for j in plan["final"]}, set(range(1, 31)))

    def test_paired_initialization_and_weights(self):
        """Paired GD, Adam, BFGS and weighted Adam start at the same parameters."""
        jobs = [j for j in self.plan["final"] + self.plan["imbalance"]
                if j["seed"] == 1 and j["architecture"] == "A"]
        records = [E.run_experiment_job(j, self.bundle["worker_context"])["record"] for j in jobs]
        self.assertEqual(len(records), 4)
        self.assertEqual(len({r["initial_sha256"] for r in records}), 1)
        for record in records:
            self.assertFalse(record["failed"])
            self.assertLessEqual(record["gradient_evaluations"], 2)
            hist = record["history"]
            self.assertEqual(len(hist["validation_macro_f1"]), len(hist["val_loss"]))
            self.assertAlmostEqual(record["validation_macro_f1"],
                                   hist["validation_macro_f1"][record["best_epoch"]])
            self.assertEqual(record["class_weights"] is not None, record["weighted"])

    def test_tuning_checkpoints_do_not_store_parameters(self):
        """Tuning keeps complete validation history, not final model or holdout."""
        job = self.plan["tuning"][0]
        output = E.run_experiment_job(job, self.bundle["worker_context"])
        self.assertIsNone(output["theta"])
        self.assertFalse(output["record"]["failed"])
        self.assertTrue(output["record"]["history"]["val_loss"])
        self.assertEqual(output["record"]["metrics"], {})
        self.assertIsNone(output["record"]["threshold"])

    def test_resume_and_checkpoint_integrity(self):
        """Previously saved runs are reused without retraining; corruption is rejected."""
        jobs = self.plan["final"][:2]
        outputs = E.run_experiment_stage(jobs, self.bundle["worker_context"], self.path)
        with patch.object(E, "run_experiment_job", side_effect=AssertionError("retrained")):
            again = E.run_experiment_stage(jobs, self.bundle["worker_context"], self.path)
        self.assertEqual(E._digest(outputs), E._digest(again))
        path = E._checkpoint_path(self.path, jobs[0])
        body = json.loads(path.read_text())
        body["payload"]["record"]["validation_ce"] = 12345
        path.write_text(json.dumps(body))
        with self.assertRaisesRegex(ValueError, "checksum"):
            E.run_experiment_stage(jobs, self.bundle["worker_context"], self.path)

    def test_manifest_and_lock(self):
        """A different budget cannot silently reuse checkpoints; writers are exclusive."""
        a = E.study_manifest(self.bundle, 2)
        b = E.study_manifest(self.bundle, 3)
        E._ensure_manifest(self.path, a)
        E._ensure_manifest(self.path, a)
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            E._ensure_manifest(self.path, b)
        with E._study_lock(self.path):
            with self.assertRaisesRegex(RuntimeError, "locked"):
                with E._study_lock(self.path):
                    pass
        self.assertFalse((self.path / ".running").exists())

    def test_expected_numerical_failure(self):
        """Explicit numerical failure is kept, not confused with a successful fit."""
        job = self.plan["final"][0]
        with patch("src.experiments.O.train_gradient_descent",
                   side_effect=FloatingPointError("artificial numerical problem")):
            out = E.run_experiment_job(job, self.bundle["worker_context"])
        self.assertTrue(out["record"]["failed"])
        self.assertTrue(out["record"]["diverged"])
        self.assertIsNone(out["theta"])

    def test_incomplete_or_unconfirmed_evaluation_refused(self):
        """No test can be opened until training has been completed and confirmed."""
        with patch.object(D, "prepare_test", side_effect=AssertionError("holdout opened")):
            with self.assertRaisesRegex(ValueError, "Confirm"):
                E.evaluate_study(self.bundle, self.path, 2)
            with self.assertRaisesRegex(ValueError, "No frozen complete"):
                E.evaluate_study(self.bundle, self.path, 2, decisions_fixed=True)

    def test_complete_reduced_lifecycle(self):
        """Train synthetic jobs, freeze, evaluate once, export plots, and reuse cache."""
        original = D.study_plan
        def reduced_plan(dataset, budget=500, selected=None):
            """Small, explicit test-only schedule; full production plan is unchanged."""
            p = original(dataset, budget, selected)
            p["tuning"] = [p["tuning"][0]]
            for phase in ("final", "imbalance"):
                p[phase] = [j for j in p[phase] if j["seed"] == 1]
            return p
        def demo_select(records):
            """Test-only deterministic rate selector; real selection is independently tested."""
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["phase"], "tuning")
            return demo_rates(), pd.DataFrame([{"test_only": True, "median_validation_ce": records[0]["validation_ce"]}])
        with patch.object(D, "study_plan", side_effect=reduced_plan), patch.object(D, "select_learning_rates", side_effect=demo_select):
            with patch.object(D, "prepare_test", side_effect=AssertionError("holdout opened during training")):
                frozen = E.train_study(self.bundle, self.path, budget=2, workers=1)
            self.assertEqual(len(frozen["representatives"]), 3)
            self.assertEqual(len(frozen["training_checksums"]), 12)
            with patch.object(D, "prepare_test", wraps=D.prepare_test) as spy:
                out = E.evaluate_study(self.bundle, self.path, budget=2, decisions_fixed=True)
                again = E.evaluate_study(self.bundle, self.path, budget=2, decisions_fixed=True)
                self.assertEqual(spy.call_count, 1)
            self.assertEqual(E._digest(out), E._digest(again))
            collected = E.collect_study_outputs(self.bundle, self.path, budget=2)
            self.assertEqual(len(collected["tuning_runs"]), 1)
            self.assertEqual(E._digest(collected["evaluation"]), E._digest(out))
            self.assertGreater(collected["recorded_training_wall_seconds"], 0)
            self.assertEqual(len(out["runs"]), 12)
            self.assertTrue(all(r["metrics"] for r in out["runs"] if not r["failed"]))
            self.assertEqual(len(out["test_y"]), len(self.bundle["split"]["test"]))
            self.assertLess(out["max_metric_difference"], 1e-10)
            E.export_study_figures(out, self.path / "figures")
            self.assertGreaterEqual(len(list((self.path / "figures").glob("*.png"))), 7)
            self.assertTrue((self.path / "figures" / "imbalance.csv").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
