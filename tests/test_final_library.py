"""Final standalone library, old checkpoint compatibility and output archive tests."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import ann_lib as L
from src import experiments as E, data as D
from test_experiments import artificial_bundle, demo_rates


class FinalLibraryTests(unittest.TestCase):
    """Check that the two-file submission remains faithful to development code."""

    def test_structure_and_module_hash(self):
        """One standalone library: no src imports, duplicate definitions, or undocumented functions."""
        p = Path("ann_lib.py")
        tree = ast.parse(p.read_text(encoding="utf-8"))
        self.assertTrue(all(isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef))
                            for n in tree.body[1:]))
        self.assertFalse(any(isinstance(n, ast.ImportFrom) and n.level for n in tree.body))
        names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(ast.get_docstring(n) for n in tree.body if isinstance(n, ast.FunctionDef)))
        self.assertEqual(L._code_hash(), E._code_hash())

    def test_real_partitions_identical(self):
        """Consolidated preprocessing matches Commit 04 exactly on both original datasets."""
        for dataset in L.DATASETS:
            a = E.prepare_experiment_data(dataset)
            b = L.prepare_experiment_data(dataset)
            self.assertEqual(E.study_manifest(a, 500), L.study_manifest(b, 500))
            for subset in ("train", "validation"):
                np.testing.assert_array_equal(a["prepared"][subset]["X"], b["prepared"][subset]["X"])
                np.testing.assert_array_equal(a["prepared"][subset]["y"], b["prepared"][subset]["y"])
            self.assertEqual(L._digest(a["folds"]), L._digest(b["folds"]))

    def test_old_checkpoints_resume(self):
        """Resume saved Commit 04 fits without retraining or modifying their records."""
        bundle = artificial_bundle()
        jobs = D.study_plan("ctg", budget=2, selected=demo_rates())["final"][:2]
        with tempfile.TemporaryDirectory() as tmp:
            expected = E.run_experiment_stage(jobs, bundle["worker_context"], tmp)
            with patch.object(L, "run_experiment_job", side_effect=AssertionError("unexpected retraining")):
                new = L.run_experiment_stage(jobs, bundle["worker_context"], tmp)
            self.assertEqual(L._digest(new), E._digest(expected))

    def test_paired_consolidated_optimizer_equivalence(self):
        """The consolidated training job returns the same learned values and histories."""
        bundle = artificial_bundle()
        jobs = [j for j in D.study_plan("ctg", 2, demo_rates())["final"] if j["seed"] == 1]
        for job in jobs:
            a = E.run_experiment_job(job, bundle["worker_context"])
            b = L.run_experiment_job(job, bundle["worker_context"])
            self.assertEqual(a["record"]["failed"], b["record"]["failed"])
            self.assertEqual(a["record"]["initial_sha256"], b["record"]["initial_sha256"])
            np.testing.assert_array_equal(a["theta"], b["theta"])
            self.assertEqual(a["record"]["history"]["val_loss"], b["record"]["history"]["val_loss"])

    def test_notebook_cell_contract(self):
        """Notebook contains only library calls and import, with explicit archive and timing cells."""
        n = json.loads(Path("main_assignment3.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(n["nbformat"], 4)
        code = "\n".join("".join(c["source"]) for c in n["cells"] if c["cell_type"] == "code")
        self.assertIn("import ann_lib as L", code)
        self.assertIn("L.notebook_train", code)
        self.assertIn("L.notebook_evaluate", code)
        self.assertIn('L.notebook_archive(results["bank"])', code)
        self.assertIn('L.notebook_archive(results["ctg"])', code)
        self.assertIn("L.notebook_runtime", code)
        self.assertNotIn("from src", code)
        ast.parse(code)

    def test_lossless_archive_and_tamper_detection(self):
        """Every stored record and history is recoverable from notebook output JSON."""
        records = [{"seed": i, "history": {"loss": [0.8, 0.6, 0.4]}, "failed": False}
                   for i in range(1, 31)]
        chunks = L._archive_parts("bank", "final", records, chunk_chars=20)
        payload = {"cells": [{"outputs": [{"data": {"application/json": c}} for c in chunks]}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "archive.ipynb"
            p.write_text(json.dumps(payload))
            self.assertEqual(L.read_notebook_archive(p, "bank", "final"), records)
            chunks[0]["data"] = "?" + chunks[0]["data"][1:]
            p.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "checksum"):
                L.read_notebook_archive(p, "bank", "final")

    def test_complete_reduced_workflow(self):
        """End-to-end consolidated lifecycle: artificial holdout, all plot helpers, archive."""
        bundle = artificial_bundle()
        old_plan = L.study_plan
        def reduced_plan(dataset, budget=500, selected=None):
            """Small synthetic protocol for the test only."""
            p = old_plan(dataset, budget, selected)
            p["tuning"] = [p["tuning"][0]]
            for phase in ("final", "imbalance"):
                p[phase] = [j for j in p[phase] if j["seed"] == 1]
            return p
        def select(records):
            """Fixed test-only rates, never used for official experiments."""
            return demo_rates(), pd.DataFrame([{"test_only": True, "validation_ce": records[0]["validation_ce"]}])
        with tempfile.TemporaryDirectory() as tmp, patch.object(L, "study_plan", side_effect=reduced_plan), patch.object(L, "select_learning_rates", side_effect=select):
            with patch.object(L, "prepare_test", side_effect=AssertionError("test used in training")):
                L.train_study(bundle, tmp, 2, 1)
            with patch.object(L, "prepare_test", wraps=L.prepare_test) as spy:
                out = L.evaluate_study(bundle, tmp, 2, decisions_fixed=True)
                again = L.evaluate_study(bundle, tmp, 2, decisions_fixed=True)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(L._digest(out), L._digest(again))
            result = L.collect_study_outputs(bundle, tmp, 2)
            self.assertEqual(len(result["evaluation"]["runs"]), 12)
            self.assertEqual(len(result["tuning_runs"]), 1)
            with patch.object(L, "_notebook_display"), patch.object(L, "_notebook_figure", side_effect=L.plt.close) as fig:
                L.notebook_results(result)
                L.notebook_discussion(result)
                self.assertGreaterEqual(fig.call_count, 10)
            with patch("IPython.display.display") as display:
                L.notebook_archive(result)
                outputs = [{"data": call.args[0]} for call in display.call_args_list]
            path = Path(tmp) / "test_archive.ipynb"
            path.write_text(json.dumps({"cells": [{"outputs": outputs}]}))
            self.assertEqual(len(L.read_notebook_archive(path, "ctg", "final")), 9)
            self.assertEqual(len(L.read_notebook_archive(path, "ctg", "imbalance")), 3)
            self.assertEqual(len(L.read_notebook_archive(path, "ctg", "tuning")), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
