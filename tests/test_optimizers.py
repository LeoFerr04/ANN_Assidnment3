"""Reproducible optimizer tests, independent of the real datasets."""
import unittest

import numpy as np

from src.network import architecture_layers, init_params, loss, loss_grad
from src.optimizers import (
    bfgs_line_search, train_adam, train_bfgs, train_gradient_descent,
)

TRAINERS = (train_gradient_descent, train_adam, train_bfgs)


class OptimizerTests(unittest.TestCase):
    """Check individual updates, budgets, reproducibility and convergence."""

    def setUp(self):
        """Generate deterministic separable binary data and a validation set."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(51, 4))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        self.Xtr, self.Ytr = X[:37], y[:37]
        self.Xva, self.Yva = X[37:], y[37:]
        self.layers = architecture_layers(4, "A", "binary")
        self.theta = init_params(self.layers, 42)

    def run_train(self, trainer, opts, task="binary", ytr=None, yva=None, layers=None, theta=None):
        """Run an optimizer on the fixture, with optional class/task overrides."""
        return trainer(self.theta if theta is None else theta,
                       self.layers if layers is None else layers,
                       self.Xtr, self.Ytr if ytr is None else ytr,
                       self.Xva, self.Yva if yva is None else yva,
                       task, opts)

    def test_exact_gd_update(self):
        """A single full-sized mini-batch must equal theta - learning_rate*g."""
        lr = 0.1
        _, g = loss_grad(self.theta, self.layers, self.Xtr, self.Ytr, "binary")
        expected = self.theta - lr * g
        _, h = self.run_train(train_gradient_descent,
                              {"learning_rate": lr, "batch_size": 37, "max_epochs": 1})
        self.assertAlmostEqual(h["train_loss"][-1], loss(expected, self.layers, self.Xtr, self.Ytr, "binary"))
        self.assertAlmostEqual(h["val_loss"][-1], loss(expected, self.layers, self.Xva, self.Yva, "binary"))
        self.assertEqual(h["n_evals"], 1)

    def test_exact_adam_update(self):
        """The bias-corrected first Adam step has the analytical closed form."""
        lr = 0.01
        _, g = loss_grad(self.theta, self.layers, self.Xtr, self.Ytr, "binary")
        expected = self.theta - lr * g / (np.abs(g) + 1e-8)
        _, h = self.run_train(train_adam,
                              {"learning_rate": lr, "batch_size": 37, "max_epochs": 1})
        self.assertAlmostEqual(h["train_loss"][-1], loss(expected, self.layers, self.Xtr, self.Ytr, "binary"))
        self.assertAlmostEqual(h["val_loss"][-1], loss(expected, self.layers, self.Xva, self.Yva, "binary"))

    def test_armijo_backtracking_budget(self):
        """Reject a deliberately oversized step and count rejected evaluations."""
        def quadratic(t):
            """Scalar quadratic with exact analytical gradient."""
            return float(5 * t @ t), 10 * t
        t = np.array([1.0])
        f, g = quadratic(t)
        a, ft, gt, used, ok = bfgs_line_search(quadratic, t, f, g, -g, 10)
        self.assertTrue(ok)
        self.assertEqual(used, 4)
        self.assertAlmostEqual(a, 0.125)
        self.assertLess(ft, f)
        np.testing.assert_allclose(gt, quadratic(t - a * g)[1])
        a, ft, gt, used, ok = bfgs_line_search(quadratic, t, f, g, -g, 2)
        self.assertFalse(ok)
        self.assertEqual(used, 2)
        self.assertEqual(a, 0)
        self.assertEqual(ft, f)

    def test_bfgs_matches_first_armijo_step(self):
        """The first BFGS direction equals negative full-batch gradient."""
        f, g = loss_grad(self.theta, self.layers, self.Xtr, self.Ytr, "binary")
        def obj(t):
            """Full-batch network objective for the fixture."""
            return loss_grad(t, self.layers, self.Xtr, self.Ytr, "binary")
        alpha, ft, _, used, ok = bfgs_line_search(obj, self.theta, f, g, -g, 20)
        self.assertTrue(ok)
        expected = self.theta - alpha * g
        _, h = self.run_train(train_bfgs, {"max_epochs": 21, "max_iter": 1})
        self.assertEqual(h["n_evals"], 1 + used)
        self.assertAlmostEqual(h["train_loss"][-1], ft)
        self.assertAlmostEqual(h["val_loss"][-1], loss(expected, self.layers, self.Xva, self.Yva, "binary"))

    def test_budget_and_partial_batches(self):
        """All samples count once per epoch, including the final short batch."""
        original = self.theta.copy()
        for trainer in TRAINERS:
            with self.subTest(trainer=trainer.__name__):
                best, h = self.run_train(trainer, {"max_epochs": 5, "batch_size": 32})
                self.assertLessEqual(h["n_evals"], 5)
                self.assertEqual(h["epoch_equivalents"][-1], h["n_evals"])
                np.testing.assert_array_equal(self.theta, original)
                self.assertFalse(np.shares_memory(best, self.theta))
                if trainer is not train_bfgs:
                    self.assertEqual(h["gradient_calls"], 10)
                    self.assertEqual(h["n_evals"], 5)
                else:
                    self.assertEqual(h["gradient_calls"], h["n_evals"])
                self.assertEqual(len(h["epoch_equivalents"]), len(h["train_loss"]))
                self.assertEqual(len(h["epoch_equivalents"]), len(h["elapsed_seconds"]))
                self.assertAlmostEqual(h["best_val_loss"], min(h["val_loss"]))
                self.assertAlmostEqual(loss(best, self.layers, self.Xva, self.Yva, "binary"), h["best_val_loss"])

    def test_initial_model_selected_if_validation_worsens(self):
        """Do not return the last model when the initial validation loss is lower."""
        X = np.zeros((4, 1))
        layers = (1, 1, 1)
        theta = np.zeros(4)
        for trainer in TRAINERS:
            with self.subTest(trainer=trainer.__name__):
                best, h = trainer(theta, layers, X, np.ones(4, dtype=int),
                                  X, np.zeros(4, dtype=int), "binary",
                                  {"max_epochs": 5, "learning_rate": .1})
                np.testing.assert_array_equal(best, theta)
                self.assertEqual(h["best_epoch_equivalent"], 0)

    def test_reproducibility_and_training_improvement(self):
        """Fixed seeds reproduce runs; each trainer learns the synthetic signal."""
        for trainer in TRAINERS:
            with self.subTest(trainer=trainer.__name__):
                opts = {"max_epochs": 30, "learning_rate": .05, "seed": 42}
                a, ha = self.run_train(trainer, opts)
                b, hb = self.run_train(trainer, opts)
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(ha["train_loss"], hb["train_loss"])
                np.testing.assert_array_equal(ha["val_loss"], hb["val_loss"])
                self.assertLess(ha["train_loss"][-1], ha["train_loss"][0])
                self.assertLess(ha["best_val_loss"], ha["val_loss"][0])
                self.assertFalse(ha["failed"])

    def test_weighted_all_architectures_and_tasks(self):
        """Smoke-test all 18 combinations, with fixed training-only weights."""
        for task, k in (("binary", 2), ("multiclass", 3)):
            ytr = np.arange(len(self.Xtr)) % k
            ytr[-10:] = 0
            yva = np.arange(len(self.Xva)) % k
            weights = len(ytr) / (k * np.bincount(ytr, minlength=k))
            for arch in ("A", "B", "C"):
                layers = architecture_layers(4, arch, task)
                theta = init_params(layers, 42)
                expected_loss = loss(theta, layers, self.Xtr, ytr, task, weights)
                for trainer in TRAINERS:
                    with self.subTest(task=task, arch=arch, trainer=trainer.__name__):
                        best, h = self.run_train(trainer, {
                            "max_epochs": 3, "learning_rate": .02,
                            "class_weights": weights,
                        }, task, ytr, yva, layers, theta)
                        self.assertAlmostEqual(h["train_loss"][0], expected_loss)
                        self.assertTrue(np.all(np.isfinite(h["train_loss"])))
                        self.assertTrue(np.all(np.isfinite(best)))
                        self.assertAlmostEqual(loss(best, layers, self.Xva, yva, task),
                                               h["best_val_loss"])
                        self.assertLessEqual(h["n_evals"], 3)

    def test_bfgs_budget_one(self):
        """The initial gradient consumes the entire one-evaluation budget."""
        best, h = self.run_train(train_bfgs, {"max_epochs": 1})
        np.testing.assert_array_equal(best, self.theta)
        self.assertEqual(h["n_evals"], 1)
        self.assertEqual(h["iterations"], 0)

    def test_bfgs_early_gradient_stop(self):
        """A stationary model finishes without exceeding the budget."""
        theta = np.zeros(4)
        X = np.zeros((2, 1))
        y = np.array([0, 1])
        best, h = train_bfgs(theta, (1, 1, 1), X, y, X, y, "binary",
                             {"max_epochs": 10})
        self.assertEqual(h["status"], "gradient_tolerance")
        self.assertEqual(h["n_evals"], 1)
        np.testing.assert_array_equal(best, theta)

    def test_invalid_options(self):
        """Reject invalid budgets and learning rates instead of silently training."""
        for trainer in TRAINERS:
            with self.subTest(trainer=trainer.__name__):
                with self.assertRaises(ValueError):
                    self.run_train(trainer, {"max_epochs": 0})
        with self.assertRaises(ValueError):
            self.run_train(train_adam, {"learning_rate": -1})
        with self.assertRaises(ValueError):
            self.run_train(train_bfgs, {"rho": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
