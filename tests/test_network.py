"""Development tests for the first neural-network commit (no real data needed)."""

import unittest

import numpy as np

from src.network import (
    architecture_layers, count_params, forward, forward_logits,
    gradient_check, init_params, loss, loss_grad, pack_params,
    predict_proba, sigmoid, softmax, unpack_params, verify_network_gradients,
)


class NetworkTests(unittest.TestCase):
    """Check architectures, initialization, classification, and backpropagation."""

    def setUp(self):
        """Create reproducible small inputs."""
        self.X = np.random.default_rng(42).normal(size=(9, 21))

    def test_architecture_widths_and_parameter_counts(self):
        """Check the three configurations against Section 3."""
        for task, k, counts in (
            ("binary", 1, (231, 2301, 1221)),
            ("multiclass", 3, (253, 2503, 1243)),
        ):
            for arch, hidden, expected in zip(
                ("A", "B", "C"), ((10,), (100,), (10,)*10), counts
            ):
                with self.subTest(task=task, architecture=arch):
                    layers = architecture_layers(21, arch, task)
                    self.assertEqual(layers, (21, *hidden, k))
                    self.assertEqual(count_params(layers), expected)

    def test_initialization_and_roundtrip(self):
        """Verify Xavier bounds, zero biases, dtype, deterministic initialization."""
        for arch in ("A", "B", "C"):
            layers = architecture_layers(21, arch, "multiclass")
            theta = init_params(layers, 42)
            np.testing.assert_array_equal(theta, init_params(layers, 42))
            self.assertFalse(np.array_equal(theta, init_params(layers, 43)))
            self.assertEqual(theta.dtype, np.float64)
            blocks = unpack_params(theta, layers)
            np.testing.assert_array_equal(pack_params(blocks), theta)
            for i, (W, b) in enumerate(blocks):
                self.assertEqual(W.shape, (layers[i+1], layers[i]))
                self.assertEqual(b.shape, (layers[i+1],))
                self.assertTrue(np.all(b == 0))
                limit = np.sqrt(6.0 / (layers[i] + layers[i+1]))
                self.assertTrue(np.all(np.abs(W) <= limit))

    def test_matlab_parameter_order(self):
        """Confirm column-major weight order inherited from the Octave library."""
        W = np.array([[1., 2.], [3., 4.]])
        b = np.array([5., 6.])
        np.testing.assert_array_equal(
            pack_params([(W, b)]), [1., 3., 2., 4., 5., 6.]
        )

    def test_probability_shapes(self):
        """Check finite probabilities and row normalization in all architectures."""
        for task in ("binary", "multiclass"):
            for arch in ("A", "B", "C"):
                layers = architecture_layers(21, arch, task)
                theta = init_params(layers)
                p = predict_proba(theta, layers, self.X, task)
                self.assertTrue(np.all(np.isfinite(p)))
                self.assertTrue(np.all((p >= 0) & (p <= 1)))
                self.assertEqual(p.shape, (9,) if task == "binary" else (9, 3))
                np.testing.assert_array_equal(p, forward(theta, layers, self.X, task))
                if task == "multiclass":
                    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-14)

    def test_forward_known_values(self):
        """Verify a small network independently with known weights and biases."""
        layers = (2, 2, 1)
        theta = pack_params([
            (np.array([[1., -2.], [0.5, 1.]]), np.array([.2, -.3])),
            (np.array([[2., -1.]]), np.array([.4])),
        ])
        x = np.array([[1., 2.], [-1., .5]])
        expected = 2*np.tanh(x[:, 0]-2*x[:, 1]+.2) - np.tanh(.5*x[:, 0]+x[:, 1]-.3)+.4
        np.testing.assert_allclose(forward_logits(theta, layers, x)[:, 0], expected)
        np.testing.assert_allclose(forward(theta, layers, x, "binary"), sigmoid(expected))

    def test_binary_stability(self):
        """Extreme logits must not overflow or clip the loss."""
        x = np.zeros((2, 1))
        layers = (1, 1, 1)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            np.testing.assert_array_equal(sigmoid([-1000., 0., 1000.]), [0., .5, 1.])
            for output_bias in (-1000., 1000.):
                theta = np.array([0., 0., 0., output_bias])
                value, grad = loss_grad(theta, layers, x, np.array([0, 1]), "binary")
                self.assertAlmostEqual(value, 500.0)
                self.assertTrue(np.all(np.isfinite(grad)))
                self.assertAlmostEqual(grad[-1], -0.5 if output_bias < 0 else 0.5)

    def test_multiclass_stability(self):
        """Softmax and cross-entropy remain stable with extreme logit offsets."""
        x = np.zeros((3, 1))
        y = np.array([0, 1, 2])
        layers = (1, 1, 3)
        theta = np.array([0., 0., 0., 0., 0., 1000., 0., -1000.])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            probs = softmax(np.array([[1000., 0., -1000.], [1e15, 1e15, 1e15]]))
            np.testing.assert_allclose(probs, [[1., 0., 0.], [1/3]*3])
            value, grad = loss_grad(theta, layers, x, y, "multiclass")
            self.assertAlmostEqual(value, 1000.0)
            np.testing.assert_allclose(grad[-3:], [2/3, -1/3, -1/3])

    def test_uniform_probabilities(self):
        """Zero logits imply log(2) or log(3) mean cross-entropy."""
        for task, k, expected in (("binary", 2, np.log(2)), ("multiclass", 3, np.log(3))):
            layers = architecture_layers(21, "A", task)
            theta = np.zeros(count_params(layers))
            y = np.arange(9) % k
            self.assertAlmostEqual(loss(theta, layers, self.X, y, task), expected)
            value, grad = loss_grad(theta, layers, self.X, y, task)
            self.assertAlmostEqual(value, expected)
            self.assertEqual(grad.shape, theta.shape)

    def test_weighted_loss_and_batch_scaling(self):
        """Class weighting uses a mean over observations, not sum of weights."""
        layers = architecture_layers(21, "A", "binary")
        theta = init_params(layers)
        y = np.arange(9) % 2
        w = np.array([0.6, 2.0])
        logits = forward_logits(theta, layers, self.X)[:, 0]
        expected = np.mean(w[y] * np.logaddexp(0., (1 - 2*y) * logits))
        value, gradient = loss_grad(theta, layers, self.X, y, "binary", w)
        self.assertAlmostEqual(value, expected)
        self.assertAlmostEqual(value, loss(theta, layers, self.X, y, "binary", w))
        reference, grad_reference = loss_grad(theta, layers, self.X, y, "binary")
        value_ones, grad_ones = loss_grad(theta, layers, self.X, y, "binary", np.ones(2))
        self.assertEqual(reference, value_ones)
        np.testing.assert_array_equal(grad_reference, grad_ones)
        self.assertTrue(np.all(np.isfinite(gradient)))

    def test_gradients_all_architectures(self):
        """Test all parameters for unweighted and weighted objectives (12 checks)."""
        for weighted in (False, True):
            for result in verify_network_gradients(class_weighted=weighted):
                with self.subTest(task=result["task"], architecture=result["architecture"],
                                  weighted=weighted):
                    print(
                        f'\n{result["task"]:10s} {result["architecture"]} '
                        f'weighted={str(weighted):5s} n={result["n_parameters"]:4d} '
                        f'max_rel={result["max_relative_error"]:.3e} '
                        f'max_abs={result["max_absolute_error"]:.3e} '
                        f'l2_rel={result["l2_relative_error"]:.3e}'
                    )
                    # Absolute / L2 bounds are robust for near-zero derivatives.
                    self.assertLess(result["max_absolute_error"], 1e-7)
                    self.assertLess(result["l2_relative_error"], 1e-6)
                    self.assertLess(result["max_relative_error"], 1e-2)

    def test_no_parameter_mutation(self):
        """The network and finite difference checker preserve the input vector."""
        layers = (3, 2, 1)
        theta = init_params(layers)
        original = theta.copy()
        X = self.X[:, :3]
        y = np.arange(9) % 2
        gradient_check(theta, layers, X, y, "binary")
        np.testing.assert_array_equal(theta, original)

    def test_invalid_inputs(self):
        """Reject incompatible shapes, target IDs and invalid class weights."""
        layers = (21, 10, 3)
        theta = init_params(layers)
        y = np.arange(9) % 3
        with self.assertRaises(ValueError):
            forward(theta, layers, self.X, "binary")
        with self.assertRaises(ValueError):
            forward(theta[:-1], layers, self.X, "multiclass")
        with self.assertRaises(ValueError):
            forward(theta, layers, self.X[:, :-1], "multiclass")
        with self.assertRaises(ValueError):
            loss(theta, layers, self.X, y+1, "multiclass")
        with self.assertRaises(ValueError):
            loss(theta, layers, self.X, y, "multiclass", [1., 0., 1.])


if __name__ == "__main__":
    unittest.main(verbosity=2)
