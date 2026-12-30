"""Feed-forward classification networks for ANN Assignment 3.

Converted from the Assignment 2 Octave MLP: all layers use the same
W (fan_out, fan_in), b layout and hidden tanh activation. The linear
output and MSE are replaced by logits and classification cross-entropy.
All arrays use float64. Observations are rows of X.
"""

import numpy as np


def _validate_layers(layers):
    """Return layer widths as integers; reject invalid architectures."""
    sizes = np.asarray(layers)
    if (sizes.ndim != 1 or sizes.size < 3
            or sizes.dtype.kind not in "iuf"
            or not np.all(np.isfinite(sizes))
            or np.any(sizes < 1)
            or np.any(sizes != np.floor(sizes))):
        raise ValueError("layers must contain input, hidden and output widths")
    return tuple(int(size) for size in sizes)


def _class_count(layers, task):
    """Validate output width and return the number of target classes."""
    if task == "binary" and layers[-1] == 1:
        return 2
    if task == "multiclass" and layers[-1] >= 2:
        return layers[-1]
    raise ValueError("binary requires 1 output; multiclass requires >= 2")


def architecture_layers(n_inputs, architecture, task):
    """Return widths for A (10), B (100), or C (10 hidden layers of 10).

    The binary task has one output; the CTG multiclass task has three.
    """
    hidden = {"A": (10,), "B": (100,), "C": (10,) * 10}
    if architecture not in hidden:
        raise ValueError("architecture must be A, B or C")
    if task not in ("binary", "multiclass"):
        raise ValueError("task must be binary or multiclass")
    output = 1 if task == "binary" else 3
    return _validate_layers((n_inputs, *hidden[architecture], output))


def count_params(layers):
    """Return the number of trainable weights and biases."""
    layers = _validate_layers(layers)
    return sum((n_in + 1) * n_out
               for n_in, n_out in zip(layers[:-1], layers[1:]))


def pack_params(blocks):
    """Flatten [(W1,b1), ...] into one independent float64 vector.

    Weight matrices are flattened in column-major order, matching MATLAB.
    W has shape (fan_out, fan_in) and b has shape (fan_out,).
    """
    return np.concatenate([
        np.concatenate((np.asarray(W, dtype=np.float64).ravel(order="F"),
                        np.asarray(b, dtype=np.float64).ravel()))
        for W, b in blocks
    ])


def unpack_params(theta, layers):
    """Return [(W,b), ...] views of theta in the documented parameter order."""
    layers = _validate_layers(layers)
    theta = np.asarray(theta, dtype=np.float64)
    expected = count_params(layers)
    if theta.ndim != 1 or theta.size != expected:
        raise ValueError(f"theta must have shape ({expected},)")
    if not np.all(np.isfinite(theta)):
        raise ValueError("theta must contain finite values")
    blocks = []
    pos = 0
    for n_in, n_out in zip(layers[:-1], layers[1:]):
        n_weights = n_in * n_out
        W = theta[pos:pos+n_weights].reshape((n_out, n_in), order="F")
        pos += n_weights
        b = theta[pos:pos+n_out]
        pos += n_out
        blocks.append((W, b))
    return blocks


def init_params(layers, seed=42):
    """Initialize weights with Glorot uniform, biases with zeros."""
    layers = _validate_layers(layers)
    rng = np.random.default_rng(seed)
    blocks = []
    for n_in, n_out in zip(layers[:-1], layers[1:]):
        limit = np.sqrt(6.0 / (n_in + n_out))
        W = rng.uniform(-limit, limit, size=(n_out, n_in))
        b = np.zeros(n_out, dtype=np.float64)
        blocks.append((W, b))
    return pack_params(blocks)


def sigmoid(z):
    """Compute the sigmoid without overflow for large positive/negative logits."""
    z = np.asarray(z, dtype=np.float64)
    t = np.exp(-np.abs(z))
    return np.where(z >= 0.0, 1.0 / (1.0 + t), t / (1.0 + t))


def softmax(z):
    """Compute row-wise softmax for a 2-D matrix of logits."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] < 2:
        raise ValueError("softmax expects shape (n_samples, n_classes)")
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / exp_shifted.sum(axis=1, keepdims=True)


def _forward_cache(theta, layers, X):
    """Return output logits, the input/hidden activations, and parameters."""
    layers = _validate_layers(layers)
    X = np.asarray(X, dtype=np.float64)
    if (X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != layers[0]
            or not np.all(np.isfinite(X))):
        raise ValueError("X must contain finite rows matching input width")
    blocks = unpack_params(theta, layers)
    activations = [X]
    for W, b in blocks[:-1]:
        activations.append(np.tanh(activations[-1] @ W.T + b))
    W, b = blocks[-1]
    logits = activations[-1] @ W.T + b
    if not np.all(np.isfinite(logits)):
        raise FloatingPointError("network produced non-finite logits")
    return logits, activations, blocks


def forward_logits(theta, layers, X):
    """Compute raw output logits with shape (n_samples, output_width)."""
    return _forward_cache(theta, layers, X)[0]


def forward(theta, layers, X, task):
    """Compute class probabilities: (n,) binary or (n,K) multiclass."""
    layers = _validate_layers(layers)
    _class_count(layers, task)
    z = forward_logits(theta, layers, X)
    return sigmoid(z[:, 0]) if task == "binary" else softmax(z)


def predict_proba(theta, layers, X, task):
    """Return positive-class probabilities or a matrix of class probabilities."""
    return forward(theta, layers, X, task)


def _targets_and_weights(Y, n_samples, n_classes, class_weights):
    """Validate zero-based class IDs and get fixed per-observation weights."""
    y = np.asarray(Y)
    # A single-column vector is also accepted; one-hot arrays are not.
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if (y.ndim != 1 or y.size != n_samples
            or y.dtype.kind not in "biuf"
            or not np.all(np.isfinite(y))
            or np.any(y != np.floor(y))
            or np.any(y < 0) or np.any(y >= n_classes)):
        raise ValueError("Y must contain one zero-based class ID per row")
    y = y.astype(np.int64)
    if class_weights is None:
        return y, None
    weights = np.asarray(class_weights, dtype=np.float64)
    if (weights.shape != (n_classes,)
            or not np.all(np.isfinite(weights)) or np.any(weights <= 0)):
        raise ValueError("class_weights must be positive, one per class")
    return y, weights[y]


def _cross_entropy_logits(logits, y, task, with_delta):
    """Return per-row cross-entropy and optionally its logit derivatives."""
    if task == "binary":
        # log(1 + exp(z)) for y=0; log(1 + exp(-z)) for y=1.
        # Avoid subtracting nearly equal large numbers.
        signed = (1.0 - 2.0 * y) * logits[:, 0]
        losses = np.logaddexp(0.0, signed)
        if not with_delta:
            return losses, None
        delta = ((1.0 - 2.0 * y) * sigmoid(signed)).reshape(-1, 1)
        return losses, delta

    # logsumexp(z) - z_y, calculated after shifting by the row maximum.
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    norm = exps.sum(axis=1, keepdims=True)
    rows = np.arange(y.size)
    losses = np.log(norm[:, 0]) - shifted[rows, y]
    if not with_delta:
        return losses, None
    delta = exps / norm
    delta[rows, y] -= 1.0
    return losses, delta


def loss(theta, layers, X, Y, task, class_weights=None):
    """Return mean cross-entropy computed directly from the logits.

    When weights are provided, the objective is mean(w[y] * CE).
    Weights must be derived externally from the training set only; do not
    recompute them within mini-batches or normalize by batch weight sum.
    """
    layers = _validate_layers(layers)
    n_classes = _class_count(layers, task)
    logits = forward_logits(theta, layers, X)
    y, weights = _targets_and_weights(Y, logits.shape[0], n_classes,
                                      class_weights)
    losses, _ = _cross_entropy_logits(logits, y, task, False)
    return float(np.mean(losses if weights is None else weights * losses))


def loss_grad(theta, layers, X, Y, task, class_weights=None):
    """Return (scalar loss, flat analytical gradient) using backpropagation.

    X: float64 array (n_samples, n_features); Y: 0-based class labels (n,).
    theta and gradient use identical parameter ordering. Class weights
    are optional fixed positive weights with shape (2,) or (K,).
    """
    layers = _validate_layers(layers)
    n_classes = _class_count(layers, task)
    logits, activations, blocks = _forward_cache(theta, layers, X)
    n = logits.shape[0]
    y, weights = _targets_and_weights(Y, n, n_classes, class_weights)
    losses, delta = _cross_entropy_logits(logits, y, task, True)
    if weights is not None:
        losses = weights * losses
        delta = delta * weights[:, None]
    objective = float(np.mean(losses))
    delta /= n

    gradients = []
    for i in range(len(blocks) - 1, -1, -1):
        W, _ = blocks[i]
        a_prev = activations[i]
        dW = delta.T @ a_prev
        db = delta.sum(axis=0)
        gradients.append((dW, db))
        if i > 0:
            delta = (delta @ W) * (1.0 - a_prev**2)
    return objective, pack_params(gradients[::-1])


def gradient_check(theta, layers, X, Y, task, class_weights=None,
                   epsilon=1e-5, relative_floor=1e-8):
    """Check every weight/bias using central finite differences.

    Reports maximum absolute and componentwise relative error:
      abs(g_analytic - g_numeric) /
      max(relative_floor, abs(g_analytic) + abs(g_numeric)).
    Also returns a global L2 relative error and index of the worst
    relative error. Near-zero gradients can inflate componentwise error;
    inspect both absolute and relative measures.
    """
    epsilon = float(epsilon)
    relative_floor = float(relative_floor)
    if (not np.isfinite(epsilon) or epsilon <= 0 or
            not np.isfinite(relative_floor) or relative_floor <= 0):
        raise ValueError("epsilon and relative_floor must be positive")
    theta = np.asarray(theta, dtype=np.float64)
    objective, analytical = loss_grad(theta, layers, X, Y, task, class_weights)
    numerical = np.empty_like(analytical)
    work = theta.copy()
    # Loops over parameters, not observations; each loss is vectorized.
    for i in range(theta.size):
        original = theta[i]
        work[i] = original + epsilon
        plus = loss(work, layers, X, Y, task, class_weights)
        work[i] = original - epsilon
        minus = loss(work, layers, X, Y, task, class_weights)
        work[i] = original
        numerical[i] = (plus - minus) / (2.0 * epsilon)

    abs_error = np.abs(analytical - numerical)
    denominator = np.maximum(relative_floor, np.abs(analytical) + np.abs(numerical))
    relative = abs_error / denominator
    return {
        "loss": objective,
        "n_parameters": theta.size,
        "epsilon": epsilon,
        "relative_floor": relative_floor,
        "max_relative_error": float(np.max(relative)),
        "max_absolute_error": float(np.max(abs_error)),
        "l2_relative_error": float(
            np.linalg.norm(analytical - numerical)
            / max(relative_floor, np.linalg.norm(analytical) + np.linalg.norm(numerical))
        ),
        "worst_parameter_index": int(np.argmax(relative)),
    }


def verify_network_gradients(seed=42, n_inputs=21, n_samples=9,
                             class_weighted=False):
    """Verify all 3 x 2 architectures/tasks on reproducible synthetic inputs.

    This is a development check, independent of both real datasets.
    """
    if n_samples < 3:
        raise ValueError("at least three observations required")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_inputs))
    results = []
    for task, n_classes in (("binary", 2), ("multiclass", 3)):
        y = np.arange(n_samples) % n_classes
        weights = None
        if class_weighted:
            weights = n_samples / (n_classes * np.bincount(y, minlength=n_classes))
            # Deliberately non-uniform even when the sequence is balanced.
            if np.allclose(weights, weights[0]):
                y = np.zeros(n_samples, dtype=np.int64)
                y[-(n_classes - 1):] = np.arange(1, n_classes)
                weights = n_samples / (n_classes * np.bincount(y, minlength=n_classes))
        for architecture in ("A", "B", "C"):
            layers = architecture_layers(n_inputs, architecture, task)
            theta = init_params(layers, seed)
            result = gradient_check(theta, layers, X, y, task, weights)
            results.append({"task": task, "architecture": architecture,
                            "weighted": class_weighted, **result})
    return results
