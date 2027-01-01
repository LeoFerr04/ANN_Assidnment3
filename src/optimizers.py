"""NumPy implementations of GD, Adam and full-memory BFGS.

Converted from the Assignment 2 Octave algorithms. All optimizers share
the same initial parameters, epoch-equivalent gradient budget and
validation-based model selection. No test data enters this module.
"""
from time import perf_counter

import numpy as np

from .network import loss, loss_grad, predict_proba
from .metrics import classification_metrics


def _positive_int(value, name):
    """Validate an integer configuration value."""
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 1 or int(value) != value:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _positive_float(value, name):
    """Validate a finite positive scalar configuration value."""
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _validation_f1(theta, layers, X, y, task):
    """Macro-F1 at the fixed 0.5/argmax rule, never at a tuned threshold."""
    p = predict_proba(theta, layers, X, task)
    pred = (p >= 0.5).astype(int) if task == "binary" else np.argmax(p, axis=1)
    return float(classification_metrics(y, pred, 2 if task == "binary" else layers[-1])["macro_f1"])


def _setup(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts):
    """Validate data via the network API and create independent run state."""
    opts = {} if opts is None else dict(opts)
    budget = _positive_int(opts.get("max_epochs", 100), "max_epochs")
    theta = np.asarray(theta0, dtype=np.float64).copy()
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xva = np.asarray(Xva, dtype=np.float64)
    Ytr = np.asarray(Ytr)
    Yva = np.asarray(Yva)
    weights = opts.get("class_weights")
    # Weights are fitted outside the optimizer using training labels only.
    # Validation CE remains unweighted for comparable model selection.
    train_ce = loss(theta, layers, Xtr, Ytr, task, weights)
    val_ce = loss(theta, layers, Xva, Yva, task)
    if not np.isfinite(train_ce) or not np.isfinite(val_ce):
        raise FloatingPointError("initial loss must be finite")
    hist = {
        "epoch_equivalents": [0.0], "train_loss": [train_ce],
        "val_loss": [val_ce], "elapsed_seconds": [0.0],
        "accepted": [True], "best_val_loss": val_ce,
        "best_epoch_equivalent": 0.0, "n_evals": 0.0,
        "gradient_calls": 0, "iterations": 0,
        "status": "budget_exhausted", "failed": False, "diverged": False,
    }
    if opts.get("track_validation_f1", False):
        hist["validation_macro_f1"] = [_validation_f1(theta, layers, Xva, Yva, task)]
    return theta, Xtr, Ytr, Xva, Yva, weights, opts, budget, hist


def _record(hist, cost, train_ce, val_ce, start, accepted=True, val_f1=None):
    """Append one training observation and track the epoch-equivalent cost."""
    hist["epoch_equivalents"].append(float(cost))
    hist["train_loss"].append(float(train_ce))
    hist["val_loss"].append(float(val_ce))
    hist["elapsed_seconds"].append(perf_counter() - start)
    hist["accepted"].append(bool(accepted))
    if "validation_macro_f1" in hist:
        hist["validation_macro_f1"].append(float(hist["validation_macro_f1"][-1] if val_f1 is None else val_f1))


def _select(theta, best, hist, val_ce, cost):
    """Retain a copy only when the observed validation loss improves."""
    if val_ce < hist["best_val_loss"]:
        hist["best_val_loss"] = float(val_ce)
        hist["best_epoch_equivalent"] = float(cost)
        return theta.copy()
    return best


def _finish(hist, start, cost, status, failed=False, diverged=False):
    """Finalize run statistics even when numerical failure stops training."""
    hist["n_evals"] = float(cost)
    hist["elapsed_time"] = perf_counter() - start
    hist["status"] = status
    hist["failed"] = bool(failed)
    hist["diverged"] = bool(diverged)


def _train_minibatch(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts, method):
    """Implement the shared seeded mini-batch loop of GD and Adam."""
    start = perf_counter()
    theta, Xtr, Ytr, Xva, Yva, weights, opts, budget, hist = _setup(
        theta0, layers, Xtr, Ytr, Xva, Yva, task, opts)
    lr = _positive_float(opts.get("learning_rate", 0.01 if method == "gd" else 0.001), "learning_rate")
    batch = _positive_int(opts.get("batch_size", 32), "batch_size")
    rng = np.random.default_rng(opts.get("seed", 42))
    n = len(Xtr)
    best = theta.copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    seen = 0
    updates = 0
    # Adam constants specified in the assignment.
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    for epoch in range(1, budget + 1):
        order = rng.permutation(n)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for i in range(0, n, batch):
                    idx = order[i:i + batch]
                    seen += len(idx)
                    hist["gradient_calls"] += 1
                    batch_loss, g = loss_grad(theta, layers, Xtr[idx], Ytr[idx], task, weights)
                    if not np.isfinite(batch_loss) or not np.all(np.isfinite(g)):
                        raise FloatingPointError("nonfinite mini-batch objective")
                    updates += 1
                    if method == "adam":
                        m = beta1 * m + (1 - beta1) * g
                        v = beta2 * v + (1 - beta2) * g**2
                        m_hat = m / (1 - beta1**updates)
                        v_hat = v / (1 - beta2**updates)
                        theta = theta - lr * m_hat / (np.sqrt(v_hat) + epsilon)
                    else:
                        theta = theta - lr * g
                    if not np.all(np.isfinite(theta)):
                        raise FloatingPointError("nonfinite parameters")
                train_ce = loss(theta, layers, Xtr, Ytr, task, weights)
                val_ce = loss(theta, layers, Xva, Yva, task)
                if not np.isfinite(train_ce) or not np.isfinite(val_ce):
                    raise FloatingPointError("nonfinite epoch loss")
        except FloatingPointError:
            hist["iterations"] = updates
            _finish(hist, start, seen / n, "numerical_failure", True, True)
            return best, hist
        val_f1 = _validation_f1(theta, layers, Xva, Yva, task) if "validation_macro_f1" in hist else None
        _record(hist, epoch, train_ce, val_ce, start, val_f1=val_f1)
        best = _select(theta, best, hist, val_ce, epoch)
    hist["iterations"] = updates
    _finish(hist, start, seen / n, "budget_exhausted")
    return best, hist


def train_gradient_descent(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts=None):
    """Train with mini-batch GD; return best validation parameters and history."""
    return _train_minibatch(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts, "gd")


def train_adam(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts=None):
    """Train with bias-corrected Adam; return best validation parameters and history."""
    return _train_minibatch(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts, "adam")


def bfgs_line_search(objective, theta, f, g, direction, remaining,
                     alpha0=1.0, rho=0.5, c1=1e-4, max_backtracks=30,
                     min_alpha=1e-12):
    """Backtrack until Armijo decrease; count every evaluated trial.

    Return alpha, trial loss, trial gradient, number of evaluations, success.
    The objective returns (loss, gradient). A nonfinite trial is rejected.
    """
    slope = float(g @ direction)
    if not np.isfinite(slope) or slope >= 0:
        return 0.0, f, g, 0, False
    alpha = alpha0
    evaluations = 0
    for _ in range(max_backtracks + 1):
        if alpha < min_alpha or evaluations >= remaining:
            break
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                trial = theta + alpha * direction
                if np.all(np.isfinite(trial)):
                    evaluations += 1
                    ft, gt = objective(trial)
                    if (np.isfinite(ft) and np.all(np.isfinite(gt))
                            and ft <= f + c1 * alpha * slope):
                        return alpha, ft, gt, evaluations, True
        except FloatingPointError:
            pass
        alpha *= rho
    return 0.0, f, g, evaluations, False


def train_bfgs(theta0, layers, Xtr, Ytr, Xva, Yva, task, opts=None):
    """Train full-batch BFGS with Armijo search and inverse-Hessian updates.

    Each full gradient (initial or line search, accepted or rejected) costs
    one epoch-equivalent. Failed searches never overwrite the best model.
    """
    start = perf_counter()
    theta, Xtr, Ytr, Xva, Yva, weights, opts, budget, hist = _setup(
        theta0, layers, Xtr, Ytr, Xva, Yva, task, opts)
    max_iter = _positive_int(opts.get("max_iter", budget), "max_iter")
    grad_tol = _positive_float(opts.get("grad_tol", 1e-6), "grad_tol")
    step_tol = _positive_float(opts.get("step_tol", 1e-10), "step_tol")
    alpha0 = _positive_float(opts.get("alpha0", 1.0), "alpha0")
    rho = _positive_float(opts.get("rho", 0.5), "rho")
    c1 = _positive_float(opts.get("c1", 1e-4), "c1")
    min_alpha = _positive_float(opts.get("min_alpha", 1e-12), "min_alpha")
    max_backtracks = _positive_int(opts.get("max_backtracks", 30) + 1, "max_backtracks + 1") - 1
    if rho >= 1 or c1 >= 1:
        raise ValueError("rho and c1 must lie between zero and one")
    best = theta.copy()
    H = np.eye(theta.size, dtype=np.float64)
    cost = 1
    train_ce, val_ce = hist["train_loss"][0], hist["val_loss"][0]

    def objective(t):
        """Return full-training weighted or unweighted CE and gradient."""
        return loss_grad(t, layers, Xtr, Ytr, task, weights)

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            f, g = objective(theta)
            if not np.isfinite(f) or not np.all(np.isfinite(g)):
                raise FloatingPointError("nonfinite initial gradient")
    except FloatingPointError:
        hist["gradient_calls"] = cost
        _finish(hist, start, cost, "numerical_failure", True, True)
        return best, hist
    _record(hist, cost, train_ce, val_ce, start, accepted=False)
    status = "budget_exhausted"
    failed = diverged = False
    for _ in range(max_iter):
        if np.linalg.norm(g, ord=np.inf) <= grad_tol:
            status = "gradient_tolerance"
            break
        if cost >= budget:
            break
        # A non-descent or invalid Hessian approximation triggers a reset.
        with np.errstate(over="ignore", invalid="ignore"):
            p = -(H @ g)
            slope = float(g @ p)
        if not np.all(np.isfinite(p)) or not np.isfinite(slope) or slope >= 0:
            H = np.eye(theta.size)
            p = -g
        alpha, ft, gt, used, ok = bfgs_line_search(
            objective, theta, f, g, p, budget - cost,
            alpha0, rho, c1, max_backtracks, min_alpha)
        # Rejected trial gradients still count. Curves hold the previous
        # accepted iterate, rather than treating rejected trials as models.
        for _ in range(used - int(ok)):
            cost += 1
            _record(hist, cost, train_ce, val_ce, start, accepted=False)
        if not ok:
            if cost < budget:
                status, failed = "line_search_failed", True
            break
        cost += 1
        candidate = theta + alpha * p
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                next_val = loss(candidate, layers, Xva, Yva, task)
                if not np.isfinite(next_val):
                    raise FloatingPointError("nonfinite validation loss")
        except FloatingPointError:
            _record(hist, cost, train_ce, val_ce, start, accepted=False)
            status, failed, diverged = "numerical_failure", True, True
            break
        s, y = candidate - theta, gt - g
        theta, f, g = candidate, ft, gt
        train_ce, val_ce = f, next_val
        hist["iterations"] += 1
        val_f1 = _validation_f1(theta, layers, Xva, Yva, task) if "validation_macro_f1" in hist else None
        _record(hist, cost, train_ce, val_ce, start, val_f1=val_f1)
        best = _select(theta, best, hist, val_ce, cost)
        if np.linalg.norm(s) <= step_tol * (1 + np.linalg.norm(theta)):
            status = "step_tolerance"
            break
        # Equivalent rank-two inverse-BFGS update in O(P^2), not O(P^3).
        # Reset H for nonpositive or numerically insignificant curvature.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sy = float(s @ y)
            curvature_floor = 1e-12 * np.linalg.norm(s) * np.linalg.norm(y)
            if np.isfinite(sy) and sy > max(curvature_floor, 0.0):
                Hy = H @ y
                H += ((1.0 + float(y @ Hy) / sy) / sy) * np.outer(s, s)
                H -= (np.outer(Hy, s) + np.outer(s, Hy)) / sy
                H = (H + H.T) * 0.5
                if not np.all(np.isfinite(H)):
                    H = np.eye(theta.size)
            else:
                H = np.eye(theta.size)
    else:
        if cost < budget:
            status = "max_iterations"
    hist["gradient_calls"] = cost
    _finish(hist, start, cost, status, failed, diverged)
    return best, hist
