"""Stratified CV and reproducible learning-rate selection for ANN Assignment 3.

No scikit-learn, SciPy, or test data is used. CV uses only the outer training
partition; the fixed outer validation and test partitions are not accepted
by this API. Any learned preprocessing must be fitted separately per fold.
"""
import numpy as np

from .network import architecture_layers, init_params
from .optimizers import train_gradient_descent, train_adam

DEFAULT_RATES = tuple(float(v) for v in np.logspace(-4, -1, 6))
DEFAULT_TUNING_SEEDS = (101, 102, 103, 104, 105)


def _labels(y):
    """Return a nonempty one-dimensional vector of nonnegative class IDs."""
    y = np.asarray(y)
    if (y.ndim != 1 or y.size == 0 or y.dtype.kind not in "biuf"
            or not np.all(np.isfinite(y)) or np.any(y < 0)
            or np.any(y != np.floor(y))):
        raise ValueError("y must be a nonempty vector of integer class IDs")
    return y.astype(np.int64)


def _integer(value, name, minimum):
    """Validate an integer configuration value and its lower bound."""
    if (isinstance(value, (bool, np.bool_)) or not np.isfinite(value)
            or value != int(value) or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def stratified_kfold(y, n_splits=5, seed=42):
    """Return reproducible (train_indices, validation_indices) for each fold.

    Each class is shuffled independently. Round-robin allocation keeps
    per-class fold counts within one and overall fold sizes within one.
    Every observation is used in exactly one validation fold.
    """
    y = _labels(y)
    n_splits = _integer(n_splits, "n_splits", 2)
    classes, counts = np.unique(y, return_counts=True)
    if classes.size < 2 or np.min(counts) < n_splits:
        raise ValueError("every class must have at least n_splits observations")
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(n_splits)]
    offset = 0
    for cls in classes:
        indices = rng.permutation(np.flatnonzero(y == cls))
        for fold in range(n_splits):
            # Slice the shuffled class list by stride; rotate remainder
            # assignment so minority classes do not enlarge the same folds.
            start = (fold - offset) % n_splits
            buckets[fold].append(indices[start::n_splits])
        offset = (offset + len(indices)) % n_splits
    folds = []
    for bucket in buckets:
        va = rng.permutation(np.concatenate(bucket))
        in_validation = np.zeros(y.size, dtype=bool)
        in_validation[va] = True
        tr = rng.permutation(np.flatnonzero(~in_validation))
        folds.append((tr, va))
    return folds


def _take_rows(X, indices):
    """Select rows positionally, preserving DataFrame columns when present."""
    if hasattr(X, "iloc"):
        return X.iloc[indices].copy()
    return np.asarray(X)[indices].copy()


def _prepare_folds(X, y, task, n_splits, fold_seed, prepare_fold):
    """Prepare each fold independently; never fit on its validation rows."""
    y = _labels(y)
    expected = {"binary": (0, 1), "multiclass": (0, 1, 2)}
    if task not in expected or tuple(np.unique(y)) != expected[task]:
        raise ValueError("task must match labels 0/1 (Bank) or 0/1/2 (CTG)")
    if len(X) != y.size:
        raise ValueError("X and y must contain the same number of rows")
    folds = stratified_kfold(y, n_splits, fold_seed)
    prepared = []
    for fold_id, (tr, va) in enumerate(folds):
        raw_tr, raw_va = _take_rows(X, tr), _take_rows(X, va)
        if prepare_fold is None:
            # Only suitable for numeric inputs that need no fitted transform.
            Xtr, Xva = raw_tr, raw_va
        else:
            # Callback must fit every learned transform on raw_tr only.
            Xtr, Xva = prepare_fold(raw_tr, raw_va)
        Xtr = np.asarray(Xtr, dtype=np.float64)
        Xva = np.asarray(Xva, dtype=np.float64)
        if (Xtr.ndim != 2 or Xva.ndim != 2
                or Xtr.shape[0] != tr.size or Xva.shape[0] != va.size
                or Xtr.shape[1] == 0 or Xtr.shape[1] != Xva.shape[1]
                or not np.all(np.isfinite(Xtr)) or not np.all(np.isfinite(Xva))):
            raise ValueError("preprocessing must return finite aligned matrices")
        prepared.append({
            "fold": fold_id, "train_indices": tr, "validation_indices": va,
            "Xtr": Xtr, "Ytr": y[tr], "Xva": Xva, "Yva": y[va],
        })
    return prepared


def _settings(rates, seeds, max_epochs, batch_size):
    """Enforce the assignment's log grid, repetition count and mini-batch settings."""
    rates = np.asarray(rates, dtype=np.float64)
    if rates.ndim != 1:
        raise ValueError("rates must be a one-dimensional sequence")
    rates = np.sort(rates)
    if (rates.ndim != 1 or rates.size < 6 or not np.all(np.isfinite(rates))
            or np.any(rates <= 0) or np.any(np.diff(rates) <= 0)
            or not np.allclose(np.diff(np.log(rates)), np.diff(np.log(rates))[0],
                              rtol=1e-6, atol=1e-12)):
        raise ValueError("provide at least six distinct positive, logarithmically spaced rates")
    seeds = tuple(_integer(s, "tuning seed", 0) for s in seeds)
    if len(seeds) < 5 or len(set(seeds)) != len(seeds) or any(1 <= s <= 30 for s in seeds):
        raise ValueError("use at least five distinct tuning seeds outside 1..30")
    return (rates, seeds, _integer(max_epochs, "max_epochs", 1),
            _integer(batch_size, "batch_size", 1))


def _tune_prepared(prepared, architecture, task, algorithm, rates, seeds,
                   max_epochs, batch_size):
    """Train every candidate on the same folds and seeds and retain all results."""
    trainers = {"gd": train_gradient_descent, "adam": train_adam}
    if algorithm not in trainers:
        raise ValueError("learning-rate tuning is only required for gd and adam")
    trainer = trainers[algorithm]
    runs = []
    summaries = []
    for rate in rates:
        rate = float(rate)
        seed_scores = []
        failed_runs = 0
        for seed in seeds:
            fold_scores = []
            fold_sizes = []
            for fold in prepared:
                Xtr, Ytr = fold["Xtr"], fold["Ytr"]
                Xva, Yva = fold["Xva"], fold["Yva"]
                layers = architecture_layers(Xtr.shape[1], architecture, task)
                # Reinitializing with the same seed gives paired comparisons
                # across algorithms and learning rates of the same fold.
                theta0 = init_params(layers, seed)
                _, history = trainer(theta0, layers, Xtr, Ytr, Xva, Yva, task, {
                    "learning_rate": rate, "max_epochs": max_epochs,
                    "batch_size": batch_size, "seed": seed,
                })
                val = float(history["best_val_loss"])
                failed = bool(history["failed"] or history["diverged"]
                              or not np.isfinite(val))
                failed_runs += int(failed)
                fold_score = np.inf if failed else val
                fold_scores.append(fold_score)
                fold_sizes.append(len(Yva))
                runs.append({
                    "architecture": architecture, "task": task,
                    "algorithm": algorithm, "learning_rate": rate,
                    "seed": seed, "fold": fold["fold"], "layers": list(layers),
                    "n_train": len(Ytr), "n_validation": len(Yva),
                    "best_validation_ce": val if np.isfinite(val) else None,
                    "failed": failed, "status": history["status"],
                    "gradient_evaluations": float(history["n_evals"]),
                    "elapsed_seconds": float(history["elapsed_time"]),
                    "history": history,
                })
            # Weight folds by validation size. A failed fold invalidates
            # that repetition rather than silently dropping a bad outcome.
            seed_score = float(np.average(fold_scores, weights=fold_sizes))
            seed_scores.append(seed_score)
        median = float(np.median(seed_scores))
        summaries.append({
            "learning_rate": rate, "median_validation_ce": median,
            "per_seed_validation_ce": [
                {"seed": seed, "validation_ce": score}
                for seed, score in zip(seeds, seed_scores)
            ],
            "failed_runs": failed_runs,
            "n_runs": len(seeds) * len(prepared),
        })
    valid = [s for s in summaries if np.isfinite(s["median_validation_ce"])]
    # Deterministic tie break favors the smaller learning rate.
    best = min(valid, key=lambda s: (s["median_validation_ce"], s["learning_rate"])) if valid else None
    fold_info = [{
        "fold": f["fold"], "train_indices": f["train_indices"].tolist(),
        "validation_indices": f["validation_indices"].tolist(),
        "n_features": int(f["Xtr"].shape[1]),
    } for f in prepared]
    return {
        "architecture": architecture, "task": task, "algorithm": algorithm,
        "max_epochs": max_epochs, "batch_size": batch_size,
        "seeds": list(seeds), "folds": fold_info,
        "criterion": "median over seeds of validation-size-weighted fold best CE",
        "best_learning_rate": None if best is None else best["learning_rate"],
        "best_median_validation_ce": None if best is None else best["median_validation_ce"],
        "summary": summaries, "runs": runs,
    }


def tune_learning_rates(X, y, architecture, task, algorithm, *,
                        rates=DEFAULT_RATES, seeds=DEFAULT_TUNING_SEEDS,
                        n_splits=5, fold_seed=42, max_epochs=100,
                        batch_size=32, prepare_fold=None):
    """Tune one algorithm and architecture using only the fixed training partition.

    X can be a raw DataFrame or numeric matrix. prepare_fold(X_fit, X_val)
    must fit preprocessing on X_fit alone and return transformed matrices.
    None is for numeric inputs requiring no data-fitted transformations.
    The held-out 15% validation and test partitions must not be passed.
    Every run's loss history, elapsed time, cost and status are returned.
    """
    rates, seeds, budget, batch = _settings(rates, seeds, max_epochs, batch_size)
    # Reject invalid methods before attempting expensive preprocessing.
    if architecture not in ("A", "B", "C") or algorithm not in ("gd", "adam"):
        raise ValueError("use architecture A/B/C and algorithm gd/adam")
    prepared = _prepare_folds(X, y, task, n_splits, fold_seed, prepare_fold)
    return _tune_prepared(prepared, architecture, task, algorithm,
                          rates, seeds, budget, batch)


def tune_dataset(X, y, task, *, rates=DEFAULT_RATES, seeds=DEFAULT_TUNING_SEEDS,
                 n_splits=5, fold_seed=42, max_epochs=100, batch_size=32,
                 prepare_fold=None):
    """Tune both mini-batch algorithms for each of the three architectures.

    Reuses a single set of fold partitions and fold-specific transformations,
    ensuring fair comparisons across all six combinations on this dataset.
    """
    rates, seeds, budget, batch = _settings(rates, seeds, max_epochs, batch_size)
    prepared = _prepare_folds(X, y, task, n_splits, fold_seed, prepare_fold)
    results = {}
    for architecture in ("A", "B", "C"):
        for algorithm in ("gd", "adam"):
            results[(architecture, algorithm)] = _tune_prepared(
                prepared, architecture, task, algorithm, rates, seeds, budget, batch)
    return results
