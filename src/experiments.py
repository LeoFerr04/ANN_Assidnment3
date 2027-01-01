"""Resumable, paired ANN experiments with a separate frozen test stage.

The canonical schedule comes from data.study_plan; the fold allocation comes
from tuning.stratified_kfold. The training stage never transforms test rows.
Only NumPy implementations train the neural networks.
"""
import contextlib
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import data as D, tuning as T, network as N, optimizers as O
from . import metrics as M, baselines as B, visualization as V

DATASETS = ("bank", "ctg")
TASKS = {"bank": "binary", "ctg": "multiclass"}
DEFAULT_BUDGET = 500
_WORKER_CONTEXT = None


def _json_bytes(value):
    """Canonical JSON bytes; numerical failures become null, never invalid JSON."""
    return json.dumps(D._json_value(value), sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def _digest(value):
    """Stable identity for a job, manifest, or checkpoint payload."""
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _read_json(path):
    """Read one complete JSON file; malformed content is an explicit error."""
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def _atomic_json(path, value):
    """Save atomically in the destination directory, including on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            name = file.name
            file.write(_json_bytes(value))
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)


@contextlib.contextmanager
def _study_lock(directory):
    """Prevent two controllers writing to the same study directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".running"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Study locked: {lock}. If a prior process crashed, "
                           "check that it stopped before removing the lock file.") from exc
    try:
        with os.fdopen(fd, "w") as file:
            file.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)


def prepare_experiment_data(dataset, data_dir="data"):
    """Read original sources, fixed outer split and five training-only folds.

    No test feature transformation takes place here. The original data and
    outer indices remain in the controller; only fitted train/val arrays
    are passed to workers.
    """
    data_dir = Path(data_dir)
    if dataset == "bank":
        path = data_dir / "bank.csv"
        frame, y = D.load_bank(path)
        ids = None
    elif dataset == "ctg":
        path = data_dir / "CTG.xls"
        frame, y, ids = D.load_ctg(path, return_ids=True)
    else:
        raise ValueError("unknown dataset")
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    split = D.stratified_split(y, seed=42)
    outer = split["train"]
    folds = []
    for tr, va in T.stratified_kfold(y[outer], n_splits=5, seed=42):
        folds.append({"train": outer[tr], "validation": outer[va]})
    # The two original fold implementations must agree, not silently choose
    # a different split when both modules are combined.
    expected = D.stratified_folds(y, outer, k=5, seed=42)
    for left, right in zip(folds, expected):
        for name in ("train", "validation"):
            if not np.array_equal(left[name], right[name]):
                raise RuntimeError("inconsistent stratified CV implementations")
    final = D.prepare_split(frame, y, split, dataset)
    prepared_folds = [D.prepare_split(frame, y, fold, dataset) for fold in folds]
    # Do not pass an object containing raw test rows to child processes.
    def worker_subset(prepared):
        """Strip fitted state and one-hot targets not used by the network."""
        return {name: {"X": prepared[name]["X"], "y": prepared[name]["y"]}
                for name in ("train", "validation")} | {"weights": prepared["weights"]}
    context = {"dataset": dataset, "final": worker_subset(final),
               "folds": [worker_subset(p) for p in prepared_folds]}
    return {"dataset": dataset, "frame": frame, "y": y, "ids": ids,
            "source_hash": source_hash, "split": split, "folds": folds,
            "prepared": final, "worker_context": context}


def _code_hash():
    """Fingerprint participating modules using normalized source line endings."""
    path = Path(__file__).resolve().parent
    if Path(__file__).name == "ann_lib.py":
        return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    names = ("data", "tuning", "network", "optimizers", "metrics",
             "baselines", "visualization", "experiments")
    return _digest({name: hashlib.sha256((path / (name + ".py")).read_bytes()
                                         .replace(b"\r\n", b"\n")).hexdigest()
                    for name in names})


def study_manifest(bundle, budget):
    """Identify a study by inputs, exact schedule, software and fixed partitions."""
    dataset = bundle["dataset"]
    return {"schema": 1, "dataset": dataset, "budget": int(budget),
            "dataset_sha256": bundle["source_hash"], "code_sha256": _code_hash(),
            "partition_sha256": _digest({"split": bundle["split"], "folds": bundle["folds"]}),
            "plan_sha256": _digest(D.study_plan(dataset, budget=budget)),
            "numpy": np.__version__, "pandas": pd.__version__,
            "python": ".".join(map(str, sys.version_info[:2]))}


def _ensure_manifest(directory, manifest):
    """Create or strictly validate the manifest before reusing checkpoints."""
    path = Path(directory) / "manifest.json"
    if path.exists():
        if _read_json(path) != manifest:
            raise ValueError(f"Study configuration changed: {path}. Choose a new results directory.")
    else:
        _atomic_json(path, manifest)


def run_experiment_job(job, context):
    """Run one tuning, final, or weighted job using only training/validation."""
    dataset = job["dataset"]
    if context["dataset"] != dataset:
        raise ValueError("job dataset and worker data differ")
    phase = job["phase"]
    prep = context["folds"][job["fold"]] if phase == "tuning" else context["final"]
    train, val = prep["train"], prep["validation"]
    Xtr, Ytr, Xva, Yva = train["X"], train["y"], val["X"], val["y"]
    task = TASKS[dataset]
    layers = N.architecture_layers(Xtr.shape[1], job["architecture"], task)
    theta0 = N.init_params(layers, seed=job["seed"])
    weights = prep["weights"] if job["weighted"] else None
    options = {**job, "class_weights": weights, "track_validation_f1": phase != "tuning"}
    trainer = {"GD": O.train_gradient_descent, "Adam": O.train_adam,
               "BFGS": O.train_bfgs}[job["algorithm"]]
    started = perf_counter()
    try:
        theta, history = trainer(theta0, layers, Xtr, Ytr, Xva, Yva, task, options)
        probs = (N.predict_proba(theta, layers, Xva, task)
                 if phase != "tuning" and not history["failed"] else None)
        record = M.validation_record(job, history, history["elapsed_time"], history["n_evals"],
                                     Yva, probs, weights)
    except (FloatingPointError, MemoryError) as exc:
        # Numerical/memory failure is reported; programming/configuration errors
        # are not swallowed and must stop the study for correction.
        record = M.validation_record(job, {}, perf_counter() - started, None,
                                     Yva, weights=weights,
                                     failure=type(exc).__name__ + ": " + str(exc),
                                     diverged=isinstance(exc, FloatingPointError))
        theta = None
    record["n_train"] = len(Ytr)
    record["n_parameters"] = N.count_params(layers)
    record["layers"] = list(layers)
    record["initial_sha256"] = hashlib.sha256(theta0.tobytes()).hexdigest()
    if not record["failed"]:
        if phase != "tuning":
            actual = N.loss(theta, layers, Xva, Yva, task)
            if not np.isclose(actual, record["validation_ce"], rtol=1e-10, atol=1e-12):
                raise RuntimeError("returned parameters do not match best validation loss")
        else:
            theta = None  # tuning checkpoints need histories, not parameters
    else:
        theta = None
    return {"job": job, "record": record, "theta": theta}


def _worker_init(context):
    """Install read-only training/validation inputs once per spawned process."""
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def _worker_job(job):
    """Picklable process-pool task, using an initializer rather than per-job data."""
    return run_experiment_job(job, _WORKER_CONTEXT)


def _checkpoint_path(directory, job):
    """A stable file name identifies the exact job, not just its seed."""
    return Path(directory) / job["phase"] / (_digest(job) + ".json")


def _load_checkpoint(directory, job):
    """Read and validate a completed checkpoint; None means no completed run."""
    path = _checkpoint_path(directory, job)
    if not path.exists():
        return None
    body = _read_json(path)
    if body.get("job") != D._json_value(job) or body.get("checksum") != _digest(body.get("payload")):
        raise ValueError(f"Checkpoint identity or checksum mismatch: {path}")
    result = body["payload"]
    record = result["record"]
    if result["job"] != body["job"] or any(record.get(k) != v for k, v in body["job"].items()):
        raise ValueError(f"Wrong recorded job: {path}")
    if not record["failed"] and job["phase"] != "tuning":
        theta = np.asarray(result["theta"], dtype=float)
        if theta.shape != (record["n_parameters"],) or not np.isfinite(theta).all():
            raise ValueError(f"Missing frozen parameters: {path}")
    return result


def _store_checkpoint(directory, result):
    """Commit a completed run on disk immediately, with a content checksum."""
    job = result["job"]
    payload = D._json_value(result)
    _atomic_json(_checkpoint_path(directory, job),
                 {"job": job, "payload": payload, "checksum": _digest(payload)})


def _report_progress(progress, completed, total, job, record, resumed=False):
    """Notify the controller after a completed or recovered run."""
    if progress is not None:
        progress(completed, total, job, record, resumed)


def run_experiment_stage(jobs, context, directory, workers=1, progress=None):
    """Execute/resume a stage, preserving order and recording each completed fit.

    Wide full-memory BFGS is deliberately serialized to reduce RAM pressure.
    The controller only writes checkpoints; workers never touch output files.
    """
    jobs = list(jobs)
    if (not isinstance(workers, int) or isinstance(workers, bool) or workers < 1
            or len({_digest(job) for job in jobs}) != len(jobs)):
        raise ValueError("workers must be positive and jobs unique")
    completed, pending = {}, []
    for job in jobs:
        result = _load_checkpoint(directory, job)
        if result is None:
            pending.append(job)
        else:
            completed[_digest(job)] = result
            _report_progress(progress, len(completed), len(jobs), job, result["record"], True)

    def save_result(result):
        """Save before reporting; keep a deterministic output list."""
        job = result["job"]
        _store_checkpoint(directory, result)
        completed[_digest(job)] = result
        _report_progress(progress, len(completed), len(jobs), job, result["record"])

    regular = [j for j in pending if not (j["algorithm"] == "BFGS" and j["architecture"] == "B")]
    heavy = [j for j in pending if j["algorithm"] == "BFGS" and j["architecture"] == "B"]
    for group, n_workers in ((regular, workers), (heavy, 1)):
        if not group:
            continue
        if n_workers == 1:
            for job in group:
                save_result(run_experiment_job(job, context))
        else:
            pool = ProcessPoolExecutor(max_workers=min(n_workers, len(group)),
                                       mp_context=mp.get_context("spawn"),
                                       initializer=_worker_init, initargs=(context,))
            iterator = iter(group)
            futures = set()
            try:
                # Bound queued work so an interrupt does not drain hundreds
                # of already-submitted jobs before returning control.
                for _ in range(min(n_workers * 2, len(group))):
                    futures.add(pool.submit(_worker_job, next(iterator)))
                while futures:
                    done, futures = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        save_result(future.result())
                        job = next(iterator, None)
                        if job is not None:
                            futures.add(pool.submit(_worker_job, job))
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
    return [completed[_digest(job)] for job in jobs]


def _load_complete_stage(jobs, directory):
    """Refuse to evaluate an incomplete stage instead of starting new training."""
    outputs = []
    for job in jobs:
        result = _load_checkpoint(directory, job)
        if result is None:
            raise ValueError("Training incomplete. Run the train stage first.")
        outputs.append(result)
    return outputs


def _freeze_payload(manifest, selected, tuned, trained):
    """Freeze tuning selections, checkpoints and curve representatives before testing."""
    records = [r["record"] for r in trained]
    representatives = V.representative_runs(records)
    return {"manifest": manifest,
            "selected": [{"architecture": a, "algorithm": m, "learning_rate": rate}
                         for (a, m), rate in sorted(selected.items())],
            "tuning_checksums": [_digest(item) for item in tuned],
            "training_checksums": [_digest(item) for item in trained],
            "representatives": [{"architecture": r["architecture"], "algorithm": r["algorithm"],
                                 "seed": r["seed"]} for r in representatives]}


def _append_training_session(directory, started, status):
    """Keep actual controller wall times across completed and interrupted sessions."""
    path = Path(directory) / "training_sessions.json"
    previous = _read_json(path) if path.exists() else []
    previous.append({"elapsed_seconds": perf_counter() - started, "status": status})
    _atomic_json(path, previous)


def train_study(bundle, directory, budget=DEFAULT_BUDGET, workers=1, progress=None):
    """Complete all 900 tuning, 270 final and 90 weighted fits for one dataset.

    Uses the agreed study plan, trains only on training/validation, and stores
    fixed model choices, thresholds and weights before returning.
    """
    directory = Path(directory)
    manifest = study_manifest(bundle, budget)
    with _study_lock(directory):
        _ensure_manifest(directory, manifest)
        started = perf_counter()
        status = "failed"
        try:
            plan = D.study_plan(bundle["dataset"], budget=budget)
            context = bundle["worker_context"]
            tuned = run_experiment_stage(plan["tuning"], context, directory, workers, progress)
            selected, summary = D.select_learning_rates([r["record"] for r in tuned])
            _atomic_json(directory / "tuning_summary.json", summary.to_dict(orient="records"))
            plan = D.study_plan(bundle["dataset"], budget=budget, selected=selected)
            trained = run_experiment_stage(plan["final"] + plan["imbalance"], context,
                                           directory, workers, progress)
            frozen = _freeze_payload(manifest, selected, tuned, trained)
            frozen_path = directory / "frozen.json"
            if frozen_path.exists() and _read_json(frozen_path) != frozen:
                raise ValueError("Frozen decisions differ; do not overwrite existing study")
            _atomic_json(frozen_path, frozen)
            status = "complete"
            return frozen
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        finally:
            _append_training_session(directory, started, status)


def load_frozen_study(bundle, directory, budget=DEFAULT_BUDGET):
    """Check all checkpoint identities and the freeze marker without accessing test."""
    directory = Path(directory)
    manifest = study_manifest(bundle, budget)
    if not (directory / "manifest.json").exists() or not (directory / "frozen.json").exists():
        raise ValueError("No frozen complete study. Finish training first.")
    if _read_json(directory / "manifest.json") != manifest:
        raise ValueError("Study manifest differs from current code, data or budget")
    plan = D.study_plan(bundle["dataset"], budget=budget)
    tuned = _load_complete_stage(plan["tuning"], directory)
    selected, _ = D.select_learning_rates([r["record"] for r in tuned])
    plan = D.study_plan(bundle["dataset"], budget=budget, selected=selected)
    trained = _load_complete_stage(plan["final"] + plan["imbalance"], directory)
    frozen = _freeze_payload(manifest, selected, tuned, trained)
    if _read_json(directory / "frozen.json") != frozen:
        raise ValueError("Frozen choices/checkpoints changed")
    return frozen, tuned, trained


def evaluate_study(bundle, directory, budget=DEFAULT_BUDGET, *, decisions_fixed=False):
    """Evaluate every frozen successful model and baselines on the test set once.

    A cached, checksummed evaluation is returned on repeated calls. This
    stage does no tuning, fits no network, and selects no threshold/model.
    """
    if not decisions_fixed:
        raise ValueError("Confirm that all training and decisions are fixed")
    directory = Path(directory)
    with _study_lock(directory):
        frozen, _, trained = load_frozen_study(bundle, directory, budget)
        freeze_hash = _digest(frozen)
        output_path = directory / "evaluation.json"
        if output_path.exists():
            cached = _read_json(output_path)
            if cached.get("freeze_sha256") != freeze_hash or cached.get("checksum") != _digest(cached.get("payload")):
                raise ValueError("Cached evaluation does not match the frozen study")
            return cached["payload"]
        # Fit fixed-configuration reference models using train/validation only,
        # before the test feature matrix is transformed.
        evaluation_started = perf_counter()
        baseline_models = B.fit_baselines(bundle["prepared"], seed=42)
        val = bundle["prepared"]["validation"]
        validation_refs = B.evaluate_baselines(baseline_models, val)
        metric_checks = B.verify_metrics(val["y"], validation_refs["logistic"]["probabilities"])
        subset = D.prepare_test(bundle["frame"], bundle["y"], bundle["split"],
                                bundle["prepared"]["state"], decisions_fixed=True)
        records, task = [], TASKS[bundle["dataset"]]
        for item in trained:
            record = item["record"].copy()
            if not record["failed"]:
                theta, layers = np.asarray(item["theta"], dtype=float), record["layers"]
                p = N.predict_proba(theta, layers, subset["X"], task)
                z = N.forward_logits(theta, layers, subset["X"])
                M.score_frozen_run(record, subset["y"], p, z, decisions_fixed=True)
            records.append(record)
        refs = B.evaluate_baselines(baseline_models, subset)
        payload = {"dataset": bundle["dataset"], "frozen": frozen,
                   "runs": records, "test_y": subset["y"], "baselines": refs,
                   "validation_baselines": validation_refs,
                   "metric_verification": metric_checks.to_dict(orient="records"),
                   "max_metric_difference": float(metric_checks.absolute_difference.max()),
                   "evaluation_elapsed_seconds": perf_counter() - evaluation_started}
        payload = D._json_value(payload)
        _atomic_json(output_path, {"freeze_sha256": freeze_hash, "checksum": _digest(payload),
                                   "payload": payload})
        return payload


def collect_study_outputs(bundle, directory, budget=DEFAULT_BUDGET):
    """Collect all validated run records for the final notebook without new scoring."""
    directory = Path(directory)
    frozen, tuned, _ = load_frozen_study(bundle, directory, budget)
    path = directory / "evaluation.json"
    if not path.exists():
        raise ValueError("Complete the separate evaluation stage before collecting results")
    body = _read_json(path)
    if body.get("freeze_sha256") != _digest(frozen) or body.get("checksum") != _digest(body.get("payload")):
        raise ValueError("Evaluation checksum or freeze mismatch")
    sessions_path = directory / "training_sessions.json"
    sessions = _read_json(sessions_path) if sessions_path.exists() else []
    return {"frozen": frozen, "tuning_runs": [r["record"] for r in tuned],
            "evaluation": body["payload"], "training_sessions": sessions,
            "recorded_training_wall_seconds": sum(s["elapsed_seconds"] for s in sessions)}


def export_study_figures(evaluation, directory):
    """Export all required final plots and tables from frozen metrics, no fitting."""
    import matplotlib.pyplot as plt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    runs = evaluation["runs"]

    def save(figure, name):
        """Save and close a figure; keep test results unchanged."""
        figure.savefig(directory / (name + ".png"), dpi=160, bbox_inches="tight")
        plt.close(figure)

    for arch in "ABC":
        save(V.plot_training(runs, arch), "training_" + arch)
        save(V.plot_training(runs, arch, axis="elapsed_seconds"), "training_time_" + arch)
    decisions = ["default", "tuned"] if evaluation["dataset"] == "bank" else ["default"]
    for decision in decisions:
        grid, details = V.summary_tables(runs, decision)
        grid.to_csv(directory / f"summary_{decision}.csv")
        details.to_csv(directory / f"metrics_{decision}.csv")
        save(V.plot_confusions(runs, decision), f"confusion_{decision}")
        save(V.plot_boxes(runs, decision), f"macro_f1_{decision}")
    if evaluation["dataset"] == "bank":
        by_key = {(r["architecture"], r["algorithm"], r["seed"]): r
                  for r in runs if r["phase"] == "final" and not r["failed"]}
        chosen = evaluation["frozen"]["representatives"]
        scores = {f'{r["architecture"]} {r["algorithm"]}': by_key[
            (r["architecture"], r["algorithm"], r["seed"])]["scores"] for r in chosen}
        save(V.plot_curves(np.asarray(evaluation["test_y"]), scores), "roc_pr")
    else:
        save(V.plot_class_metrics(runs), "class_metrics")
    V.imbalance_table(runs).to_csv(directory / "imbalance.csv", index=False)
    save(V.plot_imbalance(runs), "imbalance")
    B.baseline_table(evaluation["baselines"]).to_csv(directory / "baselines.csv")
    pd.DataFrame(evaluation["metric_verification"]).to_csv(directory / "metric_verification.csv", index=False)


def smoke_study(bundle, directory, workers=1, progress=None):
    """Exercise all 18 network combinations, weighted runs and real CV callbacks.

    Only one seed and two epoch-equivalents; one tuning job per architecture
    and mini-batch algorithm per dataset. No test access or official results.
    """
    dataset = bundle["dataset"]
    plan = D.study_plan(dataset, budget=2)
    tuning_jobs = [j for j in plan["tuning"] if j["seed"] == 31 and j["fold"] == 0
                   and np.isclose(j["learning_rate"], (1e-4 if j["algorithm"] == "GD" else 1e-5),
                                  rtol=1e-12, atol=0)]
    # Select explicit demo rates, never an empirical final tuning selection.
    selected = {(a, m): (1e-4 if m == "GD" else 1e-5)
                for a in "ABC" for m in ("GD", "Adam")}
    chosen = D.study_plan(dataset, budget=2, selected=selected)
    jobs = tuning_jobs + [j for j in chosen["final"] + chosen["imbalance"] if j["seed"] == 1]
    result = run_experiment_stage(jobs, bundle["worker_context"], directory, workers, progress)
    if len(result) != 18 or any(r["record"]["failed"] for r in result):
        raise RuntimeError("Real-data smoke test did not pass all 18 jobs")
    return result
