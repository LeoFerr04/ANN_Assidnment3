"""Development command-line runner (not an extra final submission file)."""
import argparse
import os
from pathlib import Path
import tempfile
from time import perf_counter
import multiprocessing as mp


def positive(value):
    """Parse a positive integer command-line option."""
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def progress(done, total, job, record, resumed):
    """Show durable progress without printing the full run histories."""
    if done == 1 or done % 10 == 0 or done == total or record["failed"]:
        status = "resumed" if resumed else ("FAILED" if record["failed"] else "saved")
        print(f'{job["dataset"]:4s} {job["phase"]:9s} {done:4d}/{total:<4d} '
              f'{job["architecture"]} {job["algorithm"]:4s} seed={job["seed"]:<3d} '
              f'{status}', flush=True)


def main():
    """Run a smoke test, train/resume, or separately evaluate frozen choices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="36 short real-data jobs; never accesses test")
    parser.add_argument("--stage", choices=("train", "evaluate"), default="train")
    parser.add_argument("--dataset", choices=("both", "bank", "ctg"), default="both")
    parser.add_argument("--budget", type=positive, default=500,
                        help="common epoch-equivalent budget (ignored for smoke)")
    parser.add_argument("--workers", type=positive, default=2)
    parser.add_argument("--threads", type=positive, default=1,
                        help="BLAS threads per worker; 1 recommended for parallel training")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    # Must be set before importing NumPy. Spawned Windows workers inherit these.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    os.environ.setdefault("MPLBACKEND", "Agg")
    from src import experiments as E
    datasets = E.DATASETS if args.dataset == "both" else (args.dataset,)
    started = perf_counter()
    if args.smoke:
        if args.stage != "train":
            parser.error("--smoke cannot evaluate test data")
        with tempfile.TemporaryDirectory(prefix="ann_smoke_") as tmp:
            count = 0
            for dataset in datasets:
                bundle = E.prepare_experiment_data(dataset, args.data)
                result = E.smoke_study(bundle, Path(tmp) / dataset, args.workers, progress)
                count += len(result)
            print(f"SMOKE OK: {count} real-data runs; no test evaluation. "
                  f"{perf_counter() - started:.2f} seconds.", flush=True)
        return
    root = args.output or Path("results") / f"study_budget{args.budget}"
    print(f"Study location: {root.resolve()} | budget={args.budget} | "
          f"workers={args.workers} | BLAS threads={args.threads}", flush=True)
    if args.stage == "train":
        for dataset in datasets:
            dataset_started = perf_counter()
            bundle = E.prepare_experiment_data(dataset, args.data)
            E.train_study(bundle, root / dataset, args.budget, args.workers, progress)
            E._atomic_json(root / dataset / "last_training_session.json",
                           {"elapsed_seconds": perf_counter() - dataset_started,
                            "note": "Wall time of the latest invocation (may include resumed jobs)."})
            print(f"{dataset}: training complete and decisions frozen.", flush=True)
        print("TRAINING COMPLETE. No test data evaluated. Run --stage evaluate only "
              "after confirming the configuration is final.", flush=True)
    else:
        # Validate all requested studies before opening either test set.
        for dataset in datasets:
            E.load_frozen_study(E.prepare_experiment_data(dataset, args.data),
                                root / dataset, args.budget)
        for dataset in datasets:
            dataset_started = perf_counter()
            bundle = E.prepare_experiment_data(dataset, args.data)
            evaluation = E.evaluate_study(bundle, root / dataset, args.budget, decisions_fixed=True)
            E.export_study_figures(evaluation, root / dataset / "figures")
            E._atomic_json(root / dataset / "last_evaluation_session.json",
                           {"elapsed_seconds": perf_counter() - dataset_started,
                            "note": "Latest evaluation/export invocation; cached test metrics reused if present."})
            print(f"{dataset}: test results and figures saved.", flush=True)
        print("EVALUATION COMPLETE.", flush=True)
    print(f"Controller elapsed time: {perf_counter() - started:.2f} seconds.", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed checkpoints remain saved. "
              "Restart with the same configuration to resume.", flush=True)
        raise SystemExit(130)
