# ANN Assignment 3 — Commit 04: reproducible experiment runner

Cumulative snapshot based on the integrated main-branch ZIP provided by the
group, not on the older Leonardo-only Commit 03. All of the teammate's
data, metrics, baseline, visualization and notebook files are preserved.

## Changes

- src/experiments.py: orchestration of the complete schedule, paired
  initialization, per-run checkpointing, recovery/resume, validation
  decisions, guarded test evaluation and final plots/tables.
- run_experiments.py: cross-platform development CLI with configurable
  multiprocessing, including Windows spawn support.
- src/optimizers.py: opt-in validation macro-F1 history at the fixed
  decision rule, including the initial state and accepted BFGS states.
  Rejected BFGS evaluations retain the last valid validation F1.
  Training still returns the minimum validation cross-entropy state.
- tests/test_experiments.py: development protocol and integration tests.
- .gitattributes and restored original data/bank.csv: fix the Windows
  CRLF conversion which changed the file's SHA-256 without changing data.
- requirements.txt: add Matplotlib and scikit-learn (the latter is used
  only for the permitted reference logistic regression and metric checks).
- .gitignore: exclude local experiment results/checkpoints.

## Quick validation (no official test-set evaluation)

Merge the extracted contents into the current repository root.
Do not delete .git or overwrite newer teammate changes without comparing.
Execute from the root (PowerShell):

```powershell
py -m pip install -r requirements.txt
py -B -m unittest discover -s tests -v
py -B run_experiments.py --smoke --workers 2
```

On macOS/Linux replace py with python3.

The smoke command executes 36 short real-data fits (18 per dataset):
one tuning job per architecture and GD/Adam, all nine base combinations
and three weighted Adam combinations. It uses two epoch-equivalents,
one seed per combination, and training/validation only. It reports
SMOKE OK and writes no official results. The actual held-out test is
never transformed/scored by smoke. The full protocol is also exercised
with a reduced, entirely artificial dataset in unit tests.

## Official training plan

The definitive study parameters are those of the integrated
data.study_plan and the existing Bank notebook:

- Fixed outer split: stratified 70/15/15, seed 42.
- Five inner stratified folds exclusively on the outer training rows.
  Fold-specific preprocessing is fitted only on its training rows.
  The two independently implemented fold allocation functions are
  checked for exact agreement.
- Per dataset and architecture: GD rates logspace(-4, -1, 6);
  Adam rates logspace(-5, -2, 6); seeds 31–35; five folds.
- Candidate criterion: median over repetition seeds of the
  validation-size-weighted average of the best fold validation CE.
  Failed folds count as an infinite penalty; the complete plan is
  checked before choosing rates. This uses the same criterion as
  Commit 03, with the teammate's explicitly agreed grid/seed choices.
- Final experiments: seeds 1–30, identical initial weights for the
  same architecture/seed across algorithms; batch size 32.
- Imbalance study: Adam, with training-derived class weights, paired
  with the unweighted Adam runs; binary threshold (positive F1)
  chosen independently from each run's outer validation set.
- BFGS settings as in data.study_plan; Armijo and all evaluated gradients
  are counted against the common epoch-equivalent budget.
- Default common budget: 500. It is an agreed development choice from
  the merged notebook, not a mandatory value in the assignment.
  A different budget may be chosen *before* evaluating test, but must
  be identical for algorithms within each dataset and justified in
  the final notebook/report. Do not mix results across budgets.
- Reference models, representative ROC/PR runs, best epoch and threshold
  are chosen from training and validation only, before test evaluation.
- Counts per dataset: 900 tuning + 270 unweighted final + 90 weighted
  = 1,260. Both datasets: 2,520 fits.

## Run/resume the complete experiments

The full study may be very slow: 2,520 fits with a default budget of
500 epoch-equivalents. The quick smoke duration is not a reliable full
run estimate. Use a sensible common budget agreed with the group and
document it before the test stage. For example, 100 rather than 500
reduces work, but also changes the study design and may limit convergence.

For training only, no test-set evaluation:

```powershell
py -B run_experiments.py --stage train --workers 2
```

Faster hardware may use --workers 4 (monitor memory and CPU).
Dense wide BFGS is deliberately serialized regardless of worker count
because its inverse Hessian and temporary arrays have quadratic memory
cost. Bank Wide has 5,301 parameters: the Hessian alone is about 225 MB.
BLAS defaults to one thread per worker to avoid oversubscription. Prefer
the same machine and BLAS-thread settings for comparable elapsed times.

One dataset or a different common budget:

```powershell
py -B run_experiments.py --stage train --dataset bank --budget 100 --workers 2
py -B run_experiments.py --stage train --dataset ctg --budget 100 --workers 2
```

Omit --dataset for both. Default output is results/study_budget500
(or results/study_budget100 for a budget of 100). A checkpoint is saved
atomically after each completed fit. If interrupted, restart the exact
same command to resume. Ctrl+C cancels queued jobs and may wait for
running jobs to finish. Only already saved checkpoints are guaranteed
to be retained; unrecorded in-flight jobs will be recomputed.

The manifest rejects changed source code, raw data, split, plan,
budget and major/minor Python or NumPy/Pandas versions. Change the
output directory when intentionally changing the study configuration.
Do not remove the .running lock while another process is running.
If the computer was forcibly shut down and the lock remains, verify
there is no running controller before removing that lock file.

The directory contains:
- manifest.json: identity of the complete study.
- tuning/, final/, imbalance/: one checksummed checkpoint per run.
- tuning_summary.json: all learning-rate scores.
- frozen.json: selected rates, validation-selected curve representatives,
  and checksums of the complete tuning/training records.
- training_sessions.json: completed/interrupted controller wall times.

All results files are excluded from Git. Preserve the results directory;
it will be required for the final notebook. Do not upload intermediate
checkpoints as source commits.

## Test evaluation: deliberately separate

Only after all training is complete and the design is fixed:

```powershell
py -B run_experiments.py --stage evaluate --workers 2
```

Use the same --budget and --output options as training. By default both
datasets must have complete, frozen studies before either test is opened.
All successful trained networks and baselines are evaluated on the fixed
test partition. The results are cached with a checksum; repeating the
command reuses the saved scores. The test data is never used to change
learning rates, models, epochs, thresholds or representative runs.

Exports in each dataset subdirectory:
- evaluation.json: final per-run metrics, histories and references;
- figures/: training curves (cost and time), confusion matrices,
  macro-F1 boxes, ROC/PR or class metrics, weighted/unweighted study;
  CSV summary grids, detailed metrics, baseline and verification tables.

If interrupted after the holdout was opened but before the atomic
evaluation file was saved, rerun the same frozen evaluation; do not make
choices based on partial test output. If a method fails, the record
retains its status, cost when known, and history where available rather
than quietly dropping the attempted run.

collect_study_outputs() retrieves the complete tuning records, evaluated
runs and recorded training session times for incorporation into the final
executed notebook, without scoring the test again.

## Important methodological limitation

CTG contains repeated and partly overlapping segments from the same
recordings. In the fixed seed-42 split, 160 recording names are shared
between training and test; 300 test segments have positive temporal
overlap with at least one training segment (see data.recording_overlap).
The random stratified split is retained to match the assignment. Results
must be interpreted with this potential leakage, not as evidence of
generalization to entirely new recordings. A group-disjoint analysis
would be a separate sensitivity study if time permits.

## Commit and remaining work

Suggested message:
`feat: integrate resumable parallel experiments and class imbalance study`

This is a development milestone, not the finished deliverable. The
complete 2,520-fit optimization/final experiment has NOT been executed.
The final two-file layout (ann_lib.py and executed main_assignment3.ipynb),
CTG exploratory notebook content, report and slides remain for integration.
Do not use smoke results as scientific results or claim the final model
performance before the official study has run.
