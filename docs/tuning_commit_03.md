# ANN Assignment 3 — Commit 03: learning-rate tuning and stratified CV

This cumulative snapshot keeps the seven files of Commit 02 unchanged.
It adds the original two UCI datasets, attribution and provenance,
dependencies for reading both formats, stratified cross-validation,
learning-rate tuning, and unit tests.

## How to test

Extract the ZIP outside the existing Git repository, then merge its contents
into the repository root that already contains Commit 02. Do not delete the
.git directory or alter your colleague's files. In the repository root:

```powershell
py -m pip install -r requirements.txt
py -B -m unittest discover -s tests -v
```

On Linux/macOS, substitute python3 for py. The complete suite contains 35
tests: 12 network, 11 optimizers and 12 new tests, including two tests for
actual dataset integrity. Tuning tests use synthetic examples and short
budgets so they complete quickly; they are not final empirical results.

## Method and assignment requirements

- Implement stratified K-fold manually: seed=42, five folds by default,
  every training observation appears in exactly one fold-validation subset;
  class counts across folds differ by at most one.
- Use only the fixed outer 70% training partition supplied by the data module
  for CV tuning. The separate 15% validation and 15% test partitions stay
  outside the tuning function. Fold validation losses implement the requested
  stratified cross-validation. Later, the fixed outer validation set is used to
  select the best final training epoch and threshold; the test set is reserved
  for final evaluation. This interpretation avoids tuning on test data.
- Any learned transform (scaling, imputation, category vocabulary, etc.) is
  fitted independently on each fold-training subset through the
  prepare_fold(X_fit, X_val) callback. It must not be fitted on the full
  outer training partition before CV. The callback must preserve row order.
  The teammate's data module will provide this callback in integration.
  Feature vocabularies can differ across folds, but all candidates on a
  given fold use the same transformed inputs.
- Six learning rates are equally spaced on a logarithmic scale from 1e-4 to 1e-1.
  The grid is a development default; inspect edge optima and justify the
  final choice before evaluating the test set.
- Use five distinct repetition seeds 101–105, disjoint from the final
  experiments' seeds 1–30. For any fold and seed, all learning rates and both
  mini-batch optimizers start with the same weights and seeded shuffle order.
- Tune GD and Adam separately for A, B and C on each dataset. BFGS has no
  learning rate; its settings were implemented in Commit 02.
- For each repetition, average the best validation cross-entropy over the
  five folds, weighted by validation fold size. Select the learning rate
  with the lowest median of the five repetition scores. A failed fold
  invalidates the corresponding seed repetition (infinite penalty). A
  candidate with nonfinite median cannot be selected; ties favor lower rate.
- Each tuning run retains the complete optimizer history, cost, elapsed
  time, status, chosen validation loss, repetition seed and fold identifier.
  These results will be transferred into the executed final notebook later.
- Default batch size=32 and budget=100 epoch-equivalents; these are
  explicit, configurable development choices, not tuned results. Use the
  agreed common budget for the final study. Five folds, six rates, five
  repetitions and six model/optimizer combinations imply 900 fits per
  dataset, 1,800 across both; complete tuning may be time-consuming.

## API usage (synthetic smoke example)

```python
import numpy as np
from src.tuning import tune_learning_rates

rng = np.random.default_rng(42)
X = rng.normal(size=(60, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
result = tune_learning_rates(
    X, y, "A", "binary", "adam",
    n_splits=2, max_epochs=2,
)
print(result["best_learning_rate"])
print(result["best_median_validation_ce"])
print(len(result["runs"]))  # 60
```

This reduced-budget example is for development only. The production study
uses the real preprocessed fold data, five folds and the full agreed budget.

The teammate should supply raw feature rows from the fixed outer training
partition, zero-based class labels, and a fold-preparation callback:

```python
from src.tuning import tune_dataset

# Integration example (names depend on the teammate's data module):
# result_bank = tune_dataset(bank_outer_train_X, bank_outer_train_y,
#                            "binary", prepare_fold=bank_prepare_fold)
# result_ctg = tune_dataset(ctg_outer_train_X, ctg_outer_train_y,
#                           "multiclass", prepare_fold=ctg_prepare_fold)
```

The raw dataset files are now in data/. The Bank sample has 4,521 rows
(4,000 no, 521 yes); CTG has 2,126 valid labels (1,655 normal, 295 suspect,
176 pathologic). Their raw files are unchanged: see data/README.md for
license and exact origin. Loading and validation tests do not replace the
full data acquisition, cleaning, EDA, feature engineering and splitting
assigned to the other group member. The CTG recording IDs should be
examined for repeated recordings and possible information leakage; this
CV implementation stratifies observations, not recording groups.

## Next steps

1. Final experiment runner with 30 paired initializations and all metrics.
2. Class imbalance experiment (fixed training-derived class weights,
   binary threshold selection on the fixed validation set).
3. Integrate with the teammate's data/evaluation functions.
4. Save all empirical tuning and final run outputs in the executed notebook.
5. Merge modular implementation into the required final ann_lib.py and
   main_assignment3.ipynb submission layout.

## Git

Suggested message:
`feat: implement stratified CV and learning-rate tuning`

New files: src/tuning.py, tests/test_tuning.py, requirements.txt,
data/bank.csv, data/CTG.xls, data/README.md and this document.
Check the GitHub Desktop Changes list before committing. You can include
the raw UCI files in this development commit with their attribution, even
though the instructor does not require the datasets in the final submission.
