# ANN Assignment 3 — Commit 02: training algorithms

This cumulative snapshot preserves all three files of Commit 01, byte for
byte. It adds `src/optimizers.py`, `tests/test_optimizers.py`, this document,
and `.gitignore` (to exclude Python caches, environments and notebook caches).

## Scope

Conversion of the mini-batch gradient descent, Adam, inverse-Hessian BFGS,
and Armijo backtracking routines from the Assignment 2 Octave MLP to NumPy.
Covers the training algorithms of Section 4, building on the network
implemented in Commit 01. Real datasets, tuning, cross-validation, metrics,
notebook, figures, reference models, and 30-repetition experiments are not
included yet.

- GD: theta <- theta - learning_rate * gradient, default batch size 32.
- Adam: bias-corrected first and second moments, beta1=0.9, beta2=0.999,
  epsilon=1e-8, default batch size 32.
- BFGS: full training gradient, identity initial inverse Hessian, Armijo
  backtracking (alpha0=1, rho=0.5, c1=1e-4, max_backtracks=30, min_alpha=1e-12).
  Inverse-Hessian updates use the rank-two form, O(P^2) memory and work.
  Invalid or insufficient curvature resets the inverse-Hessian approximation.
  Default gradient infinity-norm tolerance 1e-6 and relative step tolerance
  1e-10. No learning rate.
- `max_epochs` denotes the identical epoch-equivalent gradient budget for
  every algorithm, not the number of accepted BFGS iterations. GD and Adam
  count actual processed observations divided by training-set size. BFGS
  counts the initial full gradient and every evaluated line-search trial,
  even rejected trials; loss-only monitoring is not a gradient evaluation.
- The initial model and each completed epoch / accepted BFGS iteration
  are eligible for lowest unweighted validation cross-entropy selection.
  When class weights are supplied, training optimizes weighted CE, but
  validation uses the unweighted CE consistently for model selection.
  Class weights must be computed from training labels outside the optimizer.
- For BFGS, loss curves hold the last accepted iterate at costs of rejected
  trial evaluations. The elapsed time for rejected trials is sampled when
  their line search returns (not during each individual trial).
- A failed run keeps the best previously observed parameters and records
  status/cost. Mini-batch loss histories stop at the last complete epoch if
  a numerical failure occurs during an epoch.

## Test locally

Python 3 and NumPy are required. Run the following in the repository root:

```bash
python -m pip install numpy
python -B -m unittest discover -s tests -p test_optimizers.py -v
python -B -m unittest discover -s tests -v
```

The optimizer suite checks known GD and Adam steps, Armijo backtracking, BFGS
budget accounting, reproducibility, best validation model selection, early
stopping, synthetic learning, and a smoke test of all 18 architecture/task/
algorithm combinations with class weighting. These are development tests,
not measured results on Bank or Cardiotocography.

## API usage

```python
import numpy as np
from src.network import architecture_layers, init_params
from src.optimizers import train_gradient_descent, train_adam, train_bfgs

rng = np.random.default_rng(42)
X = rng.normal(size=(64, 4))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
layers = architecture_layers(4, "A", "binary")
theta0 = init_params(layers, seed=42)
opts = {"max_epochs": 10, "batch_size": 32, "seed": 42}
for trainer in (train_gradient_descent, train_adam, train_bfgs):
    theta, history = trainer(theta0, layers, X[:48], y[:48],
                             X[48:], y[48:], "binary", opts)
    print(trainer.__name__, history["best_val_loss"],
          history["n_evals"], history["status"])
```

Each trainer returns `(theta_best, history)`. History contains loss and elapsed
time curves, accepted flags, best validation loss and cost, consumed budget,
gradient calls, update/iteration count, final status, elapsed time and failure
flags. Defaults are for development, not final tuned hyperparameters.

## Git

Extract the cumulative ZIP outside the repository first, then merge its
contents into the repository that already contains Commit 01. Never delete
the .git folder or unrelated teammate files. Only stage the new files,
inspect the diff, and commit on your agreed group branch:

```bash
git add .gitignore src/optimizers.py tests/test_optimizers.py docs/optimizers_commit_02.md
git diff --cached --stat
git commit -m "feat: implement GD, Adam and BFGS training algorithms"
```

This modular structure is temporary; the final assignment requires only
`ann_lib.py` and the executed `main_assignment3.ipynb` as code deliverables.
