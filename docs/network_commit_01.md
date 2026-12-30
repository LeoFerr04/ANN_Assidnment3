# ANN Assignment 3 — Commit 01: classification network

## Scope

This is Leonardo's initial development commit on `feat/neural-network`.
It covers the network part of Step 5 and Section 3. It does not include
optimizers, the experiment runner, real datasets, preprocessing or evaluation
metrics. Those are subsequent commits or the other group member's modules.

The implementation converts the general MLP from Assignment 2's `ann_lib.m`:
`ann_init_theta`, `ann_architecture_layers`, `ann_objective_batch`,
`mlp_deep_predict` and `mlp_deep_loss_gradient`. It retains the feed-forward
structure, tanh, Glorot uniform, zero biases, (fan_out, fan_in) weight matrices,
column-major parameter packing and layer-wise backpropagation. It replaces
the linear output and MSE with sigmoid/binary CE or softmax/categorical CE,
computed directly from logits, and adds optional class weights. No external
learning framework is used.

## Setup and tests

Extract the ZIP into the existing group repository root. Do not copy it over
your colleague's files. The archive has only the three files for this commit.

Install NumPy if needed:

```bash
python -m pip install numpy
```

From the repository root:

```bash
python -m unittest discover -s tests -p test_network.py -v
```

This suite uses NumPy and Python's built-in unittest. It checks every parameter
of all six architecture/task configurations with reproducible synthetic inputs,
both unweighted and weighted, and prints maximum componentwise relative,
absolute and global L2 relative errors. No real dataset is required.

The absolute and L2 tolerances are stricter than the componentwise relative
tolerance, because very small components may amplify floating-point
cancellation. Maximum componentwise error is still explicitly reported.
The default finite-difference perturbation is 1e-5, with a denominator floor
of 1e-8. Use these checks alongside the assignment's final notebook results.

## API contract

- `X`: NumPy array (n_samples, n_features), float64.
- `Y`: 0-based class ID vector (n_samples,), with 0/1 for Bank and
  0/1/2 for CTG (original NSP 1/2/3 mapped to 0/1/2 by preprocessing).
- `task`: "binary" or "multiclass".
- `theta`: one-dimensional float64 parameter vector.
- `layers`: layer widths including input and output.
- `predict_proba`: positive-class probability vector (n,) for binary;
  (n, K) probability matrix for multiclass.
- `class_weights`: optional positive array (2,) or (K,) supplied by
  the data module; no calculation from validation/test. Weighted loss is
  the mean of per-observation weighted CE, without batch-wise re-normalization.

```python
import numpy as np
from src.network import (
    architecture_layers, init_params, count_params, loss,
    loss_grad, predict_proba, gradient_check,
)

X = np.random.default_rng(42).normal(size=(9, 21))
y = np.arange(9) % 3
layers = architecture_layers(21, "C", "multiclass")
theta = init_params(layers, seed=42)
print(count_params(layers))  # 1243
value, grad = loss_grad(theta, layers, X, y, "multiclass")
probabilities = predict_proba(theta, layers, X, "multiclass")
print(gradient_check(theta, layers, X, y, "multiclass"))
```

## Git

Run the following only from the actual group repository. If the branch
already exists, switch to it rather than creating it again.

```bash
git switch feat/neural-network
# If it does not exist: git switch -c feat/neural-network
git status
python -m unittest discover -s tests -p test_network.py -v
git add src/network.py tests/test_network.py docs/network_commit_01.md
git diff --cached --stat
git commit -m "feat: implement classification MLP and gradient verification"
git push -u origin feat/neural-network
```

Do not add the entire repository with `git add .` if it contains other
unrelated changes. The above paths avoid changes to your colleague's modules.

## Next steps

1. Implement GD, Adam, BFGS and its line search in `src/optimizers.py`,
   using the same loss/gradient interfaces.
2. Implement tuning, experiment runners and safeguards in `src/experiments.py`.
3. Integrate with the data and evaluation functions produced by the colleague.
4. Record the six gradient verification results and subsequent experiments
   in the final notebook and combine library functions into `ann_lib.py`.

The temporary modular development layout and tests are not the required
final submission layout; the instructor requires exactly two code files:
`ann_lib.py` and executed `main_assignment3.ipynb`.
