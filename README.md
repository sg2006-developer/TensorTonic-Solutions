# TensorTonic Solutions

My from-scratch NumPy solutions to problems on [TensorTonic](https://tensortonic.com), a platform for implementing the core algorithms of machine learning yourself, without ML libraries. The platform syncs solutions to this repo automatically, one folder per problem.

![Python](https://img.shields.io/badge/python-3-blue)
![NumPy](https://img.shields.io/badge/NumPy-only-013243)
![Problems](https://img.shields.io/badge/problems-3-informational)

## Index by topic

| Topic | Problem | Solution | Core idea | Complexity |
|---|---|---|---|---|
| **Activation functions** | Sigmoid (NumPy) | [`sigmoid-numpy.py`](sigmoid-numpy/sigmoid-numpy.py) | σ(x) = 1 / (1 + e⁻ˣ), vectorised | O(n) |
| **Classical ML: linear models** | Logistic regression training | [`logistic-regression-training.py`](logistic-regression-training/logistic-regression-training.py) | Batch gradient descent on binary cross-entropy | O(steps · N · d) |
| **Sequence / NLP preprocessing** | Pad sequences | [`pad-sequences.py`](pad-sequences/pad-sequences.py) | Pre-fill a (batch, max_len) array, copy and truncate each row | O(batch · max_len) |

```mermaid
flowchart LR
    A[Activation functions] --> S[sigmoid-numpy]
    S -->|used inside| L[logistic-regression-training]
    C[Classical ML] --> L
    N[Sequence preprocessing] --> P[pad-sequences]
```

---

## Approaches

### Activation functions

#### Sigmoid (`sigmoid-numpy`)
**Task:** apply the logistic sigmoid element-wise to a scalar, list or array.

**Approach:**
1. Convert the input with `np.asarray(x, dtype=float)`, so lists and ints work and integer division can't happen.
2. Return `1 / (1 + np.exp(-x))`. The whole array is handled in one vectorised expression, with no Python loop.

**Notes:**
- Output lies in (0, 1). σ(0) = 0.5 and σ(−x) = 1 − σ(x).
- The derivative is σ(x)(1 − σ(x)), which is why the sigmoid is convenient for gradient descent.
- For very negative inputs (for example −1000), `np.exp(-x)` overflows to `inf`. NumPy prints a `RuntimeWarning`, but the result is still the correct 0.0. The stable version used in the logistic regression solution avoids the warning.

### Classical ML: linear models

#### Logistic regression training (`logistic-regression-training`)
**Task:** given `X` (N × d) and binary labels `y`, learn weights `w` and bias `b` with gradient descent. Returns `(w, b)`.

**Approach:**
1. Start with `w = 0` (d,) and `b = 0`.
2. Repeat `steps` times:
   - **Forward pass:** `z = X @ w + b`, then `p = σ(z)`.
   - **Gradients of the mean binary cross-entropy:** `∂L/∂w = Xᵀ(p − y) / N` and `∂L/∂b = mean(p − y)`. The neat `(p − y)` form comes from the sigmoid and the log-loss cancelling each other's derivatives.
   - **Update:** `w ← w − lr·∂L/∂w` and `b ← b − lr·∂L/∂b`.
3. The sigmoid is numerically stable. It uses `1/(1+e⁻ᶻ)` for z ≥ 0 and `eᶻ/(1+eᶻ)` for z < 0, so `exp` only ever sees non-positive arguments in the branch that's actually used.

**Notes:**
- This is full-batch gradient descent. Each step costs O(N·d).
- The loss is convex, so with a small enough `lr` it converges to the global optimum. On linearly separable data the weights keep growing, which is where regularisation would come in.
- A quick check on 200 linearly separable points (lr = 0.5, 500 steps) reached 100% training accuracy.
- Interview follow-ups: add L2 regularisation (`+ λw` to the gradient), mini-batch SGD, and early stopping on the loss.

### Sequence / NLP preprocessing

#### Pad sequences (`pad-sequences`)
**Task:** turn a list of variable-length sequences into a rectangular 2-D array. Pad short rows with `pad_value`, and truncate long rows to `max_len` (by default, the longest sequence).

**Approach:**
1. If `max_len` is `None`, find the longest sequence in one pass.
2. Pre-allocate `np.full((len(seqs), max_len), pad_value)`.
3. For each row, copy `seq[:max_len]` into the first `min(len(seq), max_len)` slots. This post-pads and post-truncates, like Keras' `padding="post", truncating="post"`.

**Notes:**
- It runs in O(batch · max_len) time and memory, and allocates once with no list concatenation.
- The array's dtype comes from `pad_value`. With the default `pad_value=0` the array is integer, so float sequences get truncated (`[[0.5, 1.5]]` becomes `[[0, 1]]`). This is fine for token IDs. For float data, pass `pad_value=0.0` or add `dtype=` to `np.full`.

---

## Running a solution locally

Each file defines a function with no side effects, so you can import it and call it:

```bash
pip install numpy
python -c "
import importlib.util
spec = importlib.util.spec_from_file_location('m', 'pad-sequences/pad-sequences.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print(m.pad_sequences([[1, 2, 3], [4]]))
"
```

The folder names contain hyphens, so they can't be imported with a normal `import` statement. Load them by path as shown, or paste the function into a REPL.

## Repository layout

```
TensorTonic-Solutions/
├── README.md
├── sigmoid-numpy/sigmoid-numpy.py
├── logistic-regression-training/logistic-regression-training.py
└── pad-sequences/pad-sequences.py
```

New problems land as `<problem-slug>/<problem-slug>.py` through the TensorTonic sync. Add a row to the index table above when one arrives.
