# ML From Scratch

A learning-focused portfolio project implementing fundamental machine learning algorithms with **Python and NumPy**. The goal is to understand the mathematics and mechanics behind each algorithm rather than calling a ready-made machine-learning estimator.

## Implemented algorithms

| Component | What is implemented | Status |
|---|---|---|
| Linear Regression | Half-MSE cost, batch gradient descent, prediction, convergence plot | Complete |
| Logistic Regression | Sigmoid, binary cross-entropy, gradient descent, probability and class prediction | Complete |
| K-Means | K-Means++ initialization, assignment/update steps, empty-cluster handling, inertia | Complete |
| Two-Layer Neural Network | Forward pass, tanh hidden activation, sigmoid output, backpropagation | Complete |
| Tiny Autograd Engine | Scalar computation graph and reverse-mode autodiff | Complete |

**Important:** The algorithms above are implemented directly in this repository. Scikit-learn is only an optional source for the built-in handwritten-digits dataset; it is not used to train the neural network.

## Project structure

```text
ml-from-scratch/
├── .github/workflows/tests.yml
├── data/                         # Put local CSV datasets here
├── src/ml_from_scratch/
│   ├── __init__.py
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── kmeans.py
│   ├── neural_network.py
│   └── micrograd.py
├── tests/
│   ├── test_linear_regression.py
│   ├── test_logistic_regression.py
│   ├── test_kmeans.py
│   ├── test_neural_network.py
│   └── test_micrograd.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Setup

Python 3.10 or newer is required.

```bash
git clone https://github.com/NotJeje/ml-from-scratch.git
cd ml-from-scratch

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install the project and development tools:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Optional dependency for the handwritten-digits dataset:

```bash
pip install -e ".[digits]"
```

## Run the demonstrations

Run modules from the repository root:

```bash
python -m ml_from_scratch.linear_regression
python -m ml_from_scratch.logistic_regression
python -m ml_from_scratch.kmeans
python -m ml_from_scratch.neural_network
```

The neural-network demo uses the 0-vs-1 subset of scikit-learn's built-in digits dataset. Install the optional `digits` dependency first.

## Heart disease CSV for Logistic Regression

The logistic-regression implementation is dataset-independent. To load a local numeric CSV, use:

```python
from ml_from_scratch.logistic_regression import gradient_descent, load_binary_csv

X, y = load_binary_csv("data/heart.csv", target_column="target")
```

Place your own legally obtained Kaggle/UCI CSV at `data/heart.csv`. The loader treats target value `0` as no disease and any positive target value as disease, which matches common Cleveland heart-disease dataset conventions. Check your dataset's target definition before using this conversion. The CSV must be numeric and complete: the UCI Cleveland file marks six rows with `?`, which have to be removed or imputed before loading.

**Scale the features before fitting.** The Cleveland columns live on very different scales (`age` 29–77, `chol` 126–564, `oldpeak` in tenths), and on the raw columns gradient descent does not converge: the loss rises instead of falling, the weights blow up and the predicted probabilities saturate to 0 or 1. Split first, then standardize with the *training* split's statistics only, so no information from the test set leaks into training:

```python
import numpy as np

rng = np.random.default_rng(42)
indices = rng.permutation(len(X))
split = int(0.8 * len(X))
X_train, X_test = X[indices[:split]], X[indices[split:]]
y_train, y_test = y[indices[:split]], y[indices[split:]]

mean, std = X_train.mean(axis=0), X_train.std(axis=0)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std   # the training statistics, applied to the test set

weights, bias, losses = gradient_descent(X_train, y_train, learning_rate=0.1, iterations=1_000)
```

The repository intentionally does not claim a single heart-disease accuracy number: the result depends on the split, and the split is yours to make. For orientation only — on the UCI Cleveland file with its six incomplete rows removed, this exact recipe gave a test accuracy between 0.80 and 0.87 on 60 held-out rows across three different split seeds. What the example is really testing is the pipeline: load, split, scale on train, fit, evaluate on test.

## Tests and code quality

```bash
python -m pytest -v
ruff check .
```

GitHub Actions runs the tests and Ruff lint check on every push and pull request.

## Mathematical notes

- **Linear Regression:** minimizes half mean-squared error using batch gradient descent.
- **Logistic Regression:** maps linear scores to probabilities with sigmoid and minimizes binary cross-entropy.
- **K-Means:** alternates between assigning each point to its nearest centroid and recomputing centroids.
- **Neural Network:** uses a tanh hidden layer, sigmoid output, binary cross-entropy, and backpropagation.
- **Autograd:** builds a scalar computation graph and applies the chain rule in reverse topological order.

## Limitations

- Linear regression currently supports one feature (one-dimensional `X`).
- Logistic regression and the neural network support binary classification, not multiclass classification.
- The implementations prioritize clarity and learning; they are not optimized for large datasets.
- Feature scaling, missing-value handling, hyperparameter search, and robust train/validation/test pipelines are left as explicit future improvements.
- K-Means can converge to a local optimum and may depend on initialization.
- Neural-network accuracy depends on initialization, architecture, learning rate, and training data.
- The heart-disease CSV loader expects numeric, complete columns. Categorical encoding and missing-value imputation must be handled before loading.

## Learning references

This project was developed alongside foundational study of linear models, gradient descent, classification, clustering, neural networks, and backpropagation. The tiny autograd engine is an educational exercise inspired by the ideas demonstrated in Andrej Karpathy's micrograd.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
