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
git clone YOUR_REPOSITORY_URL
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
from ml_from_scratch.logistic_regression import load_binary_csv

X, y = load_binary_csv("data/heart.csv", target_column="target")
```

Place your own legally obtained Kaggle/UCI CSV at `data/heart.csv`. The loader treats target value `0` as no disease and any positive target value as disease, which matches common Cleveland heart-disease dataset conventions. Check your dataset's target definition before using this conversion.

For a valid evaluation, split data into training and test sets before fitting. Fit any preprocessing (such as feature scaling and missing-value handling) on the training set only. The repository intentionally does not claim a heart-disease accuracy number because no particular dataset file and split are bundled.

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

This project is released under the MIT License. Add a `LICENSE` file with the standard MIT text before publishing if you choose to distribute it under that license.
