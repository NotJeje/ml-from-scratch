"""Binary logistic regression implemented with NumPy and gradient descent."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _validate_data(X: NDArray, y: NDArray) -> tuple[FloatArray, FloatArray]:
    """Validate a feature matrix and binary target vector."""
    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y, dtype=float)
    if X_array.ndim != 2 or X_array.shape[0] == 0 or X_array.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D feature matrix.")
    if y_array.ndim != 1 or y_array.size != X_array.shape[0]:
        raise ValueError("y must be 1D and have one label per row in X.")
    if not np.all(np.isfinite(X_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError("X and y must contain only finite values.")
    if not np.all(np.isin(y_array, [0.0, 1.0])):
        raise ValueError("y must contain only binary labels: 0 and 1.")
    return X_array, y_array


def sigmoid(z: NDArray) -> FloatArray:
    """Compute the sigmoid function with clipping for numerical stability."""
    z_array = np.asarray(z, dtype=float)
    z_array = np.clip(z_array, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_array))


def compute_cost(X: NDArray, y: NDArray, weights: NDArray, bias: float) -> float:
    """Compute binary cross-entropy loss."""
    X_array, y_array = _validate_data(X, y)
    weights_array = np.asarray(weights, dtype=float)
    if weights_array.shape != (X_array.shape[1],):
        raise ValueError("weights must have one value per feature.")
    probabilities = sigmoid(X_array @ weights_array + bias)
    epsilon = 1e-15
    probabilities = np.clip(probabilities, epsilon, 1 - epsilon)
    loss = -np.mean(
        y_array * np.log(probabilities)
        + (1 - y_array) * np.log(1 - probabilities)
    )
    return float(loss)


def gradient_descent(
    X: NDArray,
    y: NDArray,
    learning_rate: float = 0.1,
    iterations: int = 1_000,
) -> tuple[FloatArray, float, list[float]]:
    """Train logistic regression; return weights, bias, and loss history."""
    X_array, y_array = _validate_data(X, y)
    if learning_rate <= 0 or iterations <= 0:
        raise ValueError("learning_rate and iterations must be positive.")

    m, n = X_array.shape
    weights = np.zeros(n, dtype=float)
    bias = 0.0
    losses: list[float] = []

    for _ in range(iterations):
        probabilities = sigmoid(X_array @ weights + bias)
        errors = probabilities - y_array
        dw = (X_array.T @ errors) / m
        db = float(np.sum(errors) / m)
        weights -= learning_rate * dw
        bias -= learning_rate * db
        losses.append(compute_cost(X_array, y_array, weights, bias))

    return weights, bias, losses


def predict_proba(X: NDArray, weights: NDArray, bias: float) -> FloatArray:
    """Return predicted probabilities for the positive class."""
    X_array = np.asarray(X, dtype=float)
    weights_array = np.asarray(weights, dtype=float)
    if X_array.ndim != 2 or weights_array.shape != (X_array.shape[1],):
        raise ValueError("X must be 2D and weights must match its feature count.")
    return sigmoid(X_array @ weights_array + bias)


def predict(
    X: NDArray, weights: NDArray, bias: float, threshold: float = 0.5
) -> NDArray[np.int64]:
    """Convert probabilities into class predictions using a threshold."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1.")
    return (predict_proba(X, weights, bias) >= threshold).astype(int)


def accuracy_score(y_true: NDArray, y_pred: NDArray) -> float:
    """Return the fraction of correct predictions."""
    truth = np.asarray(y_true)
    predictions = np.asarray(y_pred)
    if truth.shape != predictions.shape or truth.size == 0:
        raise ValueError("Inputs must have the same non-empty shape.")
    return float(np.mean(truth == predictions))


def load_binary_csv(path: str, target_column: str) -> tuple[FloatArray, FloatArray]:
    """Load a numeric binary-classification CSV using NumPy's genfromtxt."""
    import csv
    from pathlib import Path

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    with file_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or target_column not in reader.fieldnames:
            raise ValueError(f"CSV must contain target column '{target_column}'.")
        feature_columns = [name for name in reader.fieldnames if name != target_column]
        rows = list(reader)

    if not rows:
        raise ValueError("CSV contains no data rows.")
    try:
        X = np.array([[float(row[col]) for col in feature_columns] for row in rows])
        y_raw = np.array([float(row[target_column]) for row in rows])
    except (TypeError, ValueError) as exc:
        raise ValueError("CSV must contain numeric, non-missing values.") from exc

    # Common UCI/Kaggle Cleveland target is 0 = no disease, 1..4 = disease.
    y = (y_raw > 0).astype(float)
    return _validate_data(X, y)


def main() -> None:
    """Run logistic regression on a deterministic synthetic binary dataset."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(400, 2))
    true_weights = np.array([2.0, -1.5])
    probabilities = sigmoid(X @ true_weights)
    y = (rng.random(400) < probabilities).astype(float)

    weights, bias, losses = gradient_descent(X, y, learning_rate=0.2, iterations=2_000)
    predictions = predict(X, weights, bias)
    print(f"Accuracy: {accuracy_score(y, predictions):.3f}")
    print(f"Final loss: {losses[-1]:.4f}")


if __name__ == "__main__":
    main()
