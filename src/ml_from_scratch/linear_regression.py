"""Univariate linear regression implemented with batch gradient descent."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _validate_xy(X: NDArray, y: NDArray) -> tuple[FloatArray, FloatArray]:
    """Validate and convert one-dimensional feature and target arrays."""
    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y, dtype=float)

    if X_array.ndim != 1 or y_array.ndim != 1:
        raise ValueError("X and y must be one-dimensional arrays.")
    if X_array.size == 0 or X_array.size != y_array.size:
        raise ValueError("X and y must have the same non-zero length.")
    if not np.all(np.isfinite(X_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError("X and y must contain only finite values.")
    return X_array, y_array


def compute_cost(X: NDArray, y: NDArray, w: float, b: float) -> float:
    """Return the half mean-squared error for y_hat = w * X + b."""
    X_array, y_array = _validate_xy(X, y)
    predictions = w * X_array + b
    return float(np.sum((predictions - y_array) ** 2) / (2 * X_array.size))


def gradient_descent(
    X: NDArray,
    y: NDArray,
    w: float = 0.0,
    b: float = 0.0,
    learning_rate: float = 0.01,
    iterations: int = 1_000,
) -> tuple[float, float, list[float]]:
    """Fit w and b using batch gradient descent; return parameters and cost history."""
    X_array, y_array = _validate_xy(X, y)
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if iterations <= 0:
        raise ValueError("iterations must be positive.")

    m = X_array.size
    costs: list[float] = []

    for _ in range(iterations):
        errors = (w * X_array + b) - y_array
        dw = float(np.dot(errors, X_array) / m)
        db = float(np.sum(errors) / m)
        w -= learning_rate * dw
        b -= learning_rate * db
        costs.append(compute_cost(X_array, y_array, w, b))

    return float(w), float(b), costs


def predict(X: NDArray, w: float, b: float) -> FloatArray:
    """Generate predictions for new one-dimensional feature values."""
    X_array = np.asarray(X, dtype=float)
    if X_array.ndim != 1:
        raise ValueError("X must be one-dimensional.")
    return w * X_array + b


def plot_convergence(cost_history: list[float]) -> None:
    """Display the cost history produced by gradient_descent."""
    import matplotlib.pyplot as plt

    if not cost_history:
        raise ValueError("cost_history cannot be empty.")
    plt.plot(cost_history, linewidth=2)
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.title("Linear Regression: Gradient Descent Convergence")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Run a small reproducible linear-regression demonstration."""
    X = np.array([1, 2, 3, 4, 5], dtype=float)
    y = np.array([2, 4, 6, 8, 10], dtype=float)
    w, b, costs = gradient_descent(X, y, learning_rate=0.01, iterations=1_000)
    print(f"w: {w:.4f}")
    print(f"b: {b:.4f}")
    print(f"Initial cost: {compute_cost(X, y, 0.0, 0.0):.6f}")
    print(f"Final cost: {costs[-1]:.8f}")
    plot_convergence(costs)


if __name__ == "__main__":
    main()
