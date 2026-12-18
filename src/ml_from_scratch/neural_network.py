"""A small two-layer binary neural network implemented with NumPy."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def sigmoid(z: NDArray) -> FloatArray:
    """Numerically stable sigmoid activation."""
    z_array = np.clip(np.asarray(z, dtype=float), -500, 500)
    return 1.0 / (1.0 + np.exp(-z_array))


class TwoLayerNeuralNetwork:
    """Fully connected input-hidden-output network for binary classification."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 16,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ) -> None:
        if min(input_size, hidden_size) <= 0 or learning_rate <= 0:
            raise ValueError("Layer sizes and learning_rate must be positive.")
        rng = np.random.default_rng(random_state)
        self.W1 = rng.normal(0, np.sqrt(2 / input_size), (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = rng.normal(0, np.sqrt(1 / hidden_size), (hidden_size, 1))
        self.b2 = np.zeros((1, 1))
        self.learning_rate = learning_rate
        self.loss_history: list[float] = []

    def forward(self, X: NDArray) -> tuple[FloatArray, dict[str, FloatArray]]:
        """Run the forward pass and return probabilities plus cached values."""
        X_array = np.asarray(X, dtype=float)
        if X_array.ndim != 2 or X_array.shape[1] != self.W1.shape[0]:
            raise ValueError("X must be 2D with the configured input feature count.")
        Z1 = X_array @ self.W1 + self.b1
        A1 = np.tanh(Z1)
        Z2 = A1 @ self.W2 + self.b2
        A2 = sigmoid(Z2)
        return A2, {"X": X_array, "Z1": Z1, "A1": A1, "A2": A2}

    @staticmethod
    def compute_loss(y: NDArray, probabilities: NDArray) -> float:
        """Compute binary cross-entropy loss."""
        y_array = np.asarray(y, dtype=float).reshape(-1, 1)
        p = np.clip(np.asarray(probabilities, dtype=float), 1e-15, 1 - 1e-15)
        if y_array.shape != p.shape:
            raise ValueError("y and probabilities must have matching sample counts.")
        return float(-np.mean(y_array * np.log(p) + (1 - y_array) * np.log(1 - p)))

    def train(self, X: NDArray, y: NDArray, epochs: int = 2_000) -> list[float]:
        """Train using full-batch backpropagation and gradient descent."""
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=float).reshape(-1, 1)
        if X_array.ndim != 2 or X_array.shape[0] != y_array.shape[0]:
            raise ValueError("X must be 2D and y must contain one label per row.")
        if not np.all(np.isin(y_array, [0.0, 1.0])) or epochs <= 0:
            raise ValueError("y must be binary and epochs must be positive.")

        self.loss_history = []
        m = X_array.shape[0]
        for _ in range(epochs):
            probabilities, cache = self.forward(X_array)
            loss = self.compute_loss(y_array, probabilities)
            self.loss_history.append(loss)

            dZ2 = probabilities - y_array
            dW2 = cache["A1"].T @ dZ2 / m
            db2 = np.sum(dZ2, axis=0, keepdims=True) / m
            dA1 = dZ2 @ self.W2.T
            dZ1 = dA1 * (1 - cache["A1"] ** 2)
            dW1 = cache["X"].T @ dZ1 / m
            db1 = np.sum(dZ1, axis=0, keepdims=True) / m

            self.W2 -= self.learning_rate * dW2
            self.b2 -= self.learning_rate * db2
            self.W1 -= self.learning_rate * dW1
            self.b1 -= self.learning_rate * db1

        return self.loss_history

    def predict_proba(self, X: NDArray) -> FloatArray:
        """Return positive-class probabilities."""
        probabilities, _ = self.forward(X)
        return probabilities.ravel()

    def predict(self, X: NDArray, threshold: float = 0.5) -> NDArray[np.int64]:
        """Return binary predictions."""
        if not 0 < threshold < 1:
            raise ValueError("threshold must be strictly between 0 and 1.")
        return (self.predict_proba(X) >= threshold).astype(int)


def load_digits_zero_one() -> tuple[FloatArray, NDArray[np.int64]]:
    """Load and normalize handwritten digits 0 and 1 (optional scikit-learn)."""
    try:
        from sklearn.datasets import load_digits
    except ImportError as exc:
        raise ImportError(
            "Install the optional dataset dependency with: pip install -e '.[digits]'"
        ) from exc

    digits = load_digits()
    mask = np.isin(digits.target, [0, 1])
    X = digits.data[mask].astype(float) / 16.0
    y = digits.target[mask].astype(int)
    return X, y


def main() -> None:
    """Train the network on the 0-vs-1 subset of the digits dataset."""
    import matplotlib.pyplot as plt

    X, y = load_digits_zero_one()
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X))
    split = int(0.8 * len(X))
    train_idx, test_idx = indices[:split], indices[split:]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    model = TwoLayerNeuralNetwork(
    input_size=X.shape[1],
    hidden_size=32,
    learning_rate=0.1,
)
    model.train(X_train, y_train, epochs=1_500)
    accuracy = np.mean(model.predict(X_test) == y_test)
    print(f"Test accuracy (digits 0 vs 1): {accuracy:.3f}")

    plt.plot(model.loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy")
    plt.title("Two-Layer Neural Network Training Loss")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
