"""K-Means clustering implemented from scratch with NumPy."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _validate_X(X: NDArray) -> FloatArray:
    """Validate a non-empty two-dimensional numeric dataset."""
    array = np.asarray(X, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")
    if not np.all(np.isfinite(array)):
        raise ValueError("X must contain only finite values.")
    return array


def _initialize_centroids(
    X: FloatArray, k: int, rng: np.random.Generator
) -> FloatArray:
    """Initialize centroids using the K-Means++ strategy."""
    centroids = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        distances = np.min(
            np.stack([np.sum((X - center) ** 2, axis=1) for center in centroids]),
            axis=0,
        )
        total = distances.sum()
        if total == 0:
            candidate = X[rng.integers(len(X))]
        else:
            candidate = X[rng.choice(len(X), p=distances / total)]
        centroids.append(candidate)
    return np.asarray(centroids, dtype=float)


def kmeans(
    X: NDArray,
    k: int,
    max_iterations: int = 300,
    tolerance: float = 1e-4,
    random_state: int | None = 42,
) -> tuple[FloatArray, NDArray[np.int64], list[float]]:
    """Cluster rows of X; return centroids, labels, and inertia history."""
    X_array = _validate_X(X)
    if not 1 <= k <= len(X_array):
        raise ValueError("k must be between 1 and the number of samples.")
    if max_iterations <= 0 or tolerance < 0:
        raise ValueError("max_iterations must be positive and tolerance non-negative.")

    rng = np.random.default_rng(random_state)
    centroids = _initialize_centroids(X_array, k, rng)
    history: list[float] = []

    for _ in range(max_iterations):
        distances = np.sum(
            (X_array[:, None, :] - centroids[None, :, :]) ** 2, axis=2
        )
        labels = np.argmin(distances, axis=1)
        new_centroids = centroids.copy()

        for cluster_id in range(k):
            members = X_array[labels == cluster_id]
            if len(members):
                new_centroids[cluster_id] = members.mean(axis=0)
            else:
                # Re-seed an empty cluster at the point currently farthest
                # from its assigned centroid.
                assigned_distances = distances[np.arange(len(X_array)), labels]
                new_centroids[cluster_id] = X_array[np.argmax(assigned_distances)]

        updated_distances = np.sum(
            (X_array - new_centroids[labels]) ** 2, axis=1
        )
        history.append(float(updated_distances.sum()))
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift <= tolerance:
            break

    final_distances = np.sum(
        (X_array[:, None, :] - centroids[None, :, :]) ** 2, axis=2
    )
    labels = np.argmin(final_distances, axis=1)
    return centroids, labels.astype(int), history


def main() -> None:
    """Run K-Means on three reproducible synthetic clusters."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(7)
    X = np.vstack(
        [
            rng.normal(loc=(-3, -2), scale=0.6, size=(100, 2)),
            rng.normal(loc=(0, 3), scale=0.6, size=(100, 2)),
            rng.normal(loc=(3, -1), scale=0.6, size=(100, 2)),
        ]
    )
    centroids, labels, history = kmeans(X, k=3)
    plt.scatter(X[:, 0], X[:, 1], c=labels, s=25)
    plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=180, edgecolor="black")
    plt.title("K-Means Clustering")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.show()
    print(f"Final inertia: {history[-1]:.3f}")


if __name__ == "__main__":
    main()
