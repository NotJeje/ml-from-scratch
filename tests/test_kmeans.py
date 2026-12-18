import numpy as np
import pytest

from ml_from_scratch.kmeans import kmeans


def test_kmeans_finds_two_separated_groups():
    X = np.array([[-5.0, -5.0], [-5.1, -4.9], [5.0, 5.0], [5.1, 4.9]])
    centroids, labels, history = kmeans(X, k=2, random_state=3)
    assert centroids.shape == (2, 2)
    assert len(np.unique(labels)) == 2
    assert history[-1] <= history[0]


def test_kmeans_rejects_invalid_k():
    with pytest.raises(ValueError):
        kmeans(np.array([[1.0], [2.0]]), k=3)
