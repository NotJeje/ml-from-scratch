import numpy as np
import pytest

from ml_from_scratch.linear_regression import compute_cost, gradient_descent, predict


def test_compute_cost_initial():
    X = np.array([1, 2, 3, 4, 5])
    y = np.array([2, 4, 6, 8, 10])
    assert np.isclose(compute_cost(X, y, 0, 0), 22.0)


def test_gradient_descent_reduces_cost_and_learns_line():
    X = np.arange(1, 6, dtype=float)
    y = 2 * X
    w, b, history = gradient_descent(X, y, learning_rate=0.01, iterations=2_000)
    assert history[-1] < history[0]
    assert np.isclose(w, 2.0, atol=0.03)
    assert np.isclose(b, 0.0, atol=0.1)


def test_predict():
    np.testing.assert_allclose(predict(np.array([2, 3]), 2, 1), [5,  7])


def test_rejects_mismatched_data():
    with pytest.raises(ValueError):
        compute_cost([1, 2], [1], 0, 0)
