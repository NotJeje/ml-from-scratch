import numpy as np

from ml_from_scratch.logistic_regression import (
    accuracy_score,
    compute_cost,
    gradient_descent,
    predict,
    sigmoid,
)


def test_sigmoid_midpoint():
    assert np.isclose(sigmoid(np.array([0.0]))[0], 0.5)


def test_logistic_training_learns_separable_data():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    initial = compute_cost(X, y, np.zeros(1), 0.0)
    weights, bias, history = gradient_descent(X, y, learning_rate=0.2, iterations=1_000)
    assert history[-1] < initial
    assert accuracy_score(y, predict(X, weights, bias)) == 1.0
