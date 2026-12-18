import numpy as np

from ml_from_scratch.micrograd import Value


def test_addition_and_multiplication_gradients():
    a = Value(2.0)
    b = Value(3.0)
    c = a * b + a
    c.backward()
    assert np.isclose(c.data, 8.0)
    assert np.isclose(a.grad, 4.0)
    assert np.isclose(b.grad, 2.0)


def test_tanh_gradient():
    x = Value(0.5)
    y = x.tanh()
    y.backward()
    assert np.isclose(x.grad, 1 - np.tanh(0.5) ** 2)
