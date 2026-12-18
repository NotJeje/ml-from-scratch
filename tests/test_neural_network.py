import numpy as np

from ml_from_scratch.neural_network import TwoLayerNeuralNetwork


def test_two_layer_network_learns_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    model = TwoLayerNeuralNetwork(
        input_size=2, hidden_size=8, learning_rate=0.3, random_state=7
    )
    history = model.train(X, y, epochs=5_000)
    assert history[-1] < history[0]
    assert np.mean(model.predict(X) == y) >= 0.99
