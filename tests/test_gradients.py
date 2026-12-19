"""
Gradient checking for every layer and for whole networks.

For each parameter θ_i, the gradient computed by backpropagation is compared
with the numerical approximation recommended in the assignment:

    g_i(θ) ≈ (J(θ + ε·e_i) − J(θ − ε·e_i)) / (2ε)

All checks run in float64 so that rounding does not hide real errors.

Run:  python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.activations import relu, sigmoid, softmax  # noqa: E402
from app.conv_layers import Conv2D, MaxPool2D  # noqa: E402
from app.layers import DenseLayer, Dropout, Flatten, Reshape  # noqa: E402
from app.losses import cross_entropy  # noqa: E402
from app.mathematics import one_hot_encode  # noqa: E402
from app.neural_network import NeuralNetwork  # noqa: E402
from app.optimizer import SGD, Adam  # noqa: E402

EPSILON = 1e-5
TOLERANCE = 1e-6


def to_float64(layer):
    for name in ("weights", "bias"):
        if hasattr(layer, name):
            setattr(layer, name, getattr(layer, name).astype(np.float64))
    return layer


def numerical_gradient(loss, array, indices=None):
    """Central-difference estimate of d loss / d array (in place)."""
    grad = np.zeros_like(array)
    if indices is None:
        indices = list(np.ndindex(array.shape))
    for index in indices:
        original = array[index]
        array[index] = original + EPSILON
        plus = loss()
        array[index] = original - EPSILON
        minus = loss()
        array[index] = original
        grad[index] = (plus - minus) / (2 * EPSILON)
    return grad


def relative_error(analytic, numeric):
    return np.max(
        np.abs(analytic - numeric)
        / np.maximum(np.abs(analytic) + np.abs(numeric), 1e-8)
    )


class LayerGradientTest(unittest.TestCase):
    """Checks a single layer with the scalar loss J = sum(output * R)."""

    def setUp(self):
        np.random.seed(0)

    def check_layer(self, layer, x):
        to_float64(layer)
        out = layer.forward(x)
        weights_r = np.random.randn(*out.shape)

        def loss():
            return float(np.sum(layer.forward(x) * weights_r))

        layer.forward(x)
        grad_x = layer.backward(weights_r)

        # Gradient with respect to the input
        numeric_x = numerical_gradient(loss, x)
        self.assertLess(relative_error(grad_x, numeric_x), TOLERANCE)

        # Gradient with respect to every parameter
        analytic = {k: v.copy() for k, v in layer.gradients().items()}
        for name, value in layer.parameters().items():
            numeric = numerical_gradient(loss, value)
            self.assertLess(
                relative_error(analytic[name], numeric), TOLERANCE, name
            )

    def test_dense_relu(self):
        self.check_layer(DenseLayer(7, 5, "relu"), np.random.randn(7, 4))

    def test_dense_sigmoid(self):
        self.check_layer(DenseLayer(7, 5, "sigmoid"), np.random.randn(7, 4))

    def test_dense_linear(self):
        self.check_layer(DenseLayer(7, 5, "linear"), np.random.randn(7, 4))

    def test_conv_valid(self):
        self.check_layer(Conv2D(2, 3, 3, padding=0, activation="relu"),
                         np.random.randn(2, 2, 6, 6))

    def test_conv_padding(self):
        self.check_layer(Conv2D(2, 3, 3, padding=1, activation="linear"),
                         np.random.randn(2, 2, 5, 5))

    def test_conv_sigmoid(self):
        self.check_layer(Conv2D(1, 2, 3, activation="sigmoid"),
                         np.random.randn(2, 1, 5, 5))

    def test_maxpool(self):
        # Odd size: the last row/column is dropped and gets zero gradient
        self.check_layer(MaxPool2D(2), np.random.randn(2, 3, 5, 5))

    def test_reshape_and_flatten(self):
        self.check_layer(Reshape((1, 4, 4)), np.random.randn(16, 3))
        self.check_layer(Flatten(), np.random.randn(3, 2, 2, 2))

    def test_dropout_uses_same_mask_forward_and_backward(self):
        layer = Dropout(0.5)
        layer.training = True
        x = np.random.randn(10, 6)
        out = layer.forward(x)
        mask = layer.mask
        np.testing.assert_allclose(out, x * mask)
        grad = layer.backward(np.ones_like(x))
        np.testing.assert_allclose(grad, mask)

        # At test time dropout does nothing
        layer.training = False
        np.testing.assert_allclose(layer.forward(x), x)


class ActivationTest(unittest.TestCase):

    def test_values(self):
        z = np.array([[-2.0, 0.0, 3.0]])
        np.testing.assert_allclose(relu(z), [[0, 0, 3]])
        np.testing.assert_allclose(sigmoid(np.array([0.0])), [0.5])
        p = softmax(np.random.randn(10, 5))
        np.testing.assert_allclose(p.sum(axis=0), np.ones(5))

    def test_softmax_is_stable(self):
        p = softmax(np.array([[1000.0], [0.0]]))
        self.assertTrue(np.all(np.isfinite(p)))


class NetworkGradientTest(unittest.TestCase):
    """End to end: softmax + cross-entropy + backpropagation through a
    whole network, checked on randomly chosen weights of every layer."""

    def check_network(self, model, x, labels, samples=25):
        for layer in model.layers:
            to_float64(layer)
        y = one_hot_encode(labels, 10).astype(np.float64)

        model.forward(x, training=False)
        model.backward(y)
        analytic = [
            {k: v.copy() for k, v in layer.gradients().items()}
            for layer in model.layers
        ]

        def loss():
            return float(cross_entropy(y, model.forward(x)))

        rng = np.random.default_rng(1)
        for i, layer in enumerate(model.layers):
            for name, value in layer.parameters().items():
                flat = rng.choice(value.size, min(samples, value.size),
                                  replace=False)
                indices = [np.unravel_index(f, value.shape) for f in flat]
                numeric = numerical_gradient(loss, value, indices)
                for index in indices:
                    self.assertLess(
                        relative_error(analytic[i][name][index],
                                       numeric[index]),
                        TOLERANCE,
                        f"layer {i} {name} {index}",
                    )

    def test_mlp(self):
        np.random.seed(2)
        model = NeuralNetwork()
        model.add(DenseLayer(784, 16, "relu"))
        model.add(DenseLayer(16, 12, "sigmoid"))
        model.add(DenseLayer(12, 10, "linear"))
        x = np.random.rand(784, 5)
        self.check_network(model, x, np.array([0, 3, 9, 1, 5]))

    def test_cnn(self):
        np.random.seed(3)
        model = NeuralNetwork()
        model.add(Reshape((1, 28, 28)))
        model.add(Conv2D(1, 3, 5, activation="relu"))
        model.add(MaxPool2D(2))
        model.add(Conv2D(3, 4, 3, padding=1, activation="relu"))
        model.add(MaxPool2D(2))
        model.add(Flatten())
        model.add(DenseLayer(4 * 6 * 6, 10, "linear"))
        x = np.random.rand(784, 3)
        self.check_network(model, x, np.array([7, 2, 4]))


class OptimizerTest(unittest.TestCase):
    """Both optimizers must minimise a simple quadratic f(w) = |w - 3|^2."""

    def minimise(self, optimizer, steps=500):
        w = np.zeros(4)
        for _ in range(steps):
            optimizer.update({"weights": w}, {"weights": 2 * (w - 3)})
        return w

    def test_sgd(self):
        np.testing.assert_allclose(self.minimise(SGD(0.1)), 3, atol=1e-6)

    def test_sgd_momentum(self):
        np.testing.assert_allclose(
            self.minimise(SGD(0.05, momentum=0.9)), 3, atol=1e-6
        )

    def test_adam(self):
        np.testing.assert_allclose(
            self.minimise(Adam(0.05), steps=2000), 3, atol=1e-3
        )


if __name__ == "__main__":
    unittest.main()
