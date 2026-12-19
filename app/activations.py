
import numpy as np


def relu(z):
    """
    ReLU activation function.

    f(z) = max(0, z)
    """
    return np.maximum(0, z)


def relu_derivative(z):
    """
    Derivative of ReLU.

    f'(z) = 1 if z > 0
            0 otherwise
    """
    return (z > 0).astype(np.float32)



def softmax(z):
    """
    Convert raw scores into probabilities.

    Input shape: (number_of_classes, batch_size)
    """

    # Numerical stability
    shifted = z - np.max(z, axis=0, keepdims=True)

    exp_values = np.exp(shifted)

    probabilities = exp_values / np.sum(
        exp_values,
        axis=0,
        keepdims=True
    )

    return probabilities


def sigmoid(z):
    """
    Logistic (sigmoid) activation function.

    f(z) = 1 / (1 + e^(-z))
    """
    # Clip to avoid overflow in exp for very negative inputs
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def sigmoid_derivative_from_output(a):
    """
    Derivative of the sigmoid, written in terms of its output a = f(z):

    f'(z) = f(z) * (1 - f(z)) = a * (1 - a)
    """
    return a * (1.0 - a)
