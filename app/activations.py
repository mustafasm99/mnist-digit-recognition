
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
