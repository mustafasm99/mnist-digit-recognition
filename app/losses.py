
import numpy as np


def cross_entropy(y_true, y_pred):

    epsilon = 1e-12

    y_pred = np.clip(
        y_pred,
        epsilon,
        1.0 - epsilon
    )

    loss = -np.sum(
        y_true * np.log(y_pred),
        axis=0
    )

    return np.mean(loss)


def cross_entropy_gradient(y_true, y_pred):
    """
    Gradient of Softmax + Cross Entropy.

    Returns dZ for the output layer.
    """

    batch_size = y_true.shape[1]

    return (y_pred - y_true) / batch_size
