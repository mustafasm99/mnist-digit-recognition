
import numpy as np
from tensorflow.keras.datasets import mnist

from app.mathematics import one_hot_encode


def load_mnist():
    # Download/load the dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalize pixel values: 0-255 -> 0-1
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    # Flatten images: 28x28 -> 784
    x_train = x_train.reshape(-1, 784)
    x_test = x_test.reshape(-1, 784)

    # Transpose: samples become columns
    x_train = x_train.T
    x_test = x_test.T

    # Convert labels into one-hot vectors
    y_train = one_hot_encode(y_train, num_classes=10)
    y_test = one_hot_encode(y_test, num_classes=10)

    return x_train, y_train, x_test, y_test


def augment(X, rng, probability=0.8):
    """
    Randomly distort MNIST images so the network learns to handle real
    handwriting: small rotations, scaling, shear and shifts.

    X: array of shape (784, n). Returns a new array of the same shape.
    """

    import cv2

    images = X.T.reshape(-1, 28, 28)
    output = images.copy()

    for i in np.nonzero(rng.random(len(images)) < probability)[0]:

        angle = rng.uniform(-15, 15)
        scale = rng.uniform(0.85, 1.12)

        matrix = cv2.getRotationMatrix2D((14, 14), angle, scale)

        # Shear and translation
        matrix[0, 1] += rng.uniform(-0.2, 0.2)
        matrix[:, 2] += rng.uniform(-2, 2, size=2)

        output[i] = cv2.warpAffine(
            images[i], matrix, (28, 28),
            flags=cv2.INTER_LINEAR,
            borderValue=0
        )

    return output.reshape(-1, 784).T
