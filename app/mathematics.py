import numpy as np


def dot_product(a, b):
    return np.dot(a, b)


def linear_forward(x, weights, bias):
    return np.dot(weights, x) + bias


def normalize(data):
    return data.astype(np.float32) / 255.0


def flatten_image(image):
    return image.reshape(-1, 1)


def one_hot_encode(labels, num_classes=10):
    encoded = np.zeros(
        (num_classes, len(labels)),
        dtype=np.float32
    )

    encoded[labels, np.arange(len(labels))] = 1

    return encoded