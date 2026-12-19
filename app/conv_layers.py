"""
Convolutional and pooling layers, implemented with NumPy only.

Data layout: (batch, channels, height, width).

The convolution uses the "im2col" technique: every k x k patch of the input
is copied into one row of a matrix, so the whole convolution becomes a single
matrix product (fast with NumPy's BLAS).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from app.layers import Layer, activation_backward, apply_activation


class Conv2D(Layer):
    """
    2-D convolution with stride 1 and optional zero padding.

    weights: (out_channels, in_channels, k, k)
    bias:    (out_channels,)
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        padding=0,
        activation="relu"
    ):

        fan_in = in_channels * kernel_size * kernel_size

        self.weights = (
            np.random.randn(out_channels, in_channels, kernel_size, kernel_size)
            * np.sqrt(2.0 / fan_in)
        ).astype(np.float32)

        self.bias = np.zeros(out_channels, dtype=np.float32)

        self.kernel_size = kernel_size
        self.padding = padding
        self.activation = activation

        self.dweights = None
        self.dbias = None

    def forward(self, inputs):

        p = self.padding
        k = self.kernel_size

        if p:
            inputs = np.pad(inputs, ((0, 0), (0, 0), (p, p), (p, p)))

        self.padded_shape = inputs.shape
        n, c, h, w = inputs.shape
        out_h, out_w = h - k + 1, w - k + 1

        # im2col: (n, c, out_h, out_w, k, k) -> (n * out_h * out_w, c * k * k)
        windows = sliding_window_view(inputs, (k, k), axis=(2, 3))
        self.cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(
            n * out_h * out_w, c * k * k
        )

        filters = self.weights.reshape(self.weights.shape[0], -1)

        z = self.cols @ filters.T + self.bias
        self.z = z.reshape(n, out_h, out_w, -1).transpose(0, 3, 1, 2)

        self.output = apply_activation(self.activation, self.z)

        return self.output

    def backward(self, grad_output):

        grad_z = activation_backward(
            self.activation, grad_output, self.z, self.output
        )

        n, f, out_h, out_w = grad_z.shape
        k = self.kernel_size

        # (n * out_h * out_w, f)
        grad_flat = grad_z.transpose(0, 2, 3, 1).reshape(-1, f)

        self.dweights = (grad_flat.T @ self.cols).reshape(self.weights.shape)
        self.dbias = grad_flat.sum(axis=0)

        if self.first_trainable:
            return None

        # col2im: send each patch gradient back to the pixels it came from
        filters = self.weights.reshape(f, -1)
        grad_cols = (grad_flat @ filters).reshape(
            n, out_h, out_w, self.padded_shape[1], k, k
        )

        grad_inputs = np.zeros(self.padded_shape, dtype=grad_z.dtype)

        for i in range(k):
            for j in range(k):
                grad_inputs[:, :, i:i + out_h, j:j + out_w] += (
                    grad_cols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
                )

        p = self.padding
        if p:
            grad_inputs = grad_inputs[:, :, p:-p, p:-p]

        return grad_inputs

    def parameters(self):
        return {"weights": self.weights, "bias": self.bias}

    def gradients(self):
        return {"weights": self.dweights, "bias": self.dbias}

    def config(self):
        out_channels, in_channels, k, _ = self.weights.shape
        return {
            "type": "conv",
            "in_channels": int(in_channels),
            "out_channels": int(out_channels),
            "kernel_size": int(k),
            "padding": int(self.padding),
            "activation": self.activation,
        }


class MaxPool2D(Layer):
    """
    Max pooling over non-overlapping size x size windows.

    The gradient flows only to the input that was the maximum of its window
    (split evenly if several inputs tie).
    """

    def __init__(self, size=2):
        self.size = size

    def forward(self, inputs):

        s = self.size
        n, c, h, w = inputs.shape

        self.input_shape = inputs.shape
        self.trimmed = (h // s * s, w // s * s)

        x = inputs[:, :, :self.trimmed[0], :self.trimmed[1]]
        blocks = x.reshape(n, c, h // s, s, w // s, s)

        out = blocks.max(axis=(3, 5))

        mask = blocks == out[:, :, :, None, :, None]
        self.mask = (mask / mask.sum(axis=(3, 5), keepdims=True)).astype(
            inputs.dtype
        )

        return out

    def backward(self, grad_output):

        n, c, h, w = self.input_shape
        s = self.size

        grad_blocks = self.mask * grad_output[:, :, :, None, :, None]

        grad_inputs = np.zeros(self.input_shape, dtype=grad_output.dtype)
        grad_inputs[:, :, :self.trimmed[0], :self.trimmed[1]] = (
            grad_blocks.reshape(n, c, self.trimmed[0], self.trimmed[1])
        )

        return grad_inputs

    def config(self):
        return {"type": "maxpool", "size": self.size}
