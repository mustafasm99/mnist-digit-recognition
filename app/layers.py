import numpy as np

from app.activations import (
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative_from_output,
)


class Layer:
    """
    Base class for all layers.

    Every layer implements forward() and backward(). Layers with trainable
    weights also return them in parameters() / gradients(), which is what the
    optimizer updates.

    Attributes set by the network:
        training: True while training (used by Dropout).
        first_trainable: True for the first layer with weights; it does not
            need to compute the gradient with respect to its input.
    """

    training = False
    first_trainable = False

    def parameters(self):
        return {}

    def gradients(self):
        return {}

    def config(self):
        """Description used to save and rebuild the architecture."""
        raise NotImplementedError


def apply_activation(name, z):
    if name == "relu":
        return relu(z)
    if name == "sigmoid":
        return sigmoid(z)
    if name == "linear":
        return z
    raise ValueError(f"Unsupported activation: {name}")


def activation_backward(name, grad_output, z, output):
    """Multiply the incoming gradient by the activation's derivative."""
    if name == "relu":
        return grad_output * relu_derivative(z)
    if name == "sigmoid":
        return grad_output * sigmoid_derivative_from_output(output)
    if name == "linear":
        return grad_output
    raise ValueError(f"Unsupported activation: {name}")


class DenseLayer(Layer):
    """
    Fully connected layer.

    Data layout: one example per column, shape (features, batch).
    """

    def __init__(
        self,
        input_size,
        output_size,
        activation="relu"
    ):

        # He initialisation for ReLU, Xavier/Glorot for sigmoid
        scale = (
            np.sqrt(1.0 / input_size) if activation == "sigmoid"
            else np.sqrt(2.0 / input_size)
        )

        self.weights = (
            np.random.randn(output_size, input_size) * scale
        ).astype(np.float32)

        self.bias = np.zeros(
            (output_size, 1),
            dtype=np.float32
        )

        self.activation = activation

        self.inputs = None
        self.z = None
        self.output = None

        self.dweights = None
        self.dbias = None

    def forward(self, inputs):

        self.inputs = inputs

        self.z = self.weights @ inputs + self.bias

        self.output = apply_activation(self.activation, self.z)

        return self.output

    def backward(self, grad_output):

        grad_z = activation_backward(
            self.activation, grad_output, self.z, self.output
        )

        self.dweights = grad_z @ self.inputs.T

        self.dbias = np.sum(
            grad_z,
            axis=1,
            keepdims=True
        )

        if self.first_trainable:
            return None

        grad_inputs = self.weights.T @ grad_z

        return grad_inputs

    def parameters(self):

        return {
            "weights": self.weights,
            "bias": self.bias
        }

    def gradients(self):

        return {
            "weights": self.dweights,
            "bias": self.dbias
        }

    def config(self):
        return {
            "type": "dense",
            "input_size": int(self.weights.shape[1]),
            "output_size": int(self.weights.shape[0]),
            "activation": self.activation,
        }


class Dropout(Layer):
    """
    Inverted dropout: while training, each unit is set to zero with
    probability `rate` and the rest are scaled by 1 / (1 - rate), so nothing
    changes at test time.
    """

    def __init__(self, rate=0.5):
        self.rate = rate
        self.mask = None

    def forward(self, inputs):
        if not self.training or self.rate == 0:
            self.mask = None
            return inputs

        keep = 1.0 - self.rate
        self.mask = (
            (np.random.random_sample(inputs.shape) < keep) / keep
        ).astype(inputs.dtype)

        return inputs * self.mask

    def backward(self, grad_output):
        if self.mask is None:
            return grad_output
        return grad_output * self.mask

    def config(self):
        return {"type": "dropout", "rate": self.rate}


class Reshape(Layer):
    """
    Turns the (784, batch) column layout used by dense layers into the
    (batch, channels, height, width) image layout used by convolutions.
    """

    def __init__(self, shape=(1, 28, 28)):
        self.shape = tuple(shape)

    def forward(self, inputs):
        self.input_shape = inputs.shape
        return inputs.T.reshape((-1,) + self.shape)

    def backward(self, grad_output):
        return grad_output.reshape(grad_output.shape[0], -1).T

    def config(self):
        return {"type": "reshape", "shape": list(self.shape)}


class Flatten(Layer):
    """
    Turns (batch, channels, height, width) feature maps back into the
    (features, batch) column layout used by dense layers.
    """

    def forward(self, inputs):
        self.input_shape = inputs.shape
        return inputs.reshape(inputs.shape[0], -1).T

    def backward(self, grad_output):
        return grad_output.T.reshape(self.input_shape)

    def config(self):
        return {"type": "flatten"}
