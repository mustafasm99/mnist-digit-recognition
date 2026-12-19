
import numpy as np

from app.activations import relu, relu_derivative


class DenseLayer:

    def __init__(
        self,
        input_size,
        output_size,
        activation="relu"
    ):

        self.weights = (
            np.random.randn(output_size, input_size)
            * np.sqrt(2.0 / input_size)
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

        if self.activation == "relu":
            self.output = relu(self.z)

        elif self.activation == "linear":
            self.output = self.z

        else:
            raise ValueError(
                f"Unsupported activation: {self.activation}"
            )

        return self.output

    def backward(self, grad_output):

        if self.activation == "relu":

            grad_z = (
                grad_output * relu_derivative(self.z)
            )

        elif self.activation == "linear":

            grad_z = grad_output

        self.dweights = grad_z @ self.inputs.T

        self.dbias = np.sum(
            grad_z,
            axis=1,
            keepdims=True
        )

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
