
import numpy as np

from app.activations import softmax
from app.losses import (
    cross_entropy,
    cross_entropy_gradient
)


class NeuralNetwork:

    def __init__(self, optimizer=None):

        self.layers = []

        self.optimizer = optimizer

        self.output = None
        self.loss = None

    def add(self, layer):

        """
        Add a layer to the network.
        """

        self.layers.append(layer)

    def forward(self, inputs):

        """
        Forward propagation through all layers.
        """

        output = inputs

        for layer in self.layers:

            output = layer.forward(output)

        # Apply Softmax to final layer
        self.output = softmax(output)

        return self.output

    def compute_loss(self, y_true):

        """
        Calculate prediction error.
        """

        self.loss = cross_entropy(
            y_true,
            self.output
        )

        return self.loss

    def backward(self, y_true):

        """
        Backpropagation through all layers.
        """

        grad = cross_entropy_gradient(
            y_true,
            self.output
        )

        # Reverse layer order
        for layer in reversed(self.layers):

            grad = layer.backward(grad)

    def update(self):

        """
        Update all network parameters.
        """

        if self.optimizer is None:
            raise ValueError("No optimizer configured")

        for layer in self.layers:

            self.optimizer.update(
                layer.parameters(),
                layer.gradients()
            )

    def predict(self, inputs):

        """
        Return predicted digit classes.
        """

        probabilities = self.forward(inputs)

        return np.argmax(probabilities, axis=0)

    def accuracy(self, y_true):

        """
        Calculate classification accuracy.
        """

        actual = np.argmax(y_true, axis=0)

        predicted = np.argmax(
            self.output,
            axis=0
        )

        return np.mean(actual == predicted)
