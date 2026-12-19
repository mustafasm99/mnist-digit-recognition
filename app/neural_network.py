import json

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

        # The first layer with weights does not need the gradient with
        # respect to its input (nothing before it can learn).
        trainable_before = any(l.parameters() for l in self.layers)
        layer.first_trainable = (
            bool(layer.parameters()) and not trainable_before
        )

        self.layers.append(layer)

    def forward(self, inputs, training=False):

        """
        Forward propagation through all layers.

        training=True enables training-only behaviour (dropout).
        """

        output = inputs

        for layer in self.layers:

            layer.training = training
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

            if grad is None:
                break

    def update(self):

        """
        Update all network parameters.
        """

        if self.optimizer is None:
            raise ValueError("No optimizer configured")

        for layer in self.layers:

            parameters = layer.parameters()

            if parameters:
                self.optimizer.update(
                    parameters,
                    layer.gradients()
                )

    def predict(self, inputs, batch_size=1000):

        """
        Return predicted digit classes.
        """

        return np.argmax(self.predict_proba(inputs, batch_size), axis=0)

    def predict_proba(self, inputs, batch_size=1000):

        """
        Class probabilities, shape (10, n), computed in batches.
        """

        return np.concatenate(
            [
                self.forward(inputs[:, start:start + batch_size])
                for start in range(0, inputs.shape[1], batch_size)
            ],
            axis=1
        )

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

    def save(self, path):

        """
        Save the architecture and all weights in one .npz file.
        """

        arrays = {
            "architecture": np.array(
                json.dumps([layer.config() for layer in self.layers])
            )
        }

        for i, layer in enumerate(self.layers):
            for name, value in layer.parameters().items():
                arrays[f"layer{i}_{name}"] = value

        np.savez(path, **arrays)
