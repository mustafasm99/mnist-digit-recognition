import json

import numpy as np

from app.conv_layers import Conv2D, MaxPool2D
from app.layers import DenseLayer, Dropout, Flatten, Reshape
from app.neural_network import NeuralNetwork


def layer_from_config(config):
    """Create an (untrained) layer from its saved description."""

    kind = config["type"]

    if kind == "dense":
        return DenseLayer(
            config["input_size"], config["output_size"], config["activation"]
        )
    if kind == "conv":
        return Conv2D(
            config["in_channels"],
            config["out_channels"],
            config["kernel_size"],
            padding=config["padding"],
            activation=config["activation"],
        )
    if kind == "maxpool":
        return MaxPool2D(config["size"])
    if kind == "dropout":
        return Dropout(config["rate"])
    if kind == "reshape":
        return Reshape(config["shape"])
    if kind == "flatten":
        return Flatten()

    raise ValueError(f"Unknown layer type: {kind}")


def load_model(model, path="mnist_model.npz"):
    """
    Restore trained weights into an existing model.

    Supports the original format (W0, b0, W1, b1, ... for dense layers) and
    the format written by NeuralNetwork.save (layer{i}_weights, ...).
    """

    with np.load(path) as saved:

        if "architecture" in saved.files:
            for i, layer in enumerate(model.layers):
                for name, value in layer.parameters().items():
                    value[...] = saved[f"layer{i}_{name}"]
        else:
            for i, layer in enumerate(model.layers):
                layer.weights[...] = saved[f"W{i}"]
                layer.bias[...] = saved[f"b{i}"]

    return model


def build_model(path="mnist_model.npz"):
    """
    Recreate the network stored in `path` and load its weights.

    Old files only hold dense layers (W0, b0, ...): hidden layers use ReLU
    and the output layer is linear.
    """

    model = NeuralNetwork()

    with np.load(path) as saved:

        if "architecture" in saved.files:
            for config in json.loads(str(saved["architecture"])):
                model.add(layer_from_config(config))
        else:
            count = len([k for k in saved.files if k.startswith("W")])
            shapes = [saved[f"W{i}"].shape for i in range(count)]

            for i, (outputs, inputs) in enumerate(shapes):
                activation = "linear" if i == count - 1 else "relu"
                model.add(DenseLayer(inputs, outputs, activation=activation))

    return load_model(model, path)


def predict_image(model, image):
    """
    Predict a single image.

    image shape: (784, 1)
    """

    probabilities = model.forward(image)

    predicted_digit = int(np.argmax(probabilities, axis=0)[0])

    confidence = float(probabilities[predicted_digit, 0])

    return predicted_digit, confidence, probabilities
