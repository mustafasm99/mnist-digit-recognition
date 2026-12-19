
import numpy as np

from app.layers import DenseLayer
from app.neural_network import NeuralNetwork


def load_model(model, path="mnist_model.npz"):
    """
    Restore trained weights and biases into an existing model.
    """

    saved_parameters = np.load(path)

    for i, layer in enumerate(model.layers):
        layer.weights[...] = saved_parameters[f"W{i}"]
        layer.bias[...] = saved_parameters[f"b{i}"]

    saved_parameters.close()

    return model


def predict_image(model, image):
    """
    Predict a single image.

    image shape: (784, 1)
    """

    probabilities = model.forward(image)

    predicted_digit = int(np.argmax(probabilities, axis=0)[0])

    confidence = float(probabilities[predicted_digit, 0])

    return predicted_digit, confidence, probabilities


def build_model(path="mnist_model.npz"):
    """
    Recreate the network from the saved weights (any number of layers)
    and load them. Hidden layers use ReLU, the output layer is linear.
    """

    with np.load(path) as saved:
        count = len([k for k in saved.files if k.startswith("W")])
        shapes = [saved[f"W{i}"].shape for i in range(count)]

    model = NeuralNetwork()

    for i, (outputs, inputs) in enumerate(shapes):
        activation = "linear" if i == count - 1 else "relu"
        model.add(DenseLayer(inputs, outputs, activation=activation))

    return load_model(model, path)
