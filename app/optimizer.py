import numpy as np


class SGD:
    """
    Stochastic Gradient Descent optimizer, with optional momentum.

    With momentum, each parameter keeps a running "velocity":
        v = momentum * v - learning_rate * gradient
        parameter += v
    which smooths noisy mini-batch gradients and speeds up training.
    """

    def __init__(self, learning_rate=0.01, momentum=0.0):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocities = {}

    def update(self, parameters, gradients):
        """
        Update parameters using their gradients.

        parameters: dictionary of NumPy arrays
        gradients: dictionary of NumPy arrays
        """

        for name in parameters:

            parameter = parameters[name]
            gradient = gradients[name]

            if self.momentum == 0.0:
                parameter -= self.learning_rate * gradient
                continue

            key = id(parameter)

            velocity = self.velocities.get(key)
            if velocity is None:
                velocity = np.zeros_like(parameter)
                self.velocities[key] = velocity

            velocity *= self.momentum
            velocity -= self.learning_rate * gradient

            parameter += velocity

        return parameters
