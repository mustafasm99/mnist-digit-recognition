import numpy as np


class SGD:
    """
    Stochastic Gradient Descent optimizer, with optional momentum and L2
    weight decay.

    With momentum, each parameter keeps a running "velocity":
        v = momentum * v - learning_rate * gradient
        parameter += v
    which smooths noisy mini-batch gradients and speeds up training.

    Weight decay adds weight_decay * w to the gradient of every weight matrix
    (not the biases), which is L2 regularisation.
    """

    def __init__(self, learning_rate=0.01, momentum=0.0, weight_decay=0.0):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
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

            if self.weight_decay and name == "weights":
                gradient = gradient + self.weight_decay * parameter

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


class Adam:
    """
    Adam optimizer (Kingma & Ba, 2015).

    Keeps running averages of the gradient (m) and of its square (v), and
    scales each parameter's step by 1 / sqrt(v): every weight gets its own
    adaptive learning rate.
    """

    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        weight_decay=0.0
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.state = {}

    def update(self, parameters, gradients):

        for name in parameters:

            parameter = parameters[name]
            gradient = gradients[name]

            if self.weight_decay and name == "weights":
                gradient = gradient + self.weight_decay * parameter

            key = id(parameter)

            if key not in self.state:
                self.state[key] = [
                    np.zeros_like(parameter), np.zeros_like(parameter), 0
                ]

            m, v, t = self.state[key]
            t += 1
            self.state[key][2] = t

            m *= self.beta1
            m += (1 - self.beta1) * gradient

            v *= self.beta2
            v += (1 - self.beta2) * gradient * gradient

            m_hat = m / (1 - self.beta1 ** t)
            v_hat = v / (1 - self.beta2 ** t)

            parameter -= (
                self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            )

        return parameters
