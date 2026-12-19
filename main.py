import math
import time

import numpy as np

from app.dataset import augment, load_mnist
from app.layers import DenseLayer
from app.neural_network import NeuralNetwork
from app.optimizer import SGD
from app.trainer import train_epoch, evaluate


# Reproducibility
np.random.seed(42)
rng = np.random.default_rng(42)


# 1. Load real MNIST data
print("Loading MNIST dataset...")

X_train, Y_train, X_test, Y_test = load_mnist()

print("Training images:", X_train.shape)
print("Training labels:", Y_train.shape)
print("Testing images:", X_test.shape)
print("Testing labels:", Y_test.shape)


# 2. Configure hyperparameters
learning_rate = 0.02
momentum = 0.9
batch_size = 64
epochs = 20


# 3. Create optimizer
optimizer = SGD(learning_rate=learning_rate, momentum=momentum)


# 4. Create neural network
model = NeuralNetwork(optimizer=optimizer)

model.add(
    DenseLayer(784, 256, activation="relu")
)

model.add(
    DenseLayer(256, 128, activation="relu")
)

model.add(
    DenseLayer(128, 10, activation="linear")
)


# 5. Training loop (timed)
training_start = time.perf_counter()
history = []

for epoch in range(epochs):

    # Cosine learning-rate decay: big steps first, fine-tuning at the end
    optimizer.learning_rate = learning_rate * 0.5 * (
        1 + math.cos(math.pi * epoch / epochs)
    )

    # New random distortions every epoch (the last epoch uses clean data)
    X_epoch = augment(X_train, rng) if epoch < epochs - 1 else X_train

    train_loss, train_accuracy = train_epoch(
        model,
        X_epoch,
        Y_train,
        batch_size
    )

    test_loss, test_accuracy = evaluate(
        model,
        X_test,
        Y_test,
        batch_size
    )

    history.append(
        (epoch + 1, optimizer.learning_rate,
         train_loss, train_accuracy, test_loss, test_accuracy)
    )

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"LR: {optimizer.learning_rate:.4f} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2%} | "
        f"Test Loss: {test_loss:.4f} | "
        f"Test Accuracy: {test_accuracy:.2%}"
    )


training_time = time.perf_counter() - training_start


# 6. Final evaluation of the trained model on the clean data sets
_, final_train_accuracy = evaluate(model, X_train, Y_train, batch_size)
_, final_test_accuracy = evaluate(model, X_test, Y_test, batch_size)

test_labels = np.argmax(model.forward(X_test), axis=0)

print()
print(f"Training time: {training_time:.1f} s")
print(f"Training error rate: {(1 - final_train_accuracy):.2%}")
print(f"Test error rate: {(1 - final_test_accuracy):.2%}")

# Predicted label of every test case, all in a row (0123456789...)
with open("test_labels.txt", "w") as file:
    file.write("".join(str(label) for label in test_labels))

print("Test labels written to test_labels.txt")

# Per-epoch history, used by docs/make_figures.py
with open("training_history.csv", "w") as file:
    file.write(
        "epoch,learning_rate,train_loss,train_accuracy,"
        "test_loss,test_accuracy\n"
    )
    for row in history:
        file.write(",".join(f"{value:.6g}" for value in row) + "\n")


# 7. Save trained model
parameters = {}

for i, layer in enumerate(model.layers):
    parameters[f"W{i}"] = layer.weights
    parameters[f"b{i}"] = layer.bias

np.savez("mnist_model.npz", **parameters)

print("Model saved successfully!")
