
import numpy as np


def train_epoch(model, X, Y, batch_size=64):
    number_of_samples = X.shape[1]

    # Shuffle training examples every epoch
    indices = np.random.permutation(number_of_samples)

    total_loss = 0.0
    total_correct = 0

    for start in range(0, number_of_samples, batch_size):

        batch_indices = indices[start:start + batch_size]

        X_batch = X[:, batch_indices]
        Y_batch = Y[:, batch_indices]

        # 1. Forward propagation
        predictions = model.forward(X_batch, training=True)

        # 2. Calculate loss
        loss = model.compute_loss(Y_batch)

        # Calculate accuracy before updating weights
        accuracy = model.accuracy(Y_batch)

        batch_samples = X_batch.shape[1]

        total_loss += loss * batch_samples
        total_correct += accuracy * batch_samples

        # 3. Backpropagation
        model.backward(Y_batch)

        # 4. Update weights
        model.update()

    average_loss = total_loss / number_of_samples
    average_accuracy = total_correct / number_of_samples

    return average_loss, average_accuracy


def evaluate(model, X, Y, batch_size=64):
    number_of_samples = X.shape[1]

    total_loss = 0.0
    total_correct = 0

    for start in range(0, number_of_samples, batch_size):

        end = start + batch_size

        X_batch = X[:, start:end]
        Y_batch = Y[:, start:end]

        # Forward propagation only: no weight updates
        model.forward(X_batch)

        loss = model.compute_loss(Y_batch)
        accuracy = model.accuracy(Y_batch)

        batch_samples = X_batch.shape[1]

        total_loss += loss * batch_samples
        total_correct += accuracy * batch_samples

    average_loss = total_loss / number_of_samples
    average_accuracy = total_correct / number_of_samples

    return average_loss, average_accuracy
