
import numpy as np
import matplotlib.pyplot as plt

from app.dataset import load_mnist
from app.inference import build_model, predict_image


# 1. Load test dataset
X_train, Y_train, X_test, Y_test = load_mnist()


# 2. Recreate the architecture and load the trained parameters
model = build_model("mnist_model.npz")


# 4. Select one unseen image
index = 100

image = X_test[:, index:index + 1]

actual_digit = int(np.argmax(Y_test[:, index]))


# 5. Predict
predicted_digit, confidence, probabilities = predict_image(
    model,
    image
)


# 6. Display results
print("Actual digit:", actual_digit)
print("Predicted digit:", predicted_digit)
print(f"Confidence: {confidence:.2%}")


# 7. Visualize the image
plt.imshow(image.reshape(28, 28), cmap="gray")
plt.title(
    f"Predicted: {predicted_digit} | "
    f"Actual: {actual_digit} | "
    f"Confidence: {confidence:.2%}"
)
plt.axis("off")
plt.show()
