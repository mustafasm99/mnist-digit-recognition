
import sys

from PyQt6.QtWidgets import QApplication

from app.inference import build_model
from app.gui import DigitRecognitionApp


def main():

    # Recreate the trained network from the saved weights
    model = build_model("mnist_model.npz")

    # Start PyQt application
    app = QApplication(sys.argv)
    app.setApplicationName("Digit Recognition")
    app.setStyle("Fusion")

    window = DigitRecognitionApp(model)

    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
