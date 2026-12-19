"""
Generate the application screenshots used in README.md (docs/images/).

Run from the project folder:
    python docs/make_screenshots.py
"""

import importlib.util
import math
import os
import sys

import cv2
import numpy as np

from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "images")
os.makedirs(OUT, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "digit_recognizer", os.path.join(ROOT, "digit_recognizer.py")
)
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)


def settle(app):
    for _ in range(6):
        app.processEvents()


def handwritten_sample():
    """A 'handwritten' number made from real MNIST test digits, as dark ink
    on slightly off-white paper."""
    with np.load(os.path.expanduser("~/.keras/datasets/mnist.npz")) as data:
        x_test, y_test = data["x_test"], data["y_test"]

    text = "31415"
    paper = np.full((380, 1000), 246, np.uint8)
    rng = np.random.default_rng(3)
    paper = np.clip(paper + rng.normal(0, 2, paper.shape), 0, 255).astype(np.uint8)

    for position, char in enumerate(text):
        candidates = np.nonzero(y_test == int(char))[0]
        digit = x_test[candidates[7]]
        big = cv2.resize(digit, (200, 200), interpolation=cv2.INTER_CUBIC)
        ink = big.astype(np.float32) / 255.0
        x = 70 + position * 175
        y = 80 + int(18 * math.sin(position))
        region = paper[y:y + 200, x:x + 200].astype(np.float32)
        paper[y:y + 200, x:x + 200] = (region * (1 - ink) + 35 * ink).astype(np.uint8)

    return cv2.cvtColor(paper, cv2.COLOR_GRAY2BGR)


def stroke(canvas, points, ox, oy, scale=1.0):
    canvas._strokes.append(
        (canvas.brush_size,
         [QPointF(ox + px * scale, oy + py * scale) for px, py in points])
    )


def arc(cx, cy, rx, ry, start, end, steps=24):
    return [
        (cx + rx * math.cos(math.radians(a)), cy + ry * math.sin(math.radians(a)))
        for a in np.linspace(start, end, steps)
    ]


def draw_digits(canvas):
    """Write 2, 0, 4, 7 with the mouse-like strokes."""
    oy = 110
    # 2
    stroke(canvas, arc(60, 55, 45, 42, 200, 360) + [(100, 80), (20, 190), (115, 190)], 70, oy)
    # 0
    stroke(canvas, arc(60, 100, 45, 90, -90, 270, 40), 230, oy)
    # 4 (two strokes)
    stroke(canvas, [(70, 5), (15, 130), (115, 130)], 390, oy)
    stroke(canvas, [(85, 60), (85, 195)], 390, oy)
    # 7
    stroke(canvas, [(10, 15), (110, 15), (50, 195)], 560, oy)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    model = dr.build_model(os.path.join(ROOT, "mnist_model.npz"))
    window = dr.DigitRecognitionApp(model)
    window.resize(1280, 800)
    window.show()
    settle(app)

    # 1. Upload tab, light theme, detections view
    window.set_image(handwritten_sample(), "handwritten_number.png")
    window.recognize_digits()
    settle(app)
    window.grab().save(os.path.join(OUT, "app_upload.png"))
    print("upload:", window.sequence_label.text())

    # 2. Binary view
    window.set_view("binary")
    settle(app)
    window.image_view.grab().save(os.path.join(OUT, "app_binary_view.png"))

    # 3. Draw tab, dark theme
    window.apply_theme(dr.DARK)
    window.tabs.setCurrentIndex(dr.DRAW_TAB)
    settle(app)
    draw_digits(window.canvas)
    window.recognize_drawing()
    window._select_detection(2)
    settle(app)
    window.grab().save(os.path.join(OUT, "app_draw_dark.png"))
    print("draw:", window.sequence_label.text())

    # 4. Narrow window: results move below the workspace
    window.apply_theme(dr.LIGHT)
    window.tabs.setCurrentIndex(dr.UPLOAD_TAB)
    window.set_view("annotated")
    window.resize(720, 980)
    settle(app)
    window.grab().save(os.path.join(OUT, "app_narrow.png"))

    window.close()


if __name__ == "__main__":
    main()
