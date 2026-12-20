"""
Handwritten Digit Recognition - single-file application.

A NumPy neural network trained on MNIST, OpenCV digit
segmentation and a PyQt6 interface, all in one file.

Run:
    python digit_recognizer.py [path/to/mnist_model.npz]

Requirements: numpy, opencv-python, PyQt6
The trained weights (mnist_model.npz) are looked up next to this file
unless a path is given on the command line.
"""

import os
import sys
import time
from string import Template

import cv2
import numpy as np

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

# ==========================================================================
# Neural network (inference)
# ==========================================================================

def relu(z):
    """ReLU activation: f(z) = max(0, z)."""
    return np.maximum(0, z)


def softmax(z):
    """Convert raw scores into probabilities. Shape: (classes, batch)."""
    shifted = z - np.max(z, axis=0, keepdims=True)  # numerical stability
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=0, keepdims=True)


class DenseLayer:
    """Fully connected layer (inference only)."""

    def __init__(self, input_size, output_size, activation="relu"):
        self.weights = np.zeros((output_size, input_size), dtype=np.float32)
        self.bias = np.zeros((output_size, 1), dtype=np.float32)
        self.activation = activation

    def forward(self, inputs):
        z = self.weights @ inputs + self.bias

        if self.activation == "relu":
            return relu(z)
        if self.activation == "linear":
            return z

        raise ValueError(f"Unsupported activation: {self.activation}")


class NeuralNetwork:
    """Sequential network with a softmax output."""

    def __init__(self):
        self.layers = []

    def add(self, layer):
        self.layers.append(layer)

    def forward(self, inputs):
        output = inputs
        for layer in self.layers:
            output = layer.forward(output)
        return softmax(output)


def build_model(path):
    """Rebuild the network from the saved weights (any number of layers):
    ReLU on hidden layers, linear + softmax on the output layer."""
    with np.load(path) as saved:
        shapes = [
            saved[f"W{i}"].shape
            for i in range(len([k for k in saved.files if k.startswith("W")]))
        ]

    model = NeuralNetwork()
    for i, (outputs, inputs) in enumerate(shapes):
        last = i == len(shapes) - 1
        model.add(DenseLayer(inputs, outputs, "linear" if last else "relu"))

    return load_model(model, path)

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

# ==========================================================================
# Image processing & digit segmentation
# ==========================================================================

# Average stroke width of an MNIST digit once it is scaled into its 20x20 box.
MNIST_STROKE_WIDTH = 2.3


def estimate_stroke_width(binary):
    """
    Estimate the average stroke width of a binary shape.

    A stroke of length L and width w has area ~ L*w and perimeter ~ 2L,
    so w ~ 2 * area / perimeter.
    """

    contours, _ = cv2.findContours(
        binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )

    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    area = float(np.count_nonzero(binary))

    if perimeter == 0:
        return 0.0

    return 2.0 * area / perimeter


def normalize_stroke(digit_image, scale):
    """
    Thicken thin strokes / thin thick strokes so that after scaling by
    `scale` the stroke width matches MNIST. Pen thickness then no longer
    changes the prediction.
    """

    width = estimate_stroke_width(digit_image)

    if width == 0:
        return digit_image

    target = MNIST_STROKE_WIDTH / scale        # target width before scaling
    radius = int(round((target - width) / 2))

    if radius == 0:
        return digit_image

    size = 2 * abs(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    # Pad so dilation is not clipped by the crop border
    pad = abs(radius) + 1
    padded = cv2.copyMakeBorder(
        digit_image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
    )

    if radius > 0:
        return cv2.dilate(padded, kernel)

    eroded = cv2.erode(padded, kernel)

    # Never erode a digit away completely
    if np.count_nonzero(eroded) < 0.3 * np.count_nonzero(padded):
        return padded

    return eroded


def prepare_digit(digit_image):
    """
    Convert a cropped digit into an MNIST-like 28x28 input.

    Mirrors how MNIST itself was built: the digit is fitted into a 20x20
    box (keeping its aspect ratio, anti-aliased), then placed in a 28x28
    image so that its centre of mass sits at the centre.

    Args:
        digit_image: Binary image with white digit on black background.

    Returns:
        NumPy array with shape (784, 1).
    """

    height, width = digit_image.shape

    if height == 0 or width == 0:
        return None

    # Make the stroke width match MNIST, then re-crop tightly
    digit_image = normalize_stroke(
        digit_image, 20.0 / max(height, width)
    )

    ys, xs = np.nonzero(digit_image)

    if len(xs) == 0:
        return None

    digit_image = digit_image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = digit_image.shape

    # Fit into a 20x20 box, preserving aspect ratio
    scale = 20.0 / max(height, width)

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = cv2.resize(
        digit_image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Place in a 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.float32)

    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized / 255.0

    # Shift so the centre of mass is at the image centre (like MNIST)
    total = canvas.sum()

    if total > 0:
        rows, cols = np.indices(canvas.shape)
        cy = (rows * canvas).sum() / total
        cx = (cols * canvas).sum() / total

        shift = np.float32([[1, 0, 14.0 - cx], [0, 1, 14.0 - cy]])
        canvas = cv2.warpAffine(
            canvas, shift, (28, 28),
            flags=cv2.INTER_LINEAR,
            borderValue=0
        )

    return np.clip(canvas, 0.0, 1.0).reshape(784, 1)


def preprocess_image(image):
    """
    Convert the original image into a binary image.

    Dark handwriting becomes white foreground.
    Background becomes black.
    """

    # Convert BGR to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # Adaptive-independent Otsu thresholding
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return binary


def find_digit_contours(binary):
    """
    Detect connected handwritten components.
    """

    contours, _ = cv2.findContours(
        binary.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return contours


def group_fragments(contours):
    """
    Group contours that belong to the same digit.

    Digits written with more than one stroke (a "5" with a detached top
    bar, a "4" drawn in two strokes, ...) produce several contours that sit
    above each other. Fragments that overlap strongly in x and are close
    vertically are merged into one group.

    Returns a list of (box, [contours]) tuples.
    """

    groups = [
        (cv2.boundingRect(contour), [contour])
        for contour in contours
    ]

    merged = True

    while merged:
        merged = False

        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):

                (ax, ay, aw, ah), a_items = groups[i]
                (bx, by, bw, bh), b_items = groups[j]

                overlap = min(ax + aw, bx + bw) - max(ax, bx)

                if overlap <= 0 or overlap / min(aw, bw) < 0.6:
                    continue

                vertical_gap = max(ay, by) - min(ay + ah, by + bh)

                if vertical_gap > 0.4 * max(ah, bh):
                    continue

                x = min(ax, bx)
                y = min(ay, by)
                box = (
                    x,
                    y,
                    max(ax + aw, bx + bw) - x,
                    max(ay + ah, by + bh) - y
                )

                groups[i] = (box, a_items + b_items)
                del groups[j]
                merged = True
                break

            if merged:
                break

    return groups


def detect_digits(image, model):
    """
    Detect handwritten digits and draw predictions.

    Args:
        image: Original image in OpenCV BGR format.
        model: Loaded NeuralNetwork instance.

    Returns:
        annotated_image: Original image with green boxes and labels.
        detections: List containing digit, confidence, probabilities,
                    bounding box and the 28x28 network input.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    original = image.copy()

    # Step 1: Preprocess image
    binary = preprocess_image(original)

    # Step 2: Find contours, drop tiny specks, merge multi-stroke digits
    contours = [
        contour
        for contour in find_digit_contours(binary)
        if cv2.contourArea(contour) >= 15
    ]

    groups = group_fragments(contours)

    detections = []

    # Step 3: Process each detected digit
    for (x, y, w, h), members in groups:

        if w < 3 or h < 5:
            continue

        # Keep only the pixels that belong to this digit's contours, so
        # pieces of neighbouring digits inside the box are ignored.
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, members, -1, 255, thickness=cv2.FILLED)

        digit_crop = cv2.bitwise_and(binary, mask)[
            y:y + h,
            x:x + w
        ]

        # Prepare digit for neural network
        prepared_digit = prepare_digit(digit_crop)

        if prepared_digit is None:
            continue

        # Predict using our trained NumPy model
        predicted_digit, confidence, probabilities = predict_image(
            model,
            prepared_digit
        )

        detections.append({
            "digit": predicted_digit,
            "confidence": confidence,
            "probabilities": probabilities.flatten(),
            "box": (x, y, w, h),
            "input": prepared_digit.reshape(28, 28)
        })

    # Step 4: Sort digits from left to right
    detections.sort(
        key=lambda item: item["box"][0]
    )

    # Step 5: Draw bounding boxes and labels, scaled to the image size
    scale = max(1.0, max(original.shape[:2]) / 700.0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55 * scale
    thickness = max(2, int(round(2 * scale)))
    text_thickness = max(1, int(round(1.5 * scale)))
    padding = int(round(4 * scale))

    for detection in detections:

        x, y, w, h = detection["box"]

        label = f"{detection['digit']} {detection['confidence']:.0%}"

        # Green bounding box
        cv2.rectangle(
            original,
            (x, y),
            (x + w, y + h),
            (60, 200, 60),
            thickness
        )

        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            text_thickness
        )

        box_w = text_w + 2 * padding
        box_h = text_h + baseline + 2 * padding

        # Centre the label over the bounding box, kept inside the image
        left = x + w // 2 - box_w // 2
        left = min(max(0, left), max(0, original.shape[1] - box_w))

        top = y - thickness - box_h
        if top < 0:
            top = y + h + thickness          # no room above: put it below

        # Label background
        cv2.rectangle(
            original,
            (left, top),
            (left + box_w, top + box_h),
            (40, 140, 40),
            -1
        )

        # White prediction text
        cv2.putText(
            original,
            label,
            (left + padding, top + padding + text_h),
            font,
            font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA
        )

    return original, detections

# ==========================================================================
# Theme
# ==========================================================================

LIGHT = {
    "name": "light",
    "bg": "#f3f5fa",
    "surface": "#ffffff",
    "surface_alt": "#f1f4f9",
    "border": "#e2e7ef",
    "border_strong": "#cbd3df",
    "text": "#0f172a",
    "muted": "#64748b",
    "accent": "#4f46e5",
    "accent_hover": "#4338ca",
    "accent_soft": "#e8e9fd",
    "on_accent": "#ffffff",
    "success": "#16a34a",
    "warning": "#d97706",
    "danger": "#dc2626",
    "ink": "#111827",
}

DARK = {
    "name": "dark",
    "bg": "#0b1020",
    "surface": "#121a2c",
    "surface_alt": "#182238",
    "border": "#243049",
    "border_strong": "#33415f",
    "text": "#e6e9f2",
    "muted": "#8b95ad",
    "accent": "#7c83ff",
    "accent_hover": "#949aff",
    "accent_soft": "#252b56",
    "on_accent": "#0b1020",
    "success": "#22c55e",
    "warning": "#f59e0b",
    "danger": "#f87171",
    "ink": "#f1f5f9",
}


_QSS = Template("""
* {
    font-family: "Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", Arial;
    font-size: 10pt;
    color: $text;
    outline: none;
}

QMainWindow, #root {
    background: $bg;
}

/* ---------- Header ---------- */
#header {
    background: $surface;
    border-bottom: 1px solid $border;
}
#appTitle {
    font-size: 15pt;
    font-weight: 700;
}
#appSubtitle, #muted, #caption, #statusInfo {
    color: $muted;
}
#logo {
    background: $accent;
    color: $on_accent;
    border-radius: 10px;
    font-size: 13pt;
    font-weight: 800;
}

/* ---------- Cards ---------- */
#card {
    background: $surface;
    border: 1px solid $border;
    border-radius: 14px;
}
#caption {
    font-size: 8pt;
    font-weight: 700;
}
#sequence {
    font-family: "Cascadia Mono", "Consolas", "JetBrains Mono", monospace;
    font-size: 30pt;
    font-weight: 700;
    color: $accent;
}
#sequencePlaceholder {
    font-size: 12pt;
    color: $muted;
}
#statValue {
    font-size: 15pt;
    font-weight: 700;
}
#statBox {
    background: $surface_alt;
    border-radius: 10px;
}

/* ---------- Buttons ---------- */
QPushButton {
    background: $surface;
    border: 1px solid $border_strong;
    border-radius: 9px;
    padding: 8px 16px;
    font-weight: 600;
}
QPushButton:hover {
    background: $surface_alt;
    border-color: $accent;
}
QPushButton:pressed {
    background: $accent_soft;
}
QPushButton:disabled {
    color: $muted;
    border-color: $border;
    background: $surface_alt;
}
QPushButton[variant="primary"] {
    background: $accent;
    border: 1px solid $accent;
    color: $on_accent;
}
QPushButton[variant="primary"]:hover {
    background: $accent_hover;
    border-color: $accent_hover;
}
QPushButton[variant="primary"]:disabled {
    background: $border;
    border-color: $border;
    color: $muted;
}
QPushButton[variant="ghost"] {
    background: transparent;
    border: 1px solid transparent;
}
QPushButton[variant="ghost"]:hover {
    background: $surface_alt;
    border-color: $border;
}

/* Segmented control */
#segment QPushButton {
    border-radius: 0px;
    padding: 6px 14px;
    background: $surface;
    font-weight: 600;
    color: $muted;
}
#segment QPushButton:checked {
    background: $accent_soft;
    color: $accent;
    border-color: $accent;
}
#segment QPushButton:disabled {
    color: $border_strong;
}
#segment QPushButton[pos="first"] {
    border-top-left-radius: 8px;
    border-bottom-left-radius: 8px;
}
#segment QPushButton[pos="last"] {
    border-top-right-radius: 8px;
    border-bottom-right-radius: 8px;
}

/* ---------- Tabs ---------- */
QTabWidget::pane {
    background: $surface;
    border: 1px solid $border;
    border-radius: 14px;
    top: -1px;
}
QTabBar {
    qproperty-drawBase: 0;
}
QTabBar::tab {
    background: transparent;
    color: $muted;
    padding: 9px 20px;
    margin-right: 4px;
    border: 1px solid transparent;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    font-weight: 600;
}
QTabBar::tab:hover {
    color: $text;
}
QTabBar::tab:selected {
    background: $surface;
    color: $accent;
    border: 1px solid $border;
    border-bottom-color: $surface;
}

/* ---------- Detection rows ---------- */
#digitRow {
    background: $surface_alt;
    border: 1px solid transparent;
    border-radius: 10px;
}
#digitRow:hover {
    border-color: $border_strong;
}
#digitRow[selected="true"] {
    background: $accent_soft;
    border-color: $accent;
}
#rowDigit {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 18pt;
    font-weight: 700;
    min-width: 26px;
}
#thumb {
    background: #000000;
    border-radius: 6px;
}

QProgressBar {
    background: $border;
    border: none;
    border-radius: 3px;
    max-height: 6px;
    min-height: 6px;
}
QProgressBar::chunk {
    border-radius: 3px;
    background: $success;
}
QProgressBar[level="mid"]::chunk { background: $warning; }
QProgressBar[level="low"]::chunk { background: $danger; }

/* ---------- Inputs ---------- */
QSlider::groove:horizontal {
    height: 4px;
    background: $border;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: $accent;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: $surface;
    border: 2px solid $accent;
    width: 12px;
    height: 12px;
    margin: -6px 0;
    border-radius: 8px;
}
QCheckBox {
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid $border_strong;
    border-radius: 5px;
    background: $surface;
}
QCheckBox::indicator:checked {
    background: $accent;
    border-color: $accent;
}

/* ---------- Scroll areas ---------- */
QScrollArea, QScrollArea > QWidget > QWidget, #resultsBody {
    background: transparent;
    border: none;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: $border_strong;
    border-radius: 3px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: $muted;
}
QScrollBar::add-line, QScrollBar::sub-line,
QScrollBar::add-page, QScrollBar::sub-page {
    height: 0px;
    background: transparent;
}

/* ---------- Misc ---------- */
QSplitter::handle {
    background: transparent;
}
QStatusBar {
    background: $surface;
    border-top: 1px solid $border;
    color: $muted;
}
QStatusBar::item {
    border: none;
}
QToolTip {
    background: $surface;
    color: $text;
    border: 1px solid $border_strong;
    padding: 5px 8px;
    border-radius: 6px;
}
QMessageBox {
    background: $surface;
}
""")


def build_stylesheet(theme):
    return _QSS.substitute(theme)


def confidence_level(confidence):
    if confidence >= 0.8:
        return "high"
    if confidence >= 0.5:
        return "mid"
    return "low"

# ==========================================================================
# Widgets
# ==========================================================================

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


# --------------------------------------------------------------------------
# Image conversion helpers
# --------------------------------------------------------------------------

def load_image(path):
    """Read an image as 8-bit BGR.

    Works with non-ASCII paths on Windows (cv2.imread does not), flattens
    transparent images onto white and converts grayscale / 16-bit input.
    """
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)

    if image is None:
        return None

    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image = image.astype(np.uint8)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        color = image[:, :, :3].astype(np.float32)
        flat = color * alpha + 255.0 * (1.0 - alpha)
        return flat.astype(np.uint8)

    return image


def cv_to_qimage(image):
    """Convert a BGR or grayscale NumPy image to a QImage (deep copy)."""
    if image.ndim == 2:
        gray = np.ascontiguousarray(image)
        h, w = gray.shape
        return QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8).copy()

    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def qimage_to_bgr(qimage):
    """Convert any QImage to a BGR NumPy array, flattening alpha onto white."""
    flat = QImage(qimage.size(), QImage.Format.Format_RGB32)
    flat.fill(Qt.GlobalColor.white)

    painter = QPainter(flat)
    painter.drawImage(0, 0, qimage)
    painter.end()

    rgb = flat.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = rgb.width(), rgb.height(), rgb.bytesPerLine()

    ptr = rgb.constBits()
    ptr.setsize(rgb.sizeInBytes())

    array = np.frombuffer(ptr, np.uint8).reshape(h, bpl)[:, : w * 3]
    return cv2.cvtColor(array.reshape(h, w, 3), cv2.COLOR_RGB2BGR)


def is_image_file(path):
    return path.lower().endswith(IMAGE_EXTENSIONS)


# --------------------------------------------------------------------------
# Image viewer / drop zone
# --------------------------------------------------------------------------

class ImageView(QWidget):
    """Shows an image scaled to fit, and acts as a drag-and-drop target."""

    fileDropped = pyqtSignal(str)
    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.theme = LIGHT
        self._pixmap = None
        self._cache = None
        self._drag_active = False

        self.setAcceptDrops(True)
        self.setMinimumSize(220, 180)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self):
        return QSize(640, 480)

    def set_theme(self, theme):
        self.theme = theme
        self.update()

    def set_image(self, image):
        """Accepts a NumPy image (BGR/gray) or None."""
        if image is None:
            self._pixmap = None
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self._pixmap = QPixmap.fromImage(cv_to_qimage(image))
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self._cache = None
        self.update()

    def has_image(self):
        return self._pixmap is not None

    # -- painting ---------------------------------------------------------

    def _scaled_pixmap(self, size):
        dpr = self.devicePixelRatioF()
        key = (size.width(), size.height(), dpr)

        if self._cache is None or self._cache[0] != key:
            target = QSize(
                max(1, int(size.width() * dpr)),
                max(1, int(size.height() * dpr)),
            )
            # Small images (e.g. 28x28) look better with hard pixels.
            src = self._pixmap
            upscale = target.width() > src.width() * 2
            mode = (
                Qt.TransformationMode.FastTransformation
                if upscale
                else Qt.TransformationMode.SmoothTransformation
            )
            scaled = src.scaled(
                target, Qt.AspectRatioMode.KeepAspectRatio, mode
            )
            scaled.setDevicePixelRatio(dpr)
            self._cache = (key, scaled)

        return self._cache[1]

    def paintEvent(self, event):
        t = self.theme
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setBrush(QColor(t["surface_alt"]))

        if self._pixmap is None or self._drag_active:
            color = QColor(t["accent"] if self._drag_active else t["border_strong"])
            pen = QPen(color, 1.6, Qt.PenStyle.DashLine)
            pen.setDashPattern([5, 4])
            painter.setPen(pen)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(rect, 12, 12)

        if self._pixmap is not None and not self._drag_active:
            area = rect.adjusted(14, 14, -14, -14).toRect()
            pm = self._scaled_pixmap(area.size())
            logical = pm.deviceIndependentSize()
            x = area.x() + (area.width() - logical.width()) / 2
            y = area.y() + (area.height() - logical.height()) / 2
            painter.drawPixmap(QPointF(x, y), pm)
            return

        self._paint_placeholder(painter, rect)

    def _paint_placeholder(self, painter, rect):
        t = self.theme
        cx, cy = rect.center().x(), rect.center().y()

        # Icon: a rounded square with an arrow
        icon = QRectF(cx - 26, cy - 62, 52, 52)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t["accent_soft"]))
        painter.drawRoundedRect(icon, 14, 14)

        pen = QPen(QColor(t["accent"]), 2.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        ic = icon.center()
        painter.drawLine(QPointF(ic.x(), ic.y() + 10), QPointF(ic.x(), ic.y() - 10))
        painter.drawLine(QPointF(ic.x() - 8, ic.y() - 2), QPointF(ic.x(), ic.y() - 10))
        painter.drawLine(QPointF(ic.x() + 8, ic.y() - 2), QPointF(ic.x(), ic.y() - 10))

        title = QFont(self.font())
        title.setPointSizeF(12.5)
        title.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title)
        painter.setPen(QColor(t["text"]))
        text = "Release to load the image" if self._drag_active else "Drop an image here"
        painter.drawText(
            QRectF(rect.left(), cy + 2, rect.width(), 26),
            Qt.AlignmentFlag.AlignCenter,
            text,
        )

        sub = QFont(self.font())
        sub.setPointSizeF(9.5)
        painter.setFont(sub)
        painter.setPen(QColor(t["muted"]))
        painter.drawText(
            QRectF(rect.left() + 10, cy + 30, rect.width() - 20, 40),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
            | Qt.TextFlag.TextWordWrap,
            "or click to browse  ·  Ctrl+O  ·  paste with Ctrl+V",
        )

    # -- interaction ------------------------------------------------------

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._pixmap is None:
            self.clicked.emit()

    def _dropped_path(self, mime):
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            path = url.toLocalFile()
            if path and is_image_file(path) and os.path.isfile(path):
                return path
        return None

    def dragEnterEvent(self, event):
        if self._dropped_path(event.mimeData()):
            event.acceptProposedAction()
            self._drag_active = True
            self.update()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._drag_active = False
        self.update()

    def dropEvent(self, event):
        self._drag_active = False
        self.update()
        path = self._dropped_path(event.mimeData())
        if path:
            event.acceptProposedAction()
            self.fileDropped.emit(path)


# --------------------------------------------------------------------------
# Drawing pad
# --------------------------------------------------------------------------

class DrawCanvas(QWidget):
    """A handwriting pad. Strokes are stored as vectors so the canvas can be
    resized and re-themed freely, then rasterised as black-on-white for the
    recogniser."""

    strokeFinished = pyqtSignal()
    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.theme = LIGHT
        self.brush_size = 18
        self._strokes = []          # list of (width, [QPointF, ...])
        self._current = None
        self._detections = []       # last recognition, in canvas coordinates
        self._selected = -1

        self.setMinimumSize(220, 180)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setCursor(Qt.CursorShape.CrossCursor)

    def sizeHint(self):
        return QSize(640, 480)

    def set_theme(self, theme):
        self.theme = theme
        self.update()

    def is_empty(self):
        return not self._strokes

    def set_detections(self, detections, selected=0):
        """Show green boxes and predictions over the strokes."""
        self._detections = list(detections or [])
        self._selected = selected if self._detections else -1
        self.update()

    def set_selected(self, index):
        self._selected = index
        self.update()

    def clear(self):
        self._strokes.clear()
        self._current = None
        self._detections = []
        self.update()
        self.changed.emit()

    def undo(self):
        if self._strokes:
            self._strokes.pop()
            self._detections = []
            self.update()
            self.changed.emit()
            self.strokeFinished.emit()

    def to_bgr(self):
        """Rasterise strokes as black ink on white paper."""
        image = QImage(self.size(), QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw_strokes(painter, QColor("black"))
        painter.end()
        return qimage_to_bgr(image)

    # -- painting ---------------------------------------------------------

    def _draw_strokes(self, painter, color):
        for width, points in self._strokes:
            pen = QPen(color, width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            if len(points) == 1:
                painter.drawPoint(points[0])
                continue

            path = QPainterPath(points[0])
            for p in points[1:]:
                path.lineTo(p)
            painter.drawPath(path)

    def paintEvent(self, event):
        t = self.theme
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor(t["border"]), 1))
        painter.setBrush(QColor(t["surface_alt"]))
        painter.drawRoundedRect(rect, 12, 12)

        # Subtle baseline guide
        guide = QPen(QColor(t["border_strong"]), 1, Qt.PenStyle.DashLine)
        painter.setPen(guide)
        y = rect.top() + rect.height() * 0.78
        painter.drawLine(QPointF(rect.left() + 24, y), QPointF(rect.right() - 24, y))

        if not self._strokes:
            font = QFont(self.font())
            font.setPointSizeF(12)
            painter.setFont(font)
            painter.setPen(QColor(t["muted"]))
            painter.drawText(
                rect, Qt.AlignmentFlag.AlignCenter,
                "Write one or more digits here"
            )

        clip = QPainterPath()
        clip.addRoundedRect(rect, 12, 12)
        painter.setClipPath(clip)
        self._draw_strokes(painter, QColor(t["ink"]))
        self._draw_detections(painter, rect)

    def _draw_detections(self, painter, bounds):
        """Green box and a compact "digit  confidence" label per detection."""
        if not self._detections:
            return
        green = QColor(self.theme["success"])
        font = QFont(self.font())
        font.setPointSizeF(10)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()

        for i, det in enumerate(self._detections):
            x, y, w, h = det["box"]
            box = QRectF(x, y, w, h).adjusted(-6, -6, 6, 6)
            selected = i == self._selected

            fill = QColor(green)
            fill.setAlpha(28 if selected else 12)
            painter.setBrush(fill)
            painter.setPen(QPen(green, 3 if selected else 2))
            painter.drawRoundedRect(box, 6, 6)

            text = f"{det['digit']}  {det['confidence'] * 100:.0f}%"
            tw = metrics.horizontalAdvance(text) + 14
            th = metrics.height() + 6
            lx = min(max(box.center().x() - tw / 2, bounds.left() + 4),
                     bounds.right() - tw - 4)
            ly = box.top() - th - 4
            if ly < bounds.top() + 4:          # no room above: put it below
                ly = box.bottom() + 4
            chip = QRectF(lx, ly, tw, th)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(green)
            painter.drawRoundedRect(chip, th / 2, th / 2)
            painter.setPen(QColor("white"))
            painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, text)

    # -- interaction ------------------------------------------------------

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._current = [event.position()]
        self._strokes.append((self.brush_size, self._current))
        self._detections = []           # boxes are stale once the drawing changes
        self.update()

    def mouseMoveEvent(self, event):
        if self._current is None:
            return
        self._current.append(event.position())
        self.update()

    def mouseReleaseEvent(self, event):
        if self._current is None:
            return
        self._current = None
        self.changed.emit()
        self.strokeFinished.emit()


# --------------------------------------------------------------------------
# Probability bar chart
# --------------------------------------------------------------------------

class ProbabilityChart(QWidget):
    """Vertical bar chart of the ten class probabilities."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.theme = LIGHT
        self.probabilities = None
        self.setMinimumHeight(170)

    def set_theme(self, theme):
        self.theme = theme
        self.update()

    def set_probabilities(self, probabilities):
        self.probabilities = (
            None if probabilities is None else np.asarray(probabilities).ravel()
        )
        self.update()

    def paintEvent(self, event):
        t = self.theme
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(4, 18, -4, -22)
        probs = self.probabilities
        if probs is None:
            probs = np.zeros(10)

        best = int(np.argmax(probs)) if self.probabilities is not None else -1
        slot = rect.width() / 10
        bar_w = min(26.0, slot * 0.62)

        small = QFont(self.font())
        small.setPointSizeF(8)
        label_font = QFont(self.font())
        label_font.setPointSizeF(9.5)
        label_font.setWeight(QFont.Weight.DemiBold)

        # Baseline
        painter.setPen(QPen(QColor(t["border"]), 1))
        painter.drawLine(
            QPointF(rect.left(), rect.bottom()), QPointF(rect.right(), rect.bottom())
        )

        for i in range(10):
            cx = rect.left() + slot * i + slot / 2
            value = float(probs[i])
            h = max(2.0, rect.height() * value) if self.probabilities is not None else 2.0
            bar = QRectF(cx - bar_w / 2, rect.bottom() - h, bar_w, h)

            painter.setPen(Qt.PenStyle.NoPen)
            # Track
            painter.setBrush(QColor(t["surface_alt"]))
            painter.drawRoundedRect(
                QRectF(bar.left(), rect.top(), bar_w, rect.height()), 4, 4
            )
            painter.setBrush(QColor(t["accent"] if i == best else t["border_strong"]))
            painter.drawRoundedRect(bar, 4, 4)

            if self.probabilities is not None and value >= 0.01:
                painter.setFont(small)
                painter.setPen(QColor(t["text"] if i == best else t["muted"]))
                painter.drawText(
                    QRectF(cx - slot / 2, bar.top() - 16, slot, 14),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{value:.0%}",
                )

            painter.setFont(label_font)
            painter.setPen(QColor(t["accent"] if i == best else t["muted"]))
            painter.drawText(
                QRectF(cx - slot / 2, rect.bottom() + 4, slot, 18),
                Qt.AlignmentFlag.AlignCenter,
                str(i),
            )


# --------------------------------------------------------------------------
# Result row
# --------------------------------------------------------------------------

def _repolish(widget):
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


class DigitRow(QFrame):
    """One detected digit: input thumbnail, prediction, confidence bar."""

    clicked = pyqtSignal(int)

    def __init__(self, index, detection, parent=None):
        super().__init__(parent)
        self.index = index
        self.setObjectName("digitRow")
        self.setProperty("selected", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 12, 8)
        layout.setSpacing(12)

        thumb = QLabel()
        thumb.setObjectName("thumb")
        thumb.setFixedSize(40, 40)
        thumb.setToolTip("What the network actually sees (28×28)")
        model_input = detection.get("input")
        if model_input is not None:
            img = (np.clip(model_input, 0, 1) * 255).astype(np.uint8)
            pm = QPixmap.fromImage(cv_to_qimage(img)).scaled(
                40, 40,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            thumb.setPixmap(pm)
        layout.addWidget(thumb)

        digit = QLabel(str(detection["digit"]))
        digit.setObjectName("rowDigit")
        digit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(digit)

        confidence = detection["confidence"]
        info = QVBoxLayout()
        info.setSpacing(6)

        top = QHBoxLayout()
        name = QLabel(f"Digit {index + 1}")
        name.setObjectName("muted")
        pct = QLabel(f"{confidence:.1%}")
        pct.setStyleSheet("font-weight: 600;")
        top.addWidget(name)
        top.addStretch()
        top.addWidget(pct)

        bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setValue(int(round(confidence * 1000)))
        bar.setTextVisible(False)
        bar.setProperty("level", confidence_level(confidence))

        info.addLayout(top)
        info.addWidget(bar)
        layout.addLayout(info, stretch=1)

    def set_selected(self, selected):
        self.setProperty("selected", selected)
        _repolish(self)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.index)

# ==========================================================================
# Main window
# ==========================================================================

# Below this window width the results panel moves under the workspace.
COMPACT_WIDTH = 980

UPLOAD_TAB, DRAW_TAB = 0, 1


def _button(text, variant=None, tooltip=None):
    button = QPushButton(text)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if variant:
        button.setProperty("variant", variant)
    if tooltip:
        button.setToolTip(tooltip)
    return button


def _caption(text):
    label = QLabel(text.upper())
    label.setObjectName("caption")
    return label


def _card():
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(18, 16, 18, 18)
    layout.setSpacing(10)
    return card, layout


class DigitRecognitionApp(QMainWindow):

    def __init__(self, model):
        super().__init__()

        self.model = model

        # Upload state
        self.image = None
        self.image_name = None
        self.annotated = None
        self.binary = None

        # Last detections per tab, so switching tabs restores the results
        self.results = {UPLOAD_TAB: None, DRAW_TAB: None}
        self.selected = 0

        self.theme = LIGHT

        self.setWindowTitle("Digit Recognition")
        self.setMinimumSize(600, 560)

        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(350)
        self._live_timer.timeout.connect(self.recognize_drawing)

        self._build_ui()
        self._build_shortcuts()
        self.apply_theme(LIGHT)
        self._resize_to_screen()
        self._update_actions()
        self._show_results()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_header())

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(20, 16, 20, 16)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(16)
        self.splitter.addWidget(self._build_workspace())
        self.splitter.addWidget(self._build_results_panel())
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)

        body_layout.addWidget(self.splitter)
        outer.addWidget(body, stretch=1)

        self.status_info = QLabel()
        self.status_info.setObjectName("statusInfo")
        self.statusBar().addPermanentWidget(self.status_info)
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().showMessage("Ready")

    def _build_header(self):
        header = QFrame()
        header.setObjectName("header")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(20, 12, 16, 12)
        layout.setSpacing(12)

        logo = QLabel("7")
        logo.setObjectName("logo")
        logo.setFixedSize(38, 38)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)

        titles = QVBoxLayout()
        titles.setSpacing(0)
        title = QLabel("Handwritten Digit Recognition")
        title.setObjectName("appTitle")
        self.subtitle = QLabel("NumPy neural network  ·  OpenCV segmentation")
        self.subtitle.setObjectName("appSubtitle")
        titles.addWidget(title)
        titles.addWidget(self.subtitle)

        self.theme_button = _button(
            "Dark mode", "ghost", "Switch colour theme (Ctrl+T)"
        )
        self.theme_button.clicked.connect(self.toggle_theme)

        layout.addWidget(logo)
        layout.addLayout(titles)
        layout.addStretch()
        layout.addWidget(self.theme_button)
        return header

    def _build_workspace(self):
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(False)
        self.tabs.addTab(self._build_upload_tab(), "Upload image")
        self.tabs.addTab(self._build_draw_tab(), "Draw digits")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs.setMinimumWidth(320)
        return self.tabs

    def _build_upload_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(12)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.open_button = _button("Open image…", tooltip="Browse for an image (Ctrl+O)")
        self.open_button.clicked.connect(self.upload_image)

        self.paste_button = _button("Paste", tooltip="Paste an image from the clipboard (Ctrl+V)")
        self.paste_button.clicked.connect(self.paste_image)

        self.clear_image_button = _button("Clear", "ghost", "Remove the current image")
        self.clear_image_button.clicked.connect(self.clear_image)

        self.detect_button = _button(
            "Recognize digits", "primary", "Run recognition (Ctrl+Enter)"
        )
        self.detect_button.clicked.connect(self.recognize_digits)

        toolbar.addWidget(self.open_button)
        toolbar.addWidget(self.paste_button)
        toolbar.addWidget(self.clear_image_button)
        toolbar.addStretch()
        toolbar.addWidget(self.detect_button)
        layout.addLayout(toolbar)

        self.image_view = ImageView()
        self.image_view.fileDropped.connect(self.load_image_file)
        self.image_view.clicked.connect(self.upload_image)
        layout.addWidget(self.image_view, stretch=1)

        footer = QHBoxLayout()
        footer.setSpacing(12)

        segment = QWidget()
        segment.setObjectName("segment")
        seg_layout = QHBoxLayout(segment)
        seg_layout.setContentsMargins(0, 0, 0, 0)
        seg_layout.setSpacing(0)

        self.view_group = QButtonGroup(self)
        self.view_buttons = {}
        views = [
            ("original", "Original", "The image as loaded"),
            ("annotated", "Detections", "Bounding boxes and predictions"),
            ("binary", "Binary", "Thresholded image used for segmentation"),
        ]
        for i, (key, text, tip) in enumerate(views):
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if i == 0:
                btn.setProperty("pos", "first")
            elif i == len(views) - 1:
                btn.setProperty("pos", "last")
            self.view_group.addButton(btn)
            self.view_buttons[key] = btn
            seg_layout.addWidget(btn)
            btn.clicked.connect(lambda _=False, k=key: self.set_view(k))
        self.view_buttons["original"].setChecked(True)

        self.image_info = QLabel("No image loaded")
        self.image_info.setObjectName("muted")

        footer.addWidget(segment)
        footer.addStretch()
        footer.addWidget(self.image_info)
        layout.addLayout(footer)
        return page

    def _build_draw_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(12)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        self.undo_button = _button("Undo", tooltip="Remove the last stroke (Ctrl+Z)")
        self.clear_canvas_button = _button("Clear", tooltip="Erase everything (Esc)")

        brush_label = QLabel("Brush")
        brush_label.setObjectName("muted")
        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setRange(6, 40)
        self.brush_slider.setValue(18)
        self.brush_slider.setFixedWidth(110)
        self.brush_slider.setToolTip("Stroke thickness")

        self.live_check = QCheckBox("Live")
        self.live_check.setChecked(True)
        self.live_check.setToolTip("Recognize automatically after each stroke")

        self.draw_detect_button = _button(
            "Recognize", "primary", "Run recognition (Ctrl+Enter)"
        )

        toolbar.addWidget(self.undo_button)
        toolbar.addWidget(self.clear_canvas_button)
        toolbar.addSpacing(10)
        toolbar.addWidget(brush_label)
        toolbar.addWidget(self.brush_slider)
        toolbar.addStretch()
        toolbar.addWidget(self.live_check)
        toolbar.addWidget(self.draw_detect_button)
        layout.addLayout(toolbar)

        self.canvas = DrawCanvas()
        layout.addWidget(self.canvas, stretch=1)

        hint = QLabel(
            "Tip: write digits side by side with a small gap. "
            "Thick strokes and a clear separation give the best results."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.undo_button.clicked.connect(self.canvas.undo)
        self.clear_canvas_button.clicked.connect(self.clear_canvas)
        self.brush_slider.valueChanged.connect(
            lambda v: setattr(self.canvas, "brush_size", v)
        )
        self.draw_detect_button.clicked.connect(self.recognize_drawing)
        self.canvas.changed.connect(self._update_actions)
        self.canvas.strokeFinished.connect(self._on_stroke_finished)
        return page

    def _build_results_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(300)

        body = QWidget()
        body.setObjectName("resultsBody")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(14)

        # Summary card
        summary, s_layout = _card()
        s_layout.addWidget(_caption("Recognized sequence"))

        self.sequence_label = QLabel()
        self.sequence_label.setWordWrap(True)
        self.sequence_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        s_layout.addWidget(self.sequence_label)

        stats = QHBoxLayout()
        stats.setSpacing(10)
        self.stat_count = self._stat_box(stats, "Digits")
        self.stat_avg = self._stat_box(stats, "Avg. confidence")
        self.stat_time = self._stat_box(stats, "Time")
        s_layout.addLayout(stats)

        self.copy_button = _button("Copy result", tooltip="Copy the sequence (Ctrl+Shift+C)")
        self.copy_button.clicked.connect(self.copy_result)
        s_layout.addWidget(self.copy_button)
        layout.addWidget(summary)

        # Detections card
        detections, d_layout = _card()
        d_layout.addWidget(_caption("Detected digits"))
        self.rows_container = QVBoxLayout()
        self.rows_container.setSpacing(6)
        d_layout.addLayout(self.rows_container)
        self.rows_empty = QLabel()
        self.rows_empty.setObjectName("muted")
        self.rows_empty.setWordWrap(True)
        d_layout.addWidget(self.rows_empty)
        self.rows = []
        layout.addWidget(detections)

        # Probability card
        chart_card, c_layout = _card()
        self.chart_caption = _caption("Class probabilities")
        c_layout.addWidget(self.chart_caption)
        self.chart = ProbabilityChart()
        c_layout.addWidget(self.chart)
        layout.addWidget(chart_card)

        layout.addStretch()
        scroll.setWidget(body)
        return scroll

    def _stat_box(self, parent_layout, title):
        box = QFrame()
        box.setObjectName("statBox")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(0)
        value = QLabel("–")
        value.setObjectName("statValue")
        label = QLabel(title)
        label.setObjectName("muted")
        label.setStyleSheet("font-size: 8pt;")
        layout.addWidget(value)
        layout.addWidget(label)
        parent_layout.addWidget(box, stretch=1)
        return value

    def _build_shortcuts(self):
        bindings = [
            (QKeySequence.StandardKey.Open, self.upload_image),
            (QKeySequence.StandardKey.Paste, self.paste_image),
            (QKeySequence.StandardKey.Undo, self.canvas.undo),
            ("Ctrl+Return", self.recognize_current),
            ("Ctrl+Enter", self.recognize_current),
            ("Ctrl+T", self.toggle_theme),
            ("Ctrl+Shift+C", self.copy_result),
            ("Esc", self._escape),
            ("Ctrl+1", lambda: self.tabs.setCurrentIndex(UPLOAD_TAB)),
            ("Ctrl+2", lambda: self.tabs.setCurrentIndex(DRAW_TAB)),
            ("Alt+Left", lambda: self._step_selection(-1)),
            ("Alt+Right", lambda: self._step_selection(1)),
        ]
        for key, slot in bindings:
            QShortcut(QKeySequence(key), self, activated=slot)

    def _resize_to_screen(self):
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            self.resize(1280, 800)
            return
        available = screen.availableGeometry()
        width = min(1320, int(available.width() * 0.9))
        height = min(860, int(available.height() * 0.88))
        self.resize(width, height)
        self.move(
            available.x() + (available.width() - width) // 2,
            available.y() + (available.height() - height) // 2,
        )

    # ------------------------------------------------------------------
    # Responsiveness & theme
    # ------------------------------------------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < COMPACT_WIDTH
        orientation = Qt.Orientation.Vertical if compact else Qt.Orientation.Horizontal

        if self.splitter.orientation() != orientation:
            self.splitter.setOrientation(orientation)
            results = self.splitter.widget(1)
            if compact:
                results.setMinimumWidth(0)
                results.setMinimumHeight(220)
                self.splitter.setSizes([3 * self.height() // 5, 2 * self.height() // 5])
            else:
                results.setMinimumHeight(0)
                results.setMinimumWidth(300)
                self.splitter.setSizes([3 * self.width() // 4, self.width() // 4])

        self.subtitle.setVisible(self.width() > 720)

    def apply_theme(self, theme):
        self.theme = theme
        QApplication.instance().setStyleSheet(build_stylesheet(theme))
        for widget in (self.image_view, self.canvas, self.chart):
            widget.set_theme(theme)
        self.theme_button.setText("Light mode" if theme is DARK else "Dark mode")
        self._show_results()

    def toggle_theme(self):
        self.apply_theme(LIGHT if self.theme is DARK else DARK)

    # ------------------------------------------------------------------
    # Image input
    # ------------------------------------------------------------------

    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select an image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff);;All files (*)",
        )
        if file_path:
            self.load_image_file(file_path)

    def load_image_file(self, file_path):
        try:
            image = load_image(file_path)
        except OSError:
            image = None

        if image is None:
            QMessageBox.warning(
                self,
                "Invalid image",
                f"Could not read “{os.path.basename(file_path)}”.\n"
                "Please choose a PNG, JPG or BMP image.",
            )
            return

        self.set_image(image, os.path.basename(file_path))

    def paste_image(self):
        clipboard = QGuiApplication.clipboard()
        mime = clipboard.mimeData()

        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    self.load_image_file(url.toLocalFile())
                    return

        qimage = clipboard.image()
        if qimage.isNull():
            self.statusBar().showMessage("The clipboard does not contain an image.", 4000)
            return

        self.set_image(qimage_to_bgr(qimage), "Pasted image")

    def set_image(self, image, name):
        self.image = image
        self.image_name = name
        self.annotated = None
        self.binary = preprocess_image(image)
        self.results[UPLOAD_TAB] = None

        self.tabs.setCurrentIndex(UPLOAD_TAB)
        self.set_view("original")

        h, w = image.shape[:2]
        self.image_info.setText(f"{name}  ·  {w} × {h}px")
        self.statusBar().showMessage(f"Loaded {name}", 4000)
        self._update_actions()
        self._show_results()

    def clear_image(self):
        self.image = None
        self.image_name = None
        self.annotated = None
        self.binary = None
        self.results[UPLOAD_TAB] = None
        self.image_view.set_image(None)
        self.image_info.setText("No image loaded")
        self.view_buttons["original"].setChecked(True)
        self._update_actions()
        self._show_results()

    def set_view(self, key):
        images = {
            "original": self.image,
            "annotated": self.annotated,
            "binary": self.binary,
        }
        if images.get(key) is None:
            key = "original"
        self.view_buttons[key].setChecked(True)
        self.image_view.set_image(images[key])

    # ------------------------------------------------------------------
    # Recognition
    # ------------------------------------------------------------------

    def _run_detection(self, image):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            start = time.perf_counter()
            annotated, detections = detect_digits(image, self.model)
            elapsed = time.perf_counter() - start
        except Exception as error:  # surface any failure to the user
            QMessageBox.critical(self, "Recognition failed", str(error))
            return None, None, 0.0
        finally:
            QApplication.restoreOverrideCursor()
        return annotated, detections, elapsed

    def recognize_current(self):
        if self.tabs.currentIndex() == DRAW_TAB:
            self.recognize_drawing()
        else:
            self.recognize_digits()

    def recognize_digits(self):
        if self.image is None:
            return

        annotated, detections, elapsed = self._run_detection(self.image)
        if detections is None:
            return

        self.annotated = annotated
        self.results[UPLOAD_TAB] = (detections, elapsed)
        self.selected = 0
        self.set_view("annotated")
        self._finish_recognition(detections, elapsed)

    def recognize_drawing(self):
        self._live_timer.stop()

        if self.canvas.is_empty():
            self.results[DRAW_TAB] = None
            self.canvas.set_detections([])
            self._show_results()
            return

        _, detections, elapsed = self._run_detection(self.canvas.to_bgr())
        if detections is None:
            return

        self.results[DRAW_TAB] = (detections, elapsed)
        self.selected = 0
        self.canvas.set_detections(detections)
        self._finish_recognition(detections, elapsed)

    def _finish_recognition(self, detections, elapsed):
        self._update_actions()
        self._show_results()
        if detections:
            self.statusBar().showMessage(
                f"Recognized {len(detections)} digit(s) in {elapsed * 1000:.0f} ms", 5000
            )
        else:
            self.statusBar().showMessage("No digits found", 5000)

    def _on_stroke_finished(self):
        if self.live_check.isChecked():
            self._live_timer.start()

    def clear_canvas(self):
        self.canvas.clear()
        self.results[DRAW_TAB] = None
        self._show_results()

    def _escape(self):
        if self.tabs.currentIndex() == DRAW_TAB:
            self.clear_canvas()

    # ------------------------------------------------------------------
    # Results panel
    # ------------------------------------------------------------------

    def _current_result(self):
        return self.results.get(self.tabs.currentIndex())

    def _on_tab_changed(self, _index):
        self.selected = 0
        self._update_actions()
        self._show_results()

    def _show_results(self):
        result = self._current_result()
        detections, elapsed = result if result else (None, 0.0)

        # Rebuild rows
        for row in self.rows:
            self.rows_container.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self.rows = []

        if not detections:
            self.sequence_label.setObjectName("sequencePlaceholder")
            if detections is None:
                on_draw = self.tabs.currentIndex() == DRAW_TAB
                if on_draw:
                    message = "Write on the pad to see predictions."
                elif self.image is None:
                    message = "Load an image to get started."
                else:
                    message = "Press “Recognize digits” to analyse the image."
            else:
                message = "No digits found. Try a clearer image with darker strokes."
            self.sequence_label.setText(message)
            self.rows_empty.setText("Detections will be listed here.")
            self.rows_empty.show()
            for label in (self.stat_count, self.stat_avg, self.stat_time):
                label.setText("–")
            if detections is not None:
                self.stat_count.setText("0")
                self.stat_time.setText(f"{elapsed * 1000:.0f} ms")
            self.chart.set_probabilities(None)
            self.chart_caption.setText("CLASS PROBABILITIES")
            self._repolish(self.sequence_label)
            self._update_actions()
            return

        self.sequence_label.setObjectName("sequence")
        self.sequence_label.setText("".join(str(d["digit"]) for d in detections))
        self._repolish(self.sequence_label)

        average = sum(d["confidence"] for d in detections) / len(detections)
        self.stat_count.setText(str(len(detections)))
        self.stat_avg.setText(f"{average:.0%}")
        self.stat_time.setText(f"{elapsed * 1000:.0f} ms")
        self.rows_empty.hide()

        for index, detection in enumerate(detections):
            row = DigitRow(index, detection)
            row.clicked.connect(self._select_detection)
            self.rows_container.addWidget(row)
            self.rows.append(row)

        self.selected = min(self.selected, len(detections) - 1)
        self._select_detection(self.selected)
        self._update_actions()

    def _select_detection(self, index):
        result = self._current_result()
        if not result or not result[0]:
            return
        detections = result[0]
        self.selected = index
        for row in self.rows:
            row.set_selected(row.index == index)
        if self.tabs.currentIndex() == DRAW_TAB:
            self.canvas.set_selected(index)
        detection = detections[index]
        self.chart.set_probabilities(detection["probabilities"])
        self.chart_caption.setText(
            f"CLASS PROBABILITIES  ·  DIGIT {index + 1} → {detection['digit']}"
        )

    def _step_selection(self, step):
        if self.rows:
            self._select_detection((self.selected + step) % len(self.rows))

    def copy_result(self):
        result = self._current_result()
        if result and result[0]:
            text = "".join(str(d["digit"]) for d in result[0])
            QGuiApplication.clipboard().setText(text)
            self.statusBar().showMessage(f"Copied “{text}” to the clipboard", 3000)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _update_actions(self):
        has_image = self.image is not None
        self.detect_button.setEnabled(has_image)
        self.clear_image_button.setEnabled(has_image)
        self.view_buttons["original"].setEnabled(has_image)
        self.view_buttons["annotated"].setEnabled(self.annotated is not None)
        self.view_buttons["binary"].setEnabled(self.binary is not None)

        has_drawing = not self.canvas.is_empty()
        self.undo_button.setEnabled(has_drawing)
        self.clear_canvas_button.setEnabled(has_drawing)
        self.draw_detect_button.setEnabled(has_drawing)

        result = self._current_result()
        self.copy_button.setEnabled(bool(result and result[0]))

        info = "Upload" if self.tabs.currentIndex() == UPLOAD_TAB else "Draw"
        self.status_info.setText(f"{info} mode  ·  Ctrl+Enter to recognize  ")

    @staticmethod
    def _repolish(widget):
        widget.style().unpolish(widget)
        widget.style().polish(widget)

# ==========================================================================
# Entry point
# ==========================================================================

def main():
    default_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "mnist_model.npz"
    )
    model_path = sys.argv[1] if len(sys.argv) > 1 else default_path

    app = QApplication(sys.argv)
    app.setApplicationName("Digit Recognition")
    app.setStyle("Fusion")

    try:
        model = build_model(model_path)
    except (OSError, KeyError, ValueError) as error:
        QMessageBox.critical(
            None,
            "Model not found",
            f"Could not load the trained model:\n{model_path}\n\n{error}\n\n"
            "Train it first with main.py, or pass the .npz path as an argument.",
        )
        sys.exit(1)

    window = DigitRecognitionApp(model)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
