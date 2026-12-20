"""Custom widgets: image viewer, drawing pad, probability chart, result rows."""

import os

import cv2
import numpy as np

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.ui.theme import LIGHT, confidence_level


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
