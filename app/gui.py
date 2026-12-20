import os
import time

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QGuiApplication, QKeySequence, QShortcut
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
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.image_processing import detect_digits, preprocess_image
from app.ui.theme import DARK, LIGHT, build_stylesheet
from app.ui.widgets import (
    DigitRow,
    DrawCanvas,
    ImageView,
    ProbabilityChart,
    load_image,
    qimage_to_bgr,
)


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
