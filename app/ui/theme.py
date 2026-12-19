"""Colour palettes and the Qt stylesheet for the application."""

from string import Template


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
