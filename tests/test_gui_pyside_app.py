"""Unit tests for gui_pyside (main, sidebar, workers) using scoped lightweight stubs.

Covers all 5 review fixes without requiring PySide6 or torch in the host Python:
1. MainWindow.closeEvent tracks all QThread workers (ModelLoadWorker, ProcessWorker,
   BatchWorker) and defers closing until every worker stops running.
2. ProcessWorker results, output naming, metrics, and comparison exports stay strictly
   bound to the initiating input snapshot when another image is opened mid-run.
3. SidebarWidget locks scale/restoration controls during batch runs, and BatchWorker
   defensive-copies settings while matching the ESRGAN model scale.
4. BatchWorker allocates distinct non-overwriting output paths for same-stem inputs
   (case-insensitive) and pre-existing files on disk.
5. BatchWorker runs scratch_repair, face_enhance, texture generation, and grain_cap
   post-processing while respecting interruption requests.
"""
from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import types
import unittest
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import patch

import cv2
import numpy as np

# Populated inside setUpModule() and cleaned up in tearDownModule()
_SAVED_SYS_MODULES: Optional[Dict[str, types.ModuleType]] = None
workers_mod: Any = None
sidebar_mod: Any = None
main_mod: Any = None
processing_mod: Any = None
models_mod: Any = None
utils_mod: Any = None


def _build_scoped_stubs() -> Dict[str, types.ModuleType]:
    """Construct lightweight in-memory stubs for PySide6, torch, basicsr, realesrgan."""
    stubs: Dict[str, types.ModuleType] = {}

    # --- Signal / Property / QtCore ---
    _active_signal_senders: List[Any] = []

    class _BoundSignal:
        def __init__(self, owner: Any) -> None:
            self._owner = owner
            self._slots: List[Any] = []

        def connect(self, slot: Any) -> None:
            if slot not in self._slots:
                self._slots.append(slot)

        def disconnect(self, slot: Any = None) -> None:
            if slot is None:
                self._slots.clear()
            elif slot in self._slots:
                self._slots.remove(slot)

        def emit(self, *args: Any) -> None:
            if getattr(self._owner, "_signals_blocked", False):
                return
            _active_signal_senders.append(self._owner)
            try:
                for slot in list(self._slots):
                    if isinstance(slot, _BoundSignal):
                        slot.emit(*args)
                    else:
                        slot(*args)
            finally:
                _active_signal_senders.pop()

    class Signal:
        def __init__(self, *_types: Any) -> None:
            self._attr_name: Optional[str] = None

        def __set_name__(self, owner: type, name: str) -> None:
            self._attr_name = f"__sig_{name}"

        def __get__(self, instance: Any, owner: Any = None) -> Any:
            if instance is None:
                return self
            key = self._attr_name or f"__sig_{id(self)}"
            sig = instance.__dict__.get(key)
            if sig is None:
                sig = _BoundSignal(instance)
                instance.__dict__[key] = sig
            return sig

    def Property(_type: Any, fget: Callable, fset: Optional[Callable] = None) -> property:
        return property(fget, fset)

    class Qt:
        class ScrollBarPolicy:
            ScrollBarAlwaysOff = 1

        class AlignmentFlag:
            AlignLeft = 1
            AlignCenter = 2

        class Orientation:
            Horizontal = 1

        class AspectRatioMode:
            KeepAspectRatio = 1

        class GlobalColor:
            transparent = 0

        class CursorShape:
            PointingHandCursor = 1

        class WidgetAttribute:
            WA_StyledBackground = 1

        class PenStyle:
            NoPen = 0

    class QTimer:
        scheduled_single_shots: List[tuple[int, Callable]] = []

        def __init__(self, parent: Any = None) -> None:
            self._parent = parent
            self._interval = 0
            self._active = False

        timeout = Signal()

        def setInterval(self, ms: int) -> None:
            self._interval = ms

        def start(self) -> None:
            self._active = True

        def stop(self) -> None:
            self._active = False

        def isActive(self) -> bool:
            return self._active

        @classmethod
        def singleShot(cls, ms: int, callback: Callable) -> None:
            cls.scheduled_single_shots.append((ms, callback))

    class QThread:
        finished = Signal()

        def __init__(self, parent: Any = None) -> None:
            self._parent = parent
            self._running = False
            self._interruption_requested = False
            self.wait_calls: List[Optional[int]] = []
            self.on_wait: Optional[Callable[[Any, Optional[int]], None]] = None

        def start(self) -> None:
            self._running = True

        def isRunning(self) -> bool:
            return self._running

        def requestInterruption(self) -> None:
            self._interruption_requested = True

        def isInterruptionRequested(self) -> bool:
            return self._interruption_requested

        def wait(self, timeout_ms: Optional[int] = None) -> bool:
            self.wait_calls.append(timeout_ms)
            if self.on_wait is not None:
                self.on_wait(self, timeout_ms)
            return not self._running

    class QPropertyAnimation:
        def __init__(self, target: Any = None, prop_name: bytes = b"") -> None:
            self._target = target
            self._prop_name = prop_name

        def setDuration(self, _ms: int) -> None:
            pass

        def setEasingCurve(self, _curve: Any) -> None:
            pass

        def stop(self) -> None:
            pass

        def setStartValue(self, _v: Any) -> None:
            pass

        def setEndValue(self, _v: Any) -> None:
            pass

        def start(self) -> None:
            pass

    class QEasingCurve:
        class Type:
            InOutCubic = 1

    class QRectF:
        def __init__(self, *args: Any) -> None:
            self.args = args

    class QByteArray:
        def __init__(self, data: bytes = b"") -> None:
            self.data = data

    qt_core = types.ModuleType("PySide6.QtCore")
    qt_core.Qt = Qt
    qt_core.Signal = Signal
    qt_core.Property = Property
    qt_core.QTimer = QTimer
    qt_core.QThread = QThread
    qt_core.QPropertyAnimation = QPropertyAnimation
    qt_core.QEasingCurve = QEasingCurve
    qt_core.QRectF = QRectF
    qt_core.QByteArray = QByteArray

    # --- QtGui ---
    class _Rect:
        def __init__(self, w: int = 100, h: int = 100) -> None:
            self._w = w
            self._h = h

        def toRectF(self) -> QRectF:
            return QRectF(0, 0, self._w, self._h)

        def center(self) -> Any:
            return types.SimpleNamespace(x=lambda: self._w / 2.0, y=lambda: self._h / 2.0)

    class QImage:
        class Format:
            Format_RGB888 = 1

        def __init__(
            self,
            data: Any = None,
            w: int = 0,
            h: int = 0,
            bytes_per_line: int = 0,
            fmt: Any = None,
        ) -> None:
            self._w = int(w)
            self._h = int(h)
            if data is not None and w > 0 and h > 0:
                self._buf = bytes(memoryview(data))
            else:
                self._buf = b""

        def copy(self) -> "QImage":
            clone = QImage(None, self._w, self._h)
            clone._buf = self._buf
            return clone

        def convertToFormat(self, _fmt: Any) -> "QImage":
            return self.copy()

        def width(self) -> int:
            return self._w

        def height(self) -> int:
            return self._h

        def bits(self) -> bytes:
            return self._buf

    class QPixmap:
        def __init__(self, w: int = 0, h: int = 0) -> None:
            self._w = w
            self._h = h
            self._null = (w <= 0 or h <= 0)
            self._qimg: Optional[QImage] = None

        def fill(self, *_args: Any) -> None:
            pass

        def isNull(self) -> bool:
            return self._null

        def rect(self) -> _Rect:
            return _Rect(self._w, self._h)

        def toImage(self) -> QImage:
            return self._qimg if self._qimg is not None else QImage(None, self._w, self._h)

        @classmethod
        def fromImage(cls, qimg: QImage) -> "QPixmap":
            pm = cls(qimg.width(), qimg.height())
            pm._null = qimg.width() <= 0 or qimg.height() <= 0
            pm._qimg = qimg.copy()
            return pm

    class QIcon:
        def __init__(self, *_args: Any) -> None:
            self.is_empty = len(_args) == 0

    class QPainter:
        class RenderHint:
            SmoothPixmapTransform = 1
            Antialiasing = 2

        def __init__(self, *_args: Any) -> None:
            pass

        def setRenderHint(self, *_args: Any) -> None:
            pass

        def setPen(self, *_args: Any) -> None:
            pass

        def setBrush(self, *_args: Any) -> None:
            pass

        def drawRoundedRect(self, *_args: Any) -> None:
            pass

        def drawEllipse(self, *_args: Any) -> None:
            pass

        def end(self) -> None:
            pass

    class QColor:
        def __init__(self, *_args: Any) -> None:
            pass

    class QPen:
        def __init__(self, *_args: Any) -> None:
            pass

    class QWheelEvent:
        pass

    class QMouseEvent:
        pass

    class QCloseEvent:
        def __init__(self) -> None:
            self._accepted = True

        def accept(self) -> None:
            self._accepted = True

        def ignore(self) -> None:
            self._accepted = False

        def isAccepted(self) -> bool:
            return self._accepted

    qt_gui = types.ModuleType("PySide6.QtGui")
    qt_gui.QIcon = QIcon
    qt_gui.QPixmap = QPixmap
    qt_gui.QImage = QImage
    qt_gui.QPainter = QPainter
    qt_gui.QColor = QColor
    qt_gui.QPen = QPen
    qt_gui.QWheelEvent = QWheelEvent
    qt_gui.QMouseEvent = QMouseEvent
    qt_gui.QCloseEvent = QCloseEvent

    # --- QtSvg ---
    class QSvgRenderer:
        def __init__(self, *_args: Any) -> None:
            pass

        def render(self, _painter: Any) -> None:
            pass

    qt_svg = types.ModuleType("PySide6.QtSvg")
    qt_svg.QSvgRenderer = QSvgRenderer

    # --- QtWidgets ---
    class QWidget:
        def __init__(self, parent: Any = None) -> None:
            self._parent = parent
            self._enabled = True
            self._visible = True
            self._signals_blocked = False
            self._object_name = ""
            self._style_sheet = ""
            self._tooltip = ""
            self._layout_obj: Any = None
            self._w = 100
            self._h = 30
            self.close_events: List[QCloseEvent] = []

        def setEnabled(self, enabled: bool) -> None:
            self._enabled = bool(enabled)

        def isEnabled(self) -> bool:
            return self._enabled

        def setVisible(self, visible: bool) -> None:
            self._visible = bool(visible)

        def isVisible(self) -> bool:
            return self._visible

        def show(self) -> None:
            self._visible = True

        def hide(self) -> None:
            self._visible = False

        def blockSignals(self, block: bool) -> bool:
            prev = self._signals_blocked
            self._signals_blocked = bool(block)
            return prev

        def sender(self) -> Any:
            return _active_signal_senders[-1] if _active_signal_senders else None

        def setObjectName(self, name: str) -> None:
            self._object_name = name

        def objectName(self) -> str:
            return self._object_name

        def setStyleSheet(self, qss: str) -> None:
            self._style_sheet = qss

        def styleSheet(self) -> str:
            return self._style_sheet

        def setToolTip(self, tip: str) -> None:
            self._tooltip = tip

        def toolTip(self) -> str:
            return self._tooltip

        def setFixedWidth(self, w: int) -> None:
            self._w = w

        def setFixedHeight(self, h: int) -> None:
            self._h = h

        def setFixedSize(self, w: int, h: int) -> None:
            self._w, self._h = w, h

        def setMinimumWidth(self, w: int) -> None:
            self._w = max(self._w, w)

        def resize(self, w: int, h: int) -> None:
            self._w, self._h = w, h

        def width(self) -> int:
            return self._w

        def height(self) -> int:
            return self._h

        def rect(self) -> _Rect:
            return _Rect(self._w, self._h)

        def setGeometry(self, *_args: Any) -> None:
            pass

        def setCursor(self, *_args: Any) -> None:
            pass

        def setAttribute(self, *_args: Any) -> None:
            pass

        def setSizePolicy(self, *_args: Any) -> None:
            pass

        def update(self) -> None:
            pass

        def layout(self) -> Any:
            return self._layout_obj

        def closeEvent(self, event: QCloseEvent) -> None:
            event.accept()

        def close(self) -> bool:
            ev = QCloseEvent()
            self.close_events.append(ev)
            self.closeEvent(ev)
            return ev.isAccepted()

    class QMainWindow(QWidget):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._title = ""
            self._central: Any = None

        def setWindowTitle(self, title: str) -> None:
            self._title = title

        def windowTitle(self) -> str:
            return self._title

        def setCentralWidget(self, w: QWidget) -> None:
            self._central = w

        def centralWidget(self) -> Any:
            return self._central

    class QApplication:
        def __init__(self, _argv: Any = None) -> None:
            pass

        def exec(self) -> int:
            return 0

    class _BoxLayout:
        def __init__(self, parent: Any = None) -> None:
            self.children: List[Any] = []
            if isinstance(parent, QWidget):
                parent._layout_obj = self

        def setContentsMargins(self, *_args: Any) -> None:
            pass

        def setSpacing(self, *_args: Any) -> None:
            pass

        def addWidget(self, w: Any, **_kwargs: Any) -> None:
            self.children.append(w)

        def addLayout(self, lay: Any, **_kwargs: Any) -> None:
            self.children.append(lay)

        def addStretch(self, *_args: Any) -> None:
            pass

    class QVBoxLayout(_BoxLayout):
        pass

    class QHBoxLayout(_BoxLayout):
        pass

    class QFrame(QWidget):
        pass

    class QScrollArea(QWidget):
        def setWidgetResizable(self, _resizable: bool) -> None:
            pass

        def setHorizontalScrollBarPolicy(self, _policy: Any) -> None:
            pass

        def setVerticalScrollBarPolicy(self, _policy: Any) -> None:
            pass

        def setWidget(self, w: QWidget) -> None:
            self._content = w

    class QLabel(QWidget):
        def __init__(self, text: Any = "", parent: Any = None) -> None:
            if isinstance(text, QWidget) and parent is None:
                parent = text
                text = ""
            super().__init__(parent)
            self._text = str(text)

        def setText(self, text: str) -> None:
            self._text = str(text)

        def text(self) -> str:
            return self._text

        def setAlignment(self, *_args: Any) -> None:
            pass

    class QPushButton(QWidget):
        clicked = Signal()

        def __init__(self, text: str = "", parent: Any = None) -> None:
            super().__init__(parent)
            self._text = str(text)
            self._icon: Any = None

        def setText(self, text: str) -> None:
            self._text = str(text)

        def text(self) -> str:
            return self._text

        def setIcon(self, icon: Any) -> None:
            self._icon = icon

        def icon(self) -> Any:
            return self._icon

    class QComboBox(QWidget):
        currentTextChanged = Signal(str)

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._items: List[str] = []
            self._current = ""

        def addItems(self, items: List[str]) -> None:
            self._items.extend(items)
            if self._items and not self._current:
                self._current = self._items[0]

        def setCurrentText(self, text: str) -> None:
            changed = text != self._current
            self._current = text
            if changed:
                self.currentTextChanged.emit(text)

        def currentText(self) -> str:
            return self._current

    class QLineEdit(QWidget):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._text = ""
            self._readonly = False

        def setPlaceholderText(self, _text: str) -> None:
            pass

        def setReadOnly(self, ro: bool) -> None:
            self._readonly = bool(ro)

        def isReadOnly(self) -> bool:
            return self._readonly

        def setText(self, text: str) -> None:
            self._text = str(text)

        def text(self) -> str:
            return self._text

        def setCursorPosition(self, _pos: int) -> None:
            pass

    class QCheckBox(QWidget):
        toggled = Signal(bool)

        def __init__(self, text: str = "", parent: Any = None) -> None:
            super().__init__(parent)
            self._text = text
            self._checked = False

        def isChecked(self) -> bool:
            return self._checked

        def setChecked(self, val: bool) -> None:
            if val != self._checked:
                self._checked = bool(val)
                self.toggled.emit(self._checked)

    class QSlider(QWidget):
        valueChanged = Signal(int)

        def __init__(self, _orientation: Any = None, parent: Any = None) -> None:
            super().__init__(parent)
            self._min = 0
            self._max = 100
            self._val = 0

        def setRange(self, lo: int, hi: int) -> None:
            self._min, self._max = lo, hi

        def setValue(self, val: int) -> None:
            val = int(val)
            changed = val != self._val
            self._val = val
            if changed:
                self.valueChanged.emit(val)

        def value(self) -> int:
            return self._val

    class QSpinBox(QWidget):
        valueChanged = Signal(int)

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._val = 0

        def setRange(self, _lo: int, _hi: int) -> None:
            pass

        def setValue(self, val: int) -> None:
            self._val = int(val)

        def value(self) -> int:
            return self._val

    class QProgressBar(QWidget):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._val = 0

        def setRange(self, _lo: int, _hi: int) -> None:
            pass

        def setValue(self, val: int) -> None:
            self._val = int(val)

        def value(self) -> int:
            return self._val

        def setTextVisible(self, _vis: bool) -> None:
            pass

    class QSizePolicy:
        class Policy:
            Expanding = 1

    class QGraphicsPixmapItem:
        def __init__(self, pixmap: Any = None) -> None:
            self.pixmap = pixmap

    class QGraphicsScene:
        def __init__(self, parent: Any = None) -> None:
            self._parent = parent
            self.items: List[Any] = []
            self._rect: Any = QRectF()

        def clear(self) -> None:
            self.items.clear()

        def addPixmap(self, pixmap: QPixmap) -> QGraphicsPixmapItem:
            item = QGraphicsPixmapItem(pixmap)
            self.items.append(item)
            return item

        def setSceneRect(self, rect: Any) -> None:
            self._rect = rect

        def sceneRect(self) -> Any:
            return self._rect

    class QGraphicsView(QWidget):
        class DragMode:
            ScrollHandDrag = 1

        class ViewportAnchor:
            AnchorUnderMouse = 1
            AnchorViewCenter = 2

        def __init__(self, scene_or_parent: Any = None, parent: Any = None) -> None:
            if isinstance(scene_or_parent, QGraphicsScene):
                super().__init__(parent)
                self._scene = scene_or_parent
            else:
                super().__init__(scene_or_parent)
                self._scene = None
            self._viewport = QWidget(self)

        def setScene(self, scene: QGraphicsScene) -> None:
            self._scene = scene

        def setRenderHint(self, *_args: Any) -> None:
            pass

        def setDragMode(self, *_args: Any) -> None:
            pass

        def setTransformationAnchor(self, *_args: Any) -> None:
            pass

        def setResizeAnchor(self, *_args: Any) -> None:
            pass

        def setVerticalScrollBarPolicy(self, *_args: Any) -> None:
            pass

        def setHorizontalScrollBarPolicy(self, *_args: Any) -> None:
            pass

        def fitInView(self, *_args: Any) -> None:
            pass

        def scale(self, *_args: Any) -> None:
            pass

        def viewport(self) -> QWidget:
            return self._viewport

        def mapToScene(self, pt: Any) -> Any:
            return pt

        def centerOn(self, *_args: Any) -> None:
            pass

        def resizeEvent(self, _event: Any) -> None:
            pass

    class QDialog(QWidget):
        instances: List["QDialog"] = []
        auto_trigger_save: bool = False

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._title = ""
            self.accepted = False
            QDialog.instances.append(self)

        def setWindowTitle(self, title: str) -> None:
            self._title = title

        def exec(self) -> int:
            if QDialog.auto_trigger_save and hasattr(self, "_on_save"):
                self._on_save()
            return 1 if self.accepted else 0

        def accept(self) -> None:
            self.accepted = True

        def reject(self) -> None:
            self.accepted = False

    class QFileDialog:
        next_open_file: tuple[str, str] = ("", "")
        next_dir: str = ""
        next_save_file: tuple[str, str] = ("", "")
        last_save_default_name: str = ""

        @classmethod
        def getOpenFileName(cls, *_args: Any) -> tuple[str, str]:
            return cls.next_open_file

        @classmethod
        def getExistingDirectory(cls, *_args: Any) -> str:
            return cls.next_dir

        @classmethod
        def getSaveFileName(
            cls, _parent: Any = None, _title: str = "", dir_or_name: str = "", _flt: str = ""
        ) -> tuple[str, str]:
            cls.last_save_default_name = dir_or_name
            return cls.next_save_file

    class QMessageBox:
        calls: List[tuple[str, str, str]] = []

        @classmethod
        def information(cls, _parent: Any, title: str, text: str) -> None:
            cls.calls.append(("info", title, text))

        @classmethod
        def warning(cls, _parent: Any, title: str, text: str) -> None:
            cls.calls.append(("warning", title, text))

        @classmethod
        def critical(cls, _parent: Any, title: str, text: str) -> None:
            cls.calls.append(("critical", title, text))

    qt_widgets = types.ModuleType("PySide6.QtWidgets")
    qt_widgets.QWidget = QWidget
    qt_widgets.QMainWindow = QMainWindow
    qt_widgets.QApplication = QApplication
    qt_widgets.QVBoxLayout = QVBoxLayout
    qt_widgets.QHBoxLayout = QHBoxLayout
    qt_widgets.QFrame = QFrame
    qt_widgets.QScrollArea = QScrollArea
    qt_widgets.QLabel = QLabel
    qt_widgets.QPushButton = QPushButton
    qt_widgets.QComboBox = QComboBox
    qt_widgets.QLineEdit = QLineEdit
    qt_widgets.QCheckBox = QCheckBox
    qt_widgets.QSlider = QSlider
    qt_widgets.QSpinBox = QSpinBox
    qt_widgets.QProgressBar = QProgressBar
    qt_widgets.QSizePolicy = QSizePolicy
    qt_widgets.QGraphicsPixmapItem = QGraphicsPixmapItem
    qt_widgets.QGraphicsScene = QGraphicsScene
    qt_widgets.QGraphicsView = QGraphicsView
    qt_widgets.QDialog = QDialog
    qt_widgets.QFileDialog = QFileDialog
    qt_widgets.QMessageBox = QMessageBox

    pyside_pkg = types.ModuleType("PySide6")
    pyside_pkg.QtCore = qt_core
    pyside_pkg.QtGui = qt_gui
    pyside_pkg.QtSvg = qt_svg
    pyside_pkg.QtWidgets = qt_widgets

    stubs["PySide6"] = pyside_pkg
    stubs["PySide6.QtCore"] = qt_core
    stubs["PySide6.QtGui"] = qt_gui
    stubs["PySide6.QtSvg"] = qt_svg
    stubs["PySide6.QtWidgets"] = qt_widgets

    # --- Torch / basicsr / realesrgan stubs ---
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr)

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def unsqueeze(self, axis: int) -> "_FakeTensor":
            return _FakeTensor(np.expand_dims(self._arr, axis=axis))

        def squeeze(self) -> "_FakeTensor":
            return _FakeTensor(np.squeeze(self._arr))

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def to(self, _device: Any) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def min(self) -> float:
            return float(self._arr.min())

        def max(self) -> float:
            return float(self._arr.max())

        def __getitem__(self, idx: Any) -> "_FakeTensor":
            return _FakeTensor(self._arr[idx])

    class _Device:
        def __init__(self, name: str = "cpu") -> None:
            self.type = str(name).split(":")[0]
            self._name = str(name)

        def __str__(self) -> str:
            return self._name

    class _Module:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def named_modules(self):
            return []

        def load_state_dict(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def to(self, *_args: Any, **_kwargs: Any) -> "_Module":
            return self

        def eval(self) -> "_Module":
            return self

        def register_forward_hook(self, _fn: Callable) -> Any:
            return types.SimpleNamespace(remove=lambda: None)

        def __call__(self, x: Any) -> Any:
            return self.forward(x)

        def forward(self, x: Any) -> Any:
            return x

    torch_nn = types.ModuleType("torch.nn")
    torch_nn.Module = _Module
    torch_nn.Sequential = _Module
    torch_nn.Conv2d = _Module
    torch_nn.ReLU = _Module
    torch_nn.MaxPool2d = _Module
    torch_nn.ConvTranspose2d = _Module

    torch_mod = types.ModuleType("torch")
    torch_mod.nn = torch_nn
    torch_mod.Tensor = _FakeTensor
    torch_mod.float16 = "float16"
    torch_mod.float32 = "float32"
    torch_mod.device = _Device
    torch_mod.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
        mem_get_info=lambda: (4 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024),
    )
    torch_mod.is_tensor = lambda x: isinstance(x, _FakeTensor)
    torch_mod.no_grad = contextlib.nullcontext
    torch_mod.from_numpy = lambda arr: _FakeTensor(arr)
    torch_mod.sigmoid = lambda t: _FakeTensor(1.0 / (1.0 + np.exp(-t.numpy())))
    torch_mod.cat = lambda ts, dim=0: _FakeTensor(
        np.concatenate([t.numpy() for t in ts], axis=dim)
    )
    torch_mod.load = lambda *_a, **_kw: {}

    class RRDBNet(_Module):
        def __init__(self, **_kwargs: Any) -> None:
            super().__init__()
            self.scale = _kwargs.get("scale", 4)

    class RealESRGANer:
        def __init__(self, **kwargs: Any) -> None:
            self.scale = kwargs.get("scale", 4)
            self.model_path = kwargs.get("model_path", "")
            self.model = kwargs.get("model")
            self.tile_pad = kwargs.get("tile_pad")
            self.tile = kwargs.get("tile", 0)
            self.tile_size = kwargs.get("tile", 0)

        def tile_process(self) -> None:
            raise AssertionError("the upstream tile loop must not be used")

        def enhance(self, img: np.ndarray, outscale: int = 4):
            h, w = img.shape[:2]
            up = cv2.resize(
                img, (w * outscale, h * outscale), interpolation=cv2.INTER_NEAREST
            )
            return up, None

    basicsr_pkg = types.ModuleType("basicsr")
    basicsr_archs = types.ModuleType("basicsr.archs")
    basicsr_rrdb = types.ModuleType("basicsr.archs.rrdbnet_arch")
    basicsr_rrdb.RRDBNet = RRDBNet
    basicsr_pkg.archs = basicsr_archs
    basicsr_archs.rrdbnet_arch = basicsr_rrdb

    realesrgan_mod = types.ModuleType("realesrgan")
    realesrgan_mod.RealESRGANer = RealESRGANer

    stubs["torch"] = torch_mod
    stubs["torch.nn"] = torch_nn
    stubs["basicsr"] = basicsr_pkg
    stubs["basicsr.archs"] = basicsr_archs
    stubs["basicsr.archs.rrdbnet_arch"] = basicsr_rrdb
    stubs["realesrgan"] = realesrgan_mod

    return stubs


def setUpModule() -> None:
    global _SAVED_SYS_MODULES, workers_mod, sidebar_mod, main_mod
    global processing_mod, models_mod, utils_mod

    _SAVED_SYS_MODULES = dict(sys.modules)
    try:
        for mod_name in list(sys.modules.keys()):
            if mod_name == "gui_pyside" or mod_name.startswith("gui_pyside."):
                sys.modules.pop(mod_name, None)

        sys.modules.update(_build_scoped_stubs())

        import gui_pyside.main as _main
        import gui_pyside.models as _models
        import gui_pyside.processing as _processing
        import gui_pyside.sidebar as _sidebar
        import gui_pyside.utils as _utils
        import gui_pyside.workers as _workers

        workers_mod = _workers
        sidebar_mod = _sidebar
        main_mod = _main
        processing_mod = _processing
        models_mod = _models
        utils_mod = _utils
    except Exception:
        sys.modules.clear()
        sys.modules.update(_SAVED_SYS_MODULES)
        _SAVED_SYS_MODULES = None
        raise


def tearDownModule() -> None:
    global _SAVED_SYS_MODULES, workers_mod, sidebar_mod, main_mod
    global processing_mod, models_mod, utils_mod

    if _SAVED_SYS_MODULES is not None:
        sys.modules.clear()
        sys.modules.update(_SAVED_SYS_MODULES)
        _SAVED_SYS_MODULES = None

    workers_mod = None
    sidebar_mod = None
    main_mod = None
    processing_mod = None
    models_mod = None
    utils_mod = None


def _make_dummy_upsampler(scale: int = 4) -> Any:
    class _DummyUpsampler:
        def __init__(self, s: int) -> None:
            self.scale = s
            self.tile = 0
            self.tile_size = 0

        def enhance(self, img: np.ndarray, outscale: int = 4):
            h, w = img.shape[:2]
            return (
                cv2.resize(
                    img,
                    (w * outscale, h * outscale),
                    interpolation=cv2.INTER_NEAREST,
                ),
                None,
            )

    return _DummyUpsampler(scale)


class FakeModelManager:
    """Controllable ModelManager double for deterministic pipeline & UI tests."""

    def __init__(self, initial_scale: Optional[int] = 4) -> None:
        self.device = sys.modules["torch"].device("cpu")
        self.model = (
            types.SimpleNamespace(scale=initial_scale)
            if initial_scale is not None
            else None
        )
        self.upsampler = (
            _make_dummy_upsampler(initial_scale)
            if initial_scale is not None
            else None
        )
        self.face_enhancer: Any = None
        self.face_enhancer_scale: Optional[int] = None
        self.scratch_model: Any = None
        self.feature_maps: List[Any] = []
        self._state_lock = contextlib.nullcontext()
        self.load_esrgan_calls: List[int] = []
        self.load_scratch_calls: int = 0
        self.load_face_calls: List[int] = []
        self.enhance_calls: List[tuple[tuple[int, ...], int, int]] = []
        self.texture_calls: int = 0
        self.cleanup_calls: int = 0

    def load_esrgan(self, scale: int) -> None:
        self.load_esrgan_calls.append(scale)
        self.model = types.SimpleNamespace(scale=scale)
        self.upsampler = _make_dummy_upsampler(scale)
        self.face_enhancer = None
        self.face_enhancer_scale = None

    def load_scratch_model_if_needed(self) -> None:
        self.load_scratch_calls += 1
        if self.scratch_model is None:
            torch_ref = sys.modules["torch"]
            self.scratch_model = lambda t: torch_ref.from_numpy(
                np.full(t.shape, -5.0, dtype=np.float32)
            )

    def load_face_enhancer(self, scale: int) -> None:
        self.load_face_calls.append(scale)
        self.face_enhancer_scale = scale

        class _FakeFaceEnhancer:
            def __init__(self) -> None:
                self.calls: int = 0

            def enhance(
                self,
                img: np.ndarray,
                has_aligned: bool = False,
                only_center_face: bool = False,
                paste_back: bool = True,
            ):
                self.calls += 1
                h, w = img.shape[:2]
                face_sr = np.full(
                    (h * scale, w * scale, 3), 200, dtype=np.uint8
                )
                return None, None, face_sr

        self.face_enhancer = _FakeFaceEnhancer()

    def enhance_faces(self, img: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, bool]:
        _, _, output = self.face_enhancer.enhance(
            img, has_aligned=False, only_center_face=False, paste_back=True
        )
        return output, True

    def enhance(self, img: np.ndarray, scale: int, tile: int = 0, **_options: Any):
        self.enhance_calls.append((img.shape, scale, tile))
        if self.upsampler is None:
            raise RuntimeError("Model not loaded")
        return self.upsampler.enhance(img, outscale=scale)

    def apply_texture_generation(
        self, bgr_img: np.ndarray, cancel_check: Optional[Callable[[], bool]] = None
    ) -> np.ndarray:
        if cancel_check and cancel_check():
            raise processing_mod.UserCancelledError("Cancelled")
        self.texture_calls += 1
        return np.clip(bgr_img.astype(np.int16) + 5, 0, 255).astype(np.uint8)

    def cleanup(self) -> None:
        self.cleanup_calls += 1


class TestGuiPySideAppFixes(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir_obj = tempfile.TemporaryDirectory()
        self.tmp_dir = self.tmp_dir_obj.name
        qt_widgets = sys.modules["PySide6.QtWidgets"]
        qt_core = sys.modules["PySide6.QtCore"]
        qt_widgets.QMessageBox.calls.clear()
        qt_widgets.QDialog.instances.clear()
        qt_widgets.QDialog.auto_trigger_save = False
        qt_core.QTimer.scheduled_single_shots.clear()

    def tearDown(self) -> None:
        self.tmp_dir_obj.cleanup()

    def _create_window(self) -> Any:
        cfg_path = os.path.join(self.tmp_dir, "output_config.json")
        out_dir = os.path.join(self.tmp_dir, "outputs")
        with patch.object(main_mod, "ModelManager", return_value=FakeModelManager(4)):
            win = main_mod.MainWindow()
        win.config_path = cfg_path
        win.default_output_dir = out_dir
        return win

    def _finish_initial_model_load(self, win: Any) -> None:
        if win._model_worker is not None and win._model_worker.isRunning():
            win._model_worker._running = False
            win._model_worker.finished.emit(True, "Model x4 loaded")

    def _write_solid_image(
        self, path: str, bgr: tuple[int, int, int], size: tuple[int, int] = (16, 16)
    ) -> np.ndarray:
        img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        img[:, :] = bgr
        utils_mod.save_image(path, img)
        return img

    # ------------------------------------------------------------------
    # Fix 1: closeEvent tracks ALL QThread workers and never accepts early
    # ------------------------------------------------------------------

    def test_close_event_defers_while_model_load_worker_running_and_closes_on_finish(self) -> None:
        win = self._create_window()
        model_worker = win._model_worker
        self.assertIsNotNone(model_worker)
        self.assertTrue(model_worker.isRunning())

        # Attempt to close while ModelLoadWorker is still running
        accepted = win.close()
        self.assertFalse(accepted)
        self.assertTrue(win._close_pending)
        self.assertTrue(model_worker.isInterruptionRequested())
        self.assertFalse(win.sidebar.isEnabled())
        self.assertIn("Closing", win.statusbar.status_label.text())
        # cleanup() must not run while worker is still active
        self.assertEqual(win.model_manager.cleanup_calls, 0)

        # Duplicate close attempts while still running must also be ignored
        self.assertFalse(win.close())

        # Once ModelLoadWorker finishes, deferred self.close() runs and accepts
        model_worker._running = False
        model_worker.finished.emit(False, "Cancelled")

        self.assertFalse(win._close_pending)
        self.assertTrue(win.close_events[-1].isAccepted())
        self.assertEqual(win.model_manager.cleanup_calls, 1)

    def test_close_event_waits_for_both_process_and_batch_workers_past_timeout(self) -> None:
        win = self._create_window()
        self._finish_initial_model_load(win)

        img_path = os.path.join(self.tmp_dir, "a.png")
        img_a = self._write_solid_image(img_path, (40, 80, 120))

        proc_worker = workers_mod.ProcessWorker(
            win.model_manager, img_a, img_path, None, {"scale": 4}, self.tmp_dir
        )
        batch_worker = workers_mod.BatchWorker(
            win.model_manager, [img_path], {"scale": 4}, self.tmp_dir
        )
        proc_worker.start()
        batch_worker.start()
        win._process_worker = proc_worker
        win._batch_worker = batch_worker

        # Both workers stay running past the brief wait (simulating >3s task)
        self.assertFalse(win.close())
        self.assertTrue(proc_worker.isInterruptionRequested())
        self.assertTrue(batch_worker.isInterruptionRequested())
        self.assertTrue(win._close_pending)

        # First worker stops -> second is still running -> must NOT accept close yet
        close_count_before = len(win.close_events)
        proc_worker._running = False
        proc_worker.finished.emit(False, "Cancelled")
        self.assertEqual(len(win.close_events), close_count_before)
        self.assertTrue(win._close_pending)

        # Second worker stops -> all QThreads stopped -> re-invokes close() and accepts
        batch_worker._running = False
        batch_worker.finished.emit(False, "Batch cancelled", [])
        self.assertEqual(len(win.close_events), close_count_before + 1)
        self.assertTrue(win.close_events[-1].isAccepted())
        self.assertFalse(win._close_pending)
        self.assertEqual(win.model_manager.cleanup_calls, 1)

    def test_close_event_tracks_superseded_model_worker_and_accepts_when_brief_wait_succeeds(self) -> None:
        win = self._create_window()
        first_model_worker = win._model_worker
        self.assertTrue(first_model_worker.isRunning())

        # Trigger a scale change while first_model_worker is still running
        win._on_scale_changed(2)
        second_model_worker = win._model_worker
        self.assertIsNot(first_model_worker, second_model_worker)
        self.assertTrue(second_model_worker.isRunning())

        # Make second_model_worker exit during wait(), while first stays running
        second_model_worker.on_wait = lambda w, _ms: setattr(w, "_running", False)
        self.assertFalse(win.close())
        self.assertTrue(first_model_worker.isInterruptionRequested())
        self.assertTrue(win._close_pending)

        # Now finish first_model_worker -> window finally closes cleanly
        first_model_worker._running = False
        first_model_worker.finished.emit(False, "Cancelled")
        self.assertTrue(win.close_events[-1].isAccepted())

    # ------------------------------------------------------------------
    # Fix 2: Opening B while A is processing never labels A as B or mixes B+A
    # ------------------------------------------------------------------

    def test_opening_b_while_a_runs_keeps_a_disk_name_and_never_pollutes_b_state(self) -> None:
        win = self._create_window()
        self._finish_initial_model_load(win)

        path_a = os.path.join(self.tmp_dir, "photo_A.png")
        path_b = os.path.join(self.tmp_dir, "photo_B.png")
        self._write_solid_image(path_a, (20, 40, 200), size=(12, 12))
        self._write_solid_image(path_b, (200, 30, 10), size=(20, 16))

        qt_widgets = sys.modules["PySide6.QtWidgets"]
        qt_widgets.QFileDialog.next_open_file = (path_a, "")
        win.open_image()
        self.assertEqual(win.input_path, path_a)

        # Start single-image restoration on A
        win.start_processing()
        worker_a = win._process_worker
        self.assertIsNotNone(worker_a)
        self.assertEqual(worker_a.input_path, path_a)

        # While A is still processing, user opens image B
        qt_widgets.QFileDialog.next_open_file = (path_b, "")
        win.open_image()
        self.assertEqual(win.input_path, path_b)
        self.assertIsNone(win.img_output)
        self.assertEqual(win.display.lbl_filename_in.text(), "Input: photo_B.png")
        self.assertEqual(win.display.lbl_filename_out.text(), "")

        # Now ProcessWorker A executes and emits image_ready + finished
        worker_a._running = False
        worker_a.run()

        # (a) Files saved in worker_a.run_dir strictly use A's name and A's pixels
        self.assertTrue(os.path.basename(worker_a.run_dir).endswith("_photo_A"))
        self.assertTrue(os.path.isfile(os.path.join(worker_a.run_dir, "photo_A_x4.png")))
        self.assertTrue(os.path.isfile(os.path.join(worker_a.run_dir, "photo_A_input.png")))
        self.assertFalse(os.path.exists(os.path.join(worker_a.run_dir, "photo_B_x4.png")))

        # (b) B's active UI state is untouched; A's SR output is NOT bound to B
        self.assertEqual(win.input_path, path_b)
        self.assertIsNone(win.img_output)
        self.assertIsNone(win._output_img)
        self.assertIsNone(win._output_input_img)
        self.assertEqual(win.display.lbl_filename_in.text(), "Input: photo_B.png")
        self.assertEqual(win.display.lbl_filename_out.text(), "")
        self.assertFalse(win.display.btn_compare.isEnabled())
        self.assertFalse(win.display.btn_save.isEnabled())
        self.assertEqual(win.sidebar.lbl_res_in.text(), "In: 20 x 16")
        self.assertEqual(win.sidebar.lbl_res_out.text(), "Out: -- x --")

        # Attempting save_comparison() must be a no-op and never pair B with A's SR
        win.save_comparison()
        self.assertEqual(len(qt_widgets.QDialog.instances), 0)

    def test_comparison_and_save_result_use_bound_task_snapshot_when_a_is_current(self) -> None:
        win = self._create_window()
        self._finish_initial_model_load(win)
        win.scale_factor = 2
        win.model_manager.load_esrgan(2)

        path_a = os.path.join(self.tmp_dir, "vintage_A.png")
        path_b = os.path.join(self.tmp_dir, "intruder_B.png")
        img_a = self._write_solid_image(path_a, (15, 180, 35), size=(16, 16))
        img_b = self._write_solid_image(path_b, (240, 10, 240), size=(16, 16))

        qt_widgets = sys.modules["PySide6.QtWidgets"]
        qt_widgets.QFileDialog.next_open_file = (path_a, "")
        win.open_image()

        win.start_processing()
        worker_a = win._process_worker
        worker_a._running = False
        worker_a.run()

        self.assertIsNotNone(win.img_output)
        self.assertEqual(win.display.lbl_filename_out.text(), "Output: vintage_A_x2.png")
        self.assertEqual(win._output_input_path, path_a)
        self.assertEqual(win._output_scale, 2)

        # Simulate UI scale change (x2 -> x4) and even direct field mutation after A finished
        win.scale_factor = 4
        win.input_path = path_b
        win.img_input = img_b

        captured_comp: Dict[str, Any] = {}

        def _spy_make_comparison(lr_bgr, sr_bgr, scale, base_name, out_dir):
            captured_comp["lr_mean"] = tuple(np.round(lr_bgr.mean(axis=(0, 1))).astype(int))
            captured_comp["scale"] = scale
            captured_comp["base_name"] = base_name
            return os.path.join(out_dir, "pair.png"), os.path.join(out_dir, "grid.png")

        qt_widgets.QDialog.auto_trigger_save = True
        with patch.object(main_mod, "make_comparison_images", side_effect=_spy_make_comparison):
            win.save_comparison()

        # Comparison strictly used A's snapshot (greenish BGR ~(15, 180, 35), scale 2, name vintage_A)
        self.assertEqual(captured_comp["base_name"], "vintage_A")
        self.assertEqual(captured_comp["scale"], 2)
        self.assertAlmostEqual(captured_comp["lr_mean"][1], int(img_a[:, :, 1].mean()), delta=2)

        # Save Result also defaults to vintage_A_x2.png
        save_dest = os.path.join(self.tmp_dir, "manual_save.png")
        qt_widgets.QFileDialog.next_save_file = (save_dest, "PNG (*.png)")
        win.save_result()
        self.assertEqual(qt_widgets.QFileDialog.last_save_default_name, "vintage_A_x2.png")
        self.assertTrue(os.path.isfile(save_dest))

    # ------------------------------------------------------------------
    # Fix 3: Sidebar locks controls during batch & BatchWorker snapshots settings/scale
    # ------------------------------------------------------------------

    def test_sidebar_set_batch_running_locks_and_restores_controls_cleanly(self) -> None:
        sb = sidebar_mod.SidebarWidget()
        controls = (
            sb.combo_scale,
            sb.btn_output_dir,
            sb.chk_face,
            sb.chk_scratch,
            sb.slider_face_blend,
            sb.slider_natural_blend,
            sb.slider_texture_boost,
            sb.slider_film_grain,
            sb.spin_batch_retry,
        )
        for ctrl in controls:
            self.assertTrue(ctrl.isEnabled())

        # Lock via set_batch_running(True) (and idempotent second call)
        sb.set_batch_running(True)
        sb.set_batch_state(True)
        for ctrl in controls:
            self.assertFalse(ctrl.isEnabled())
        self.assertFalse(sb.btn_start.isEnabled())
        self.assertFalse(sb.btn_batch.isEnabled())
        self.assertTrue(sb.btn_cancel.isEnabled())

        # Unlock via set_batch_running(False) restores prior enabled states
        sb.set_batch_running(False)
        for ctrl in controls:
            self.assertTrue(ctrl.isEnabled())
        self.assertTrue(sb.btn_start.isEnabled())
        self.assertTrue(sb.btn_batch.isEnabled())
        self.assertFalse(sb.btn_cancel.isEnabled())

    def test_batch_worker_snapshots_settings_and_reloads_mismatched_esrgan_scale(self) -> None:
        mm = FakeModelManager(initial_scale=4)
        img_path = os.path.join(self.tmp_dir, "sample.png")
        self._write_solid_image(img_path, (90, 90, 90), size=(10, 10))
        out_dir = os.path.join(self.tmp_dir, "batch_scale_out")

        mutable_settings: Dict[str, Any] = {
            "scale": 2,
            "face_enhance": False,
            "scratch_repair": False,
            "natural_blend": 0.0,
            "texture_boost": 0.0,
            "film_grain": 0.0,
        }
        worker = workers_mod.BatchWorker(mm, [img_path], mutable_settings, out_dir)

        # Mutate caller dict after BatchWorker creation
        mutable_settings["scale"] = 4
        mutable_settings["face_enhance"] = True
        self.assertEqual(worker.settings["scale"], 2)
        self.assertFalse(worker.settings["face_enhance"])

        # Run batch: model_manager had x4 loaded, so BatchWorker must load x2
        worker.run()
        self.assertEqual(mm.load_esrgan_calls, [2])
        saved_file = os.path.join(out_dir, "sample_x2.png")
        self.assertTrue(os.path.isfile(saved_file))
        out_img = utils_mod.read_image(saved_file)
        self.assertEqual(out_img.shape[:2], (20, 20))

        # Also verify MainWindow ignores scale_changed while batch is running
        win = self._create_window()
        self._finish_initial_model_load(win)
        worker.start()
        win._batch_worker = worker
        win._on_scale_changed(2)
        self.assertEqual(win.scale_factor, 4)
        worker._running = False

    # ------------------------------------------------------------------
    # Fix 4: BatchWorker avoids silent overwrite on colliding stems / existing files
    # ------------------------------------------------------------------

    def test_batch_worker_disambiguates_colliding_stems_and_existing_outputs(self) -> None:
        mm = FakeModelManager(initial_scale=2)
        in_dir = os.path.join(self.tmp_dir, "in_collide")
        sub_dir = os.path.join(in_dir, "sub")
        out_dir = os.path.join(self.tmp_dir, "out_collide")
        os.makedirs(sub_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)

        p_jpg = os.path.join(in_dir, "photo.jpg")
        p_png = os.path.join(in_dir, "Photo.PNG")  # Case-insensitive collision with photo.jpg
        p_dup = os.path.join(sub_dir, "photo.jpg")  # Same stem AND same ext in another folder
        p_existing = os.path.join(in_dir, "solo.png")

        self._write_solid_image(p_jpg, (200, 20, 20), size=(8, 8))
        self._write_solid_image(p_png, (20, 200, 20), size=(8, 8))
        self._write_solid_image(p_dup, (20, 20, 200), size=(8, 8))
        self._write_solid_image(p_existing, (120, 120, 30), size=(8, 8))

        # Pre-create solo_x2.png on disk to verify existing files are never overwritten
        preexisting_out = os.path.join(out_dir, "solo_x2.png")
        self._write_solid_image(preexisting_out, (255, 255, 255), size=(16, 16))

        settings = {
            "scale": 2,
            "face_enhance": False,
            "scratch_repair": False,
            "natural_blend": 0.0,
            "texture_boost": 0.0,
            "film_grain": 0.0,
        }
        worker = workers_mod.BatchWorker(
            mm, [p_jpg, p_png, p_dup, p_existing], settings, out_dir
        )
        finished_payload: List[Any] = []
        worker.finished.connect(lambda ok, msg, errs: finished_payload.append((ok, msg, errs)))
        worker.run()

        self.assertEqual(finished_payload, [(True, "Batch complete: 4 images", [])])
        self.assertEqual(len(worker.output_paths), 4)
        # All 4 batch outputs + 1 preexisting file = 5 distinct files on disk!
        folded_set = {os.path.abspath(p).casefold() for p in worker.output_paths}
        self.assertEqual(len(folded_set), 4)
        self.assertNotIn(os.path.abspath(preexisting_out).casefold(), folded_set)

        self.assertTrue(os.path.isfile(os.path.join(out_dir, "photo_jpg_x2.png")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "Photo_png_x2.png")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "photo_jpg_x2_1.png")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "solo_x2_1.png")))

        # Verify pre-existing solo_x2.png kept its original white pixels
        pre_after = utils_mod.read_image(preexisting_out)
        self.assertTrue(np.all(pre_after == 255))

        # Verify photo.jpg (blue-ish) and Photo.PNG (green-ish) did not overwrite each other
        out_jpg = utils_mod.read_image(os.path.join(out_dir, "photo_jpg_x2.png"))
        out_png = utils_mod.read_image(os.path.join(out_dir, "Photo_png_x2.png"))
        self.assertGreater(float(out_jpg[:, :, 0].mean()), 150.0)
        self.assertGreater(float(out_png[:, :, 1].mean()), 150.0)

    # ------------------------------------------------------------------
    # Fix 5: BatchWorker applies scratch_repair, face_enhance, texture & grain_cap
    # ------------------------------------------------------------------

    def test_batch_worker_applies_scratch_repair_face_enhance_texture_and_grain_cap(self) -> None:
        mm = FakeModelManager(initial_scale=2)
        in_path = os.path.join(self.tmp_dir, "portrait.png")
        out_dir = os.path.join(self.tmp_dir, "out_full_pipeline")
        self._write_solid_image(in_path, (60, 70, 80), size=(12, 12))

        scratch_calls: List[Any] = []
        grain_strengths: List[float] = []
        blend_alphas: List[float] = []

        orig_blend = workers_mod.blend_images
        orig_grain = workers_mod.apply_film_grain

        def _spy_scratch(img, model, device, thresh, radius):
            scratch_calls.append((img.shape, model is not None, thresh, radius))
            return np.clip(img.astype(np.int16) + 10, 0, 255).astype(np.uint8)

        def _spy_blend(img_a, img_b, alpha):
            blend_alphas.append(alpha)
            return orig_blend(img_a, img_b, alpha)

        def _spy_grain(img, strength):
            grain_strengths.append(strength)
            return orig_grain(img, strength)

        settings = {
            "scale": 2,
            "scratch_repair": True,
            "face_enhance": True,
            "face_blend": 0.75,
            "natural_blend": 0.0,
            "texture_boost": 0.0,
            "film_grain": 0.40,  # Should be capped to 0.02 when natural_blend<=0 and texture_boost<=0
        }

        with (
            patch.object(workers_mod, "apply_scratch_repair", side_effect=_spy_scratch),
            patch.object(workers_mod, "blend_images", side_effect=_spy_blend),
            patch.object(workers_mod, "apply_film_grain", side_effect=_spy_grain),
            patch.object(processing_mod, "TEXTURE_ENABLED", True),
            patch.object(processing_mod, "TEXTURE_MODEL_ID", "mock/texture-sd"),
        ):
            worker = workers_mod.BatchWorker(mm, [in_path], settings, out_dir)
            worker.run()

        self.assertEqual(mm.load_scratch_calls, 1)
        self.assertEqual(len(scratch_calls), 1)
        self.assertTrue(scratch_calls[0][1])  # scratch_model was loaded before repair
        self.assertEqual(mm.load_face_calls, [2])
        self.assertEqual(mm.face_enhancer.calls, 1)
        self.assertEqual(blend_alphas, [0.75])
        self.assertEqual(mm.texture_calls, 1)
        self.assertEqual(grain_strengths, [0.02])  # grain_cap enforced matching ProcessWorker!
        self.assertEqual(worker.errors, [])
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "portrait_x2.png")))

    def test_batch_worker_interruption_stops_cleanly_without_retries(self) -> None:
        mm = FakeModelManager(initial_scale=2)
        p1 = os.path.join(self.tmp_dir, "c1.png")
        p2 = os.path.join(self.tmp_dir, "c2.png")
        self._write_solid_image(p1, (50, 50, 50), size=(8, 8))
        self._write_solid_image(p2, (60, 60, 60), size=(8, 8))
        out_dir = os.path.join(self.tmp_dir, "out_cancel")

        worker = workers_mod.BatchWorker(
            mm,
            [p1, p2],
            {"scale": 2, "scratch_repair": True, "face_enhance": False},
            out_dir,
            retry_limit=3,
        )

        # Trigger interruption inside scratch model load on item 0
        def _interrupt_on_scratch() -> None:
            mm.load_scratch_calls += 1
            worker.requestInterruption()

        mm.load_scratch_model_if_needed = _interrupt_on_scratch  # type: ignore[method-assign]

        outcomes: List[Any] = []
        worker.finished.connect(lambda ok, msg, errs: outcomes.append((ok, msg, errs)))
        worker.run()

        # Must cancel immediately on attempt 0 without retrying 3 times or recording errors
        self.assertEqual(mm.load_scratch_calls, 1)
        self.assertEqual(mm.enhance_calls, [])
        self.assertEqual(outcomes, [(False, "Batch cancelled", [])])

    def test_main_window_run_batch_locks_and_unlocks_sidebar_end_to_end(self) -> None:
        win = self._create_window()
        self._finish_initial_model_load(win)

        batch_in = os.path.join(self.tmp_dir, "batch_in")
        os.makedirs(batch_in, exist_ok=True)
        self._write_solid_image(os.path.join(batch_in, "p1.jpg"), (40, 60, 80), size=(8, 8))
        self._write_solid_image(os.path.join(batch_in, "p1.png"), (80, 60, 40), size=(8, 8))

        qt_widgets = sys.modules["PySide6.QtWidgets"]
        qt_widgets.QFileDialog.next_dir = batch_in
        win._face_enhance = True
        win._scratch_repair = True

        win.run_batch()
        bw = win._batch_worker
        self.assertIsNotNone(bw)
        self.assertTrue(bw.isRunning())
        self.assertFalse(win.sidebar.combo_scale.isEnabled())
        self.assertFalse(win.sidebar.chk_face.isEnabled())
        self.assertFalse(win.sidebar.chk_scratch.isEnabled())

        # Mutate window settings while batch is in flight -> bw.settings stays snapshotted
        win._face_enhance = False
        win._scratch_repair = False
        self.assertTrue(bw.settings["face_enhance"])
        self.assertTrue(bw.settings["scratch_repair"])

        bw._running = False
        bw.run()

        # After finished signal, sidebar controls are cleanly restored
        self.assertTrue(win.sidebar.combo_scale.isEnabled())
        self.assertTrue(win.sidebar.chk_face.isEnabled())
        self.assertTrue(win.sidebar.chk_scratch.isEnabled())
        self.assertEqual(len(bw.output_paths), 2)

    def test_gt_metrics_from_stale_task_a_never_overwrite_image_b_metrics(self) -> None:
        win = self._create_window()
        self._finish_initial_model_load(win)

        path_a = os.path.join(self.tmp_dir, "a_lr.png")
        gt_a = os.path.join(self.tmp_dir, "a_gt.png")
        path_b = os.path.join(self.tmp_dir, "b_lr.png")
        self._write_solid_image(path_a, (100, 100, 100), size=(8, 8))
        self._write_solid_image(gt_a, (100, 100, 100), size=(32, 32))
        self._write_solid_image(path_b, (10, 200, 10), size=(8, 8))

        qt_widgets = sys.modules["PySide6.QtWidgets"]
        qt_widgets.QFileDialog.next_open_file = (path_a, "")
        win.open_image()
        qt_widgets.QFileDialog.next_open_file = (gt_a, "")
        win.load_gt()

        win.start_processing()
        worker_a = win._process_worker

        # Open B while A (with GT_A) is running
        qt_widgets.QFileDialog.next_open_file = (path_b, "")
        win.open_image()
        self.assertEqual(win.sidebar.lbl_psnr.text(), "PSNR: --")
        self.assertEqual(win.sidebar.lbl_gt_hint.text(), "Load GT for metrics")

        with patch.object(
            workers_mod,
            "calculate_metrics",
            return_value={"psnr": 42.5, "ssim": 0.9912, "lpips": None},
        ):
            worker_a._running = False
            worker_a.run()

        # A's metrics must NOT leak onto B's sidebar
        self.assertEqual(win.sidebar.lbl_psnr.text(), "PSNR: --")
        self.assertEqual(win.sidebar.lbl_ssim.text(), "SSIM: --")
        self.assertEqual(win.sidebar.lbl_gt_hint.text(), "Load GT for metrics")

    def test_mid_batch_external_file_creation_skips_already_claimed_path(self) -> None:
        claimed = {
            os.path.abspath(os.path.join(self.tmp_dir, "item_x4.png")).casefold(),
            os.path.abspath(os.path.join(self.tmp_dir, "item_x4_1.png")).casefold(),
        }
        existing = os.path.join(self.tmp_dir, "item_x4.png")
        self._write_solid_image(existing, (1, 2, 3), size=(4, 4))

        resolved = workers_mod._ensure_non_overwriting_path(existing, claimed)
        self.assertEqual(
            os.path.basename(resolved),
            "item_x4_2.png",
        )

    def test_all_worker_signals_connect_bound_methods_on_main_window(self) -> None:
        win = self._create_window()
        # 1. ModelLoadWorker created in MainWindow.__init__
        mw = win._model_worker
        self.assertIsNotNone(mw)
        for sig in (mw.progress, mw.finished):
            self.assertTrue(sig._slots)
            for slot in sig._slots:
                self.assertIsInstance(slot, types.MethodType)
                self.assertIs(slot.__self__, win)

        self._finish_initial_model_load(win)

        # 2. ProcessWorker created in start_processing()
        img_path = os.path.join(self.tmp_dir, "slot_check.png")
        self._write_solid_image(img_path, (30, 60, 90), size=(8, 8))
        qt_widgets = sys.modules["PySide6.QtWidgets"]
        qt_widgets.QFileDialog.next_open_file = (img_path, "")
        win.open_image()
        win.start_processing()
        pw = win._process_worker
        self.assertIsNotNone(pw)
        for sig in (pw.progress, pw.image_ready, pw.metrics_ready, pw.finished):
            self.assertTrue(sig._slots)
            for slot in sig._slots:
                self.assertIsInstance(slot, types.MethodType)
                self.assertIs(slot.__self__, win)
        pw._running = False
        pw.finished.emit(False, "Cancelled")

        # 3. BatchWorker created in run_batch() + closeEvent hook on injected worker
        batch_dir = os.path.join(self.tmp_dir, "slot_batch")
        os.makedirs(batch_dir, exist_ok=True)
        self._write_solid_image(os.path.join(batch_dir, "b.png"), (10, 20, 30), size=(8, 8))
        qt_widgets.QFileDialog.next_dir = batch_dir
        win.run_batch()
        bw = win._batch_worker
        self.assertIsNotNone(bw)
        for sig in (bw.item_started, bw.item_done, bw.progress, bw.finished):
            self.assertTrue(sig._slots)
            for slot in sig._slots:
                self.assertIsInstance(slot, types.MethodType)
                self.assertIs(slot.__self__, win)

        injected = workers_mod.ModelLoadWorker(win.model_manager, 2)
        injected.start()
        win._model_worker = injected
        self.assertFalse(win.close())
        for slot in injected.finished._slots:
            self.assertIsInstance(slot, types.MethodType)
            self.assertIs(slot.__self__, win)

        bw._running = False
        bw.finished.emit(False, "Batch cancelled", [])
        injected._running = False
        injected.finished.emit(False, "Cancelled")

    def test_superseded_process_worker_finished_never_unlocks_active_new_worker(self) -> None:
        win = self._create_window()
        self._finish_initial_model_load(win)

        path_a = os.path.join(self.tmp_dir, "sup_a.png")
        path_b = os.path.join(self.tmp_dir, "sup_b.png")
        self._write_solid_image(path_a, (10, 20, 30), size=(8, 8))
        self._write_solid_image(path_b, (40, 50, 60), size=(8, 8))

        qt_widgets = sys.modules["PySide6.QtWidgets"]
        qt_widgets.QFileDialog.next_open_file = (path_a, "")
        win.open_image()
        win.start_processing()
        worker_a = win._process_worker

        # Simulate worker_a thread exiting while its queued finished signal is still pending,
        # and user opens B and starts worker_b
        worker_a._running = False
        qt_widgets.QFileDialog.next_open_file = (path_b, "")
        win.open_image()
        win.start_processing()
        worker_b = win._process_worker
        self.assertIsNot(worker_a, worker_b)
        self.assertTrue(worker_b.isRunning())
        self.assertFalse(win.sidebar.btn_start.isEnabled())
        self.assertFalse(win.sidebar.combo_scale.isEnabled())

        # Late queued finished from worker_a arrives while worker_b is running
        worker_a.finished.emit(True, "Done (x4)")

        # Sidebar and statusbar timer must stay locked for worker_b!
        self.assertFalse(win.sidebar.btn_start.isEnabled())
        self.assertFalse(win.sidebar.combo_scale.isEnabled())
        self.assertTrue(win.statusbar._is_processing)

        # Now worker_b finishes normally -> unlocks cleanly
        worker_b._running = False
        worker_b.run()
        self.assertTrue(win.sidebar.btn_start.isEnabled())
        self.assertTrue(win.sidebar.combo_scale.isEnabled())
        self.assertEqual(win.display.lbl_filename_out.text(), "Output: sup_b_x4.png")


if __name__ == "__main__":
    unittest.main()
