"""
PyQt6 custom image interaction cancas components:
1. PointSelectCanvas: display input images and support mouse-click calibration of alignment feature points
2. MaskInteractiveCanvas: display the fusion result or intermediate components, support brush painting/eraser erasing, rec/ell ROI selection & dynamic diatance zoom simulation
3. PyramidStripWidget: display 1x, 1/2, 1/4, 1/8, 1/16 Gau pyramid
"""

from pathlib import Path
import sys
from typing import List, Optional, Tuple
import numpy as np
from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, QPoint, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QImage, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QSizePolicy, QWidget


from io_utils import get_default_icon_path


def init_platform_taskbar_id() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("course.hybrid_image.app.v1")
        except Exception:
            pass


def _set_macos_dock_icon_png(png_bytes: bytes) -> None:
    if sys.platform != "darwin" or not png_bytes:
        return
    try:
        import ctypes
        import ctypes.util

        objc_lib = ctypes.util.find_library("objc")
        appkit_lib = ctypes.util.find_library("AppKit")
        if not objc_lib or not appkit_lib:
            return

        objc = ctypes.cdll.LoadLibrary(objc_lib)
        ctypes.cdll.LoadLibrary(appkit_lib)

        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        def objc_msg(obj, sel: bytes, restype=ctypes.c_void_p, argtypes=(), *args):
            fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(("objc_msgSend", objc))
            return fn(obj, objc.sel_registerName(sel), *args)

        buf = ctypes.create_string_buffer(png_bytes, len(png_bytes))
        ns_data_cls = objc.objc_getClass(b"NSData")
        ns_data = objc_msg(
            ns_data_cls,
            b"dataWithBytes:length:",
            ctypes.c_void_p,
            (ctypes.c_void_p, ctypes.c_ulong),
            ctypes.cast(buf, ctypes.c_void_p),
            len(png_bytes),
        )
        if not ns_data:
            return

        ns_image_cls = objc.objc_getClass(b"NSImage")
        ns_img_alloc = objc_msg(ns_image_cls, b"alloc")
        ns_img = objc_msg(ns_img_alloc, b"initWithData:", ctypes.c_void_p, (ctypes.c_void_p,), ns_data)
        if not ns_img:
            return

        ns_app_cls = objc.objc_getClass(b"NSApplication")
        ns_app = objc_msg(ns_app_cls, b"sharedApplication")
        if ns_app:
            objc_msg(ns_app, b"setApplicationIconImage:", None, (ctypes.c_void_p,), ns_img)
    except Exception:
        pass


# Icon
def build_rounded_app_icon(icon_source_path: Optional[Path] = None) -> Tuple[QIcon, bytes]:
    canvas_size = 512
    pad = 42.0 if sys.platform == "darwin" else 20.0
    body_size = canvas_size - pad * 2.0
    radius = body_size * 0.225

    out_img = QImage(canvas_size, canvas_size, QImage.Format.Format_ARGB32_Premultiplied)
    out_img.fill(Qt.GlobalColor.transparent)

    painter = QPainter(out_img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    body_rect = QRectF(pad, pad, body_size, body_size)

    for offset_y, expand, alpha in ((8.0, 3.5, 26), (5.0, 1.8, 42), (2.5, 0.5, 55)):
        shadow_rect = body_rect.adjusted(-expand, offset_y - expand, expand, offset_y + expand)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, alpha))
        painter.drawRoundedRect(shadow_rect, radius + expand, radius + expand)

    clip_path = QPainterPath()
    clip_path.addRoundedRect(body_rect, radius, radius)
    painter.save()
    painter.setClipPath(clip_path)

    src_qimg = QImage()
    if icon_source_path is not None and icon_source_path.is_file():
        try:
            src_qimg = QImage.fromData(icon_source_path.read_bytes())
        except Exception:
            src_qimg = QImage()

    if not src_qimg.isNull():
        sw, sh = src_qimg.width(), src_qimg.height()
        side = min(sw, sh)
        crop_rect = QRect((sw - side) // 2, (sh - side) // 2, side, side)
        cropped = src_qimg.copy(crop_rect)
        painter.drawImage(body_rect, cropped)
    else:
        painter.fillRect(body_rect, QColor(32, 38, 48))
        painter.setPen(QPen(QColor(110, 185, 255, 210), 14))
        painter.drawEllipse(body_rect.center(), 130, 130)
        painter.setPen(QPen(QColor(255, 255, 255, 230), 6))
        painter.drawEllipse(body_rect.center(), 72, 72)

    painter.restore()

    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(255, 255, 255, 85), 2.5))
    painter.drawRoundedRect(body_rect.adjusted(1.2, 1.2, -1.2, -1.2), radius - 1.0, radius - 1.0)
    painter.end()

    pixmap = QPixmap.fromImage(out_img)
    icon = QIcon()
    for sz in (512, 256, 128, 64, 48, 32, 24, 16):
        icon.addPixmap(pixmap.scaled(sz, sz, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    byte_array = QByteArray()
    buffer = QBuffer(byte_array)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    out_img.save(buffer, "PNG")
    png_bytes = bytes(byte_array.data())
    return icon, png_bytes


def apply_application_icon(app: QApplication, window: Optional[QWidget] = None) -> None:
    src_path = get_default_icon_path()
    icon, png_bytes = build_rounded_app_icon(src_path)

    app.setWindowIcon(icon)
    if window is not None:
        window.setWindowIcon(icon)

    if sys.platform == "darwin" and png_bytes:
        _set_macos_dock_icon_png(png_bytes)
        QTimer.singleShot(0, lambda data=png_bytes: _set_macos_dock_icon_png(data))


def render_text_image(text: str, width: int, height: int, style=None) -> np.ndarray:
    """Re-exported from :mod:`typography` for backwards compatibility."""
    from typography import render_text_image as _render

    return _render(text, width, height, style)


def numpy_rgb_to_qimage(rgb: np.ndarray) -> QImage:
    """turn (H, W, 3) uint8 RGB array into QImage."""
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    if rgb.dtype != np.uint8:
        rgb = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    rgb_c = np.ascontiguousarray(rgb)
    h, w, ch = rgb_c.shape
    qimg = QImage(rgb_c.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return qimg.copy()


class BaseImageCanvas(QWidget):

    def __init__(self, placeholder_text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._source_shape: Optional[Tuple[int, int]] = None
        self._qimage: Optional[QImage] = None
        self._placeholder_text = placeholder_text
        self._display_scale: float = 1.0
        self.setMinimumSize(180, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_image(self, rgb: Optional[np.ndarray], *, source_shape: Optional[Tuple[int, int]] = None) -> None:
        # A downsampled preview still edits the original, full-resolution mask.
        self._source_shape = (source_shape or rgb.shape[:2]) if rgb is not None else None
        self._qimage = numpy_rgb_to_qimage(rgb) if rgb is not None else None
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder_text = text
        self.update()

    def set_display_scale(self, ratio: float) -> None:
        self._display_scale = float(np.clip(ratio, 0.05, 1.0))
        self.update()

    def image_shape(self) -> Optional[Tuple[int, int]]:
        return self._source_shape

    def _compute_draw_rect(self) -> QRectF:
        margin = 6.0
        avail_w = max(10.0, self.width() - 2 * margin)
        avail_h = max(10.0, self.height() - 2 * margin)
        if self._qimage is None or self._qimage.isNull():
            return QRectF(margin, margin, avail_w, avail_h)

        iw = float(self._qimage.width())
        ih = float(self._qimage.height())
        fit_scale = min(avail_w / iw, avail_h / ih) * self._display_scale
        dw = max(4.0, iw * fit_scale)
        dh = max(4.0, ih * fit_scale)
        x0 = (self.width() - dw) * 0.5
        y0 = (self.height() - dh) * 0.5
        return QRectF(x0, y0, dw, dh)

    def widget_to_image_coords(self, pos: QPointF, clamp: bool = True) -> Optional[Tuple[float, float]]:
        if self._qimage is None:
            return None
        rect = self._compute_draw_rect()
        if rect.width() < 1e-3 or rect.height() < 1e-3:
            return None

        rel_x = (pos.x() - rect.left()) / rect.width()
        rel_y = (pos.y() - rect.top()) / rect.height()
        if not clamp and (rel_x < 0.0 or rel_x > 1.0 or rel_y < 0.0 or rel_y > 1.0):
            return None

        ih, iw = self._source_shape
        ix = float(np.clip(rel_x * iw, 0.0, iw - 1.0))
        iy = float(np.clip(rel_y * ih, 0.0, ih - 1.0))
        return (ix, iy)

    def image_to_widget_coords(self, pt: Tuple[float, float]) -> Optional[QPointF]:
        if self._qimage is None:
            return None
        rect = self._compute_draw_rect()
        ih, iw = self._source_shape
        wx = rect.left() + (pt[0] / iw) * rect.width()
        wy = rect.top() + (pt[1] / ih) * rect.height()
        return QPointF(wx, wy)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        painter.fillRect(self.rect(), QColor(244, 246, 250))
        border_pen = QPen(QColor(210, 215, 224), 1)
        painter.setPen(border_pen)
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if self._qimage is None:
            painter.setPen(QColor(125, 132, 145))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder_text)
            return

        draw_rect = self._compute_draw_rect()
        painter.drawImage(draw_rect, self._qimage)
        self._paint_overlay(painter, draw_rect)

    def _paint_overlay(self, painter: QPainter, draw_rect: QRectF) -> None:
        pass


class PointSelectCanvas(BaseImageCanvas):
    """Input image canvas: supports adding points with left-click and undoing the last point with right-click in manual feature point alignment mode."""

    points_changed = pyqtSignal()

    POINT_COLORS = [
        QColor(235, 64, 52),
        QColor(46, 134, 222),
        QColor(39, 174, 96),
        QColor(243, 156, 18),
        QColor(155, 89, 182),
        QColor(0, 184, 148),
    ]

    def __init__(self, placeholder_text: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(placeholder_text, parent)
        self.points: List[Tuple[float, float]] = []
        self.point_pick_enabled: bool = False

    def set_pick_enabled(self, enabled: bool) -> None:
        self.point_pick_enabled = enabled
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.update()

    def clear_points(self) -> None:
        if self.points:
            self.points.clear()
            self.points_changed.emit()
            self.update()

    def undo_point(self) -> None:
        if self.points:
            self.points.pop()
            self.points_changed.emit()
            self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self.point_pick_enabled or self._qimage is None:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            coords = self.widget_to_image_coords(event.position(), clamp=False)
            if coords is not None:
                self.points.append(coords)
                self.points_changed.emit()
                self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.undo_point()

    def _paint_overlay(self, painter: QPainter, draw_rect: QRectF) -> None:
        if self.point_pick_enabled:
            pen = QPen(QColor(46, 134, 222, 180), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(draw_rect)

        if not self.points:
            return

        font = QFont()
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)

        for idx, pt in enumerate(self.points):
            wpt = self.image_to_widget_coords(pt)
            if wpt is None:
                continue
            color = self.POINT_COLORS[idx % len(self.POINT_COLORS)]

            painter.setPen(QPen(Qt.GlobalColor.white, 3))
            painter.drawEllipse(wpt, 6, 6)
            painter.setPen(QPen(color, 2))
            painter.setBrush(color)
            painter.drawEllipse(wpt, 4.5, 4.5)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            label = str(idx + 1)
            painter.setPen(QPen(Qt.GlobalColor.white, 3))
            painter.drawText(QPointF(wpt.x() + 8, wpt.y() - 6), label)
            painter.setPen(QPen(color.darker(125), 1))
            painter.drawText(QPointF(wpt.x() + 8, wpt.y() - 6), label)


class MaskInteractiveCanvas(BaseImageCanvas):
    """
    main preview and mask editing canvas:
    Support mode: 'none', 'brush', 'eraser', 'rect', 'ellipse'
    left button: execute current tool (painting or ROI selection), right button: erase.
    """

    stroke_drawn = pyqtSignal(tuple, tuple, bool) # (pt1_img, pt2_img, is_erase)
    shape_selected = pyqtSignal(tuple, tuple, str, bool) # (pt1_img, pt2_img, shape, is_erase)
    wheel_zoom = pyqtSignal(int) # (+1 zoom-in/closer, -1 zoom-out/farther)

    def __init__(self, placeholder_text: str = "混合图像预览区", parent: Optional[QWidget] = None) -> None:
        super().__init__(placeholder_text, parent)
        self.tool_mode: str = "none"
        self.brush_radius_img: int = 22
        self.show_mask_overlay: bool = True
        self._mask_overlay_qimg: Optional[QImage] = None

        self._dragging: bool = False
        self._drag_erase: bool = False
        self._last_img_pt: Optional[Tuple[int, int]] = None
        self._drag_start_widget: Optional[QPointF] = None
        self._hover_widget_pos: Optional[QPointF] = None
        self.setMouseTracking(True)

    def set_tool_mode(self, mode: str) -> None:
        self.tool_mode = mode
        if mode == "none":
            self.setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    def set_brush_radius(self, radius: int) -> None:
        self.brush_radius_img = max(2, int(radius))
        self.update()

    def set_show_mask_overlay(self, visible: bool) -> None:
        self.show_mask_overlay = visible
        self.update()

    def update_mask_overlay(self, mask: Optional[np.ndarray]) -> None:
        """turn [0, 1] mask into a semi-transparent red RGBA QImage overlay layer."""
        if mask is None or mask.size == 0 or float(np.max(mask)) <= 1e-3:
            self._mask_overlay_qimg = None
            self.update()
            return

        h, w = mask.shape[:2]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 0] = 235 # R
        rgba[:, :, 1] = 65 # G
        rgba[:, :, 2] = 55 # B
        rgba[:, :, 3] = np.clip(mask * 125.0, 0, 140).astype(np.uint8)
        rgba_c = np.ascontiguousarray(rgba)
        qimg = QImage(rgba_c.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
        self._mask_overlay_qimg = qimg.copy()
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.tool_mode == "none" or self._qimage is None:
            return
        if event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            return

        coords = self.widget_to_image_coords(event.position(), clamp=True)
        if coords is None:
            return

        self._dragging = True
        is_right = event.button() == Qt.MouseButton.RightButton
        self._drag_erase = is_right or (self.tool_mode == "eraser")
        ipt = (int(round(coords[0])), int(round(coords[1])))

        if self.tool_mode in ("brush", "eraser") or (is_right and self.tool_mode in ("rect", "ellipse")):
            self._last_img_pt = ipt
            self.stroke_drawn.emit(ipt, ipt, self._drag_erase)
        else:
            self._drag_start_widget = event.position()
            self._last_img_pt = ipt
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._hover_widget_pos = event.position()
        if not self._dragging or self.tool_mode == "none" or self._qimage is None:
            if self.tool_mode in ("brush", "eraser"):
                self.update()
            return

        coords = self.widget_to_image_coords(event.position(), clamp=True)
        if coords is None:
            return
        ipt = (int(round(coords[0])), int(round(coords[1])))

        if self.tool_mode in ("brush", "eraser") or (self._drag_erase and self._drag_start_widget is None):
            if self._last_img_pt is not None:
                self.stroke_drawn.emit(self._last_img_pt, ipt, self._drag_erase)
            self._last_img_pt = ipt
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if not self._dragging:
            return
        self._dragging = False

        if self._drag_start_widget is not None and self._last_img_pt is not None and self.tool_mode in ("rect", "ellipse"):
            end_coords = self.widget_to_image_coords(event.position(), clamp=True)
            if end_coords is not None:
                end_ipt = (int(round(end_coords[0])), int(round(end_coords[1])))
                self.shape_selected.emit(self._last_img_pt, end_ipt, self.tool_mode, self._drag_erase)

        self._drag_start_widget = None
        self._last_img_pt = None
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover_widget_pos = None
        self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        self.wheel_zoom.emit(1 if delta > 0 else -1)
        event.accept()

    def _paint_overlay(self, painter: QPainter, draw_rect: QRectF) -> None:
        if self.show_mask_overlay and self._mask_overlay_qimg is not None:
            painter.drawImage(draw_rect, self._mask_overlay_qimg)

        if self._dragging and self._drag_start_widget is not None and self._hover_widget_pos is not None:
            rect = QRectF(self._drag_start_widget, self._hover_widget_pos).normalized()
            pen_color = QColor(231, 76, 60) if not self._drag_erase else QColor(52, 152, 219)
            painter.setPen(QPen(pen_color, 2, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(pen_color.red(), pen_color.green(), pen_color.blue(), 40))
            if self.tool_mode == "ellipse":
                painter.drawEllipse(rect)
            else:
                painter.drawRect(rect)
            painter.setBrush(Qt.BrushStyle.NoBrush)

        if self.tool_mode in ("brush", "eraser") and self._hover_widget_pos is not None and self._qimage is not None:
            scale_w = draw_rect.width() / self._source_shape[1]
            r_px = max(3.0, self.brush_radius_img * scale_w)
            c = QColor(39, 174, 96, 200) if self.tool_mode == "brush" else QColor(52, 152, 219, 200)
            painter.setPen(QPen(c, 1.5))
            painter.drawEllipse(self._hover_widget_pos, r_px, r_px)


class PyramidStripWidget(QWidget):
    """Gaussian image pyramid five-scale (1x, 1/2, 1/4, 1/8, 1/16) display component."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._strip_qimg: Optional[QImage] = None
        self.setMinimumHeight(185)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_pyramid_canvas(self, strip_rgb: Optional[np.ndarray]) -> None:
        self._strip_qimg = numpy_rgb_to_qimage(strip_rgb) if strip_rgb is not None else None
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor(242, 244, 248))
        painter.setPen(QPen(QColor(210, 215, 224), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if self._strip_qimg is None or self._strip_qimg.isNull():
            painter.setPen(QColor(125, 132, 145))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "高斯金字塔多尺度预览区")
            return

        margin = 6.0
        avail_w = max(10.0, self.width() - 2 * margin)
        avail_h = max(10.0, self.height() - 2 * margin)
        iw = float(self._strip_qimg.width())
        ih = float(self._strip_qimg.height())
        scale = min(avail_w / iw, avail_h / ih)
        dw, dh = iw * scale, ih * scale
        target = QRectF((self.width() - dw) * 0.5, (self.height() - dh) * 0.5, dw, dh)
        painter.drawImage(target, self._strip_qimg)
