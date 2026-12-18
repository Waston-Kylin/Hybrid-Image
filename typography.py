"""Qt-based text rendering and readable typographic-portrait generation.

All rendering uses PyQt6's painter so it supports CJK, Latin, and mixed
mathematical text (e.g. ``E = mc²``) through the system font fallback chain.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
from functools import lru_cache

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRect, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QTextLayout, QTextOption

from filters import extract_high_frequency, extract_low_frequency
from fusion import FusionOutput

RGB = Tuple[int, int, int]


@dataclass
class TextStyle:
    """Styling for a text-based source band."""

    font_size: int = 0          # 0 = auto-fit to the canvas region
    bold: bool = True
    fg: RGB = (255, 255, 255)
    bg: RGB = (0, 0, 0)
    align: str = "center"       # "center" | "topleft"
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # normalized (x0, y0, x1, y1)


def _center_flags() -> int:
    return int(Qt.AlignmentFlag.AlignCenter.value) | int(Qt.TextFlag.TextWordWrap.value)


def _topleft_flags() -> int:
    return (
        int(Qt.AlignmentFlag.AlignLeft.value)
        | int(Qt.AlignmentFlag.AlignTop.value)
        | int(Qt.TextFlag.TextWordWrap.value)
    )


def _qimage_to_array(image: QImage) -> np.ndarray:
    """Extract a copy of a QImage's pixels, honouring row padding.

    Returns ``(height, width, 3)`` uint8 for RGBA8888 and ``(height, width)``
    uint8 for Grayscale8.
    """
    bpl = image.bytesPerLine()
    buf = image.constBits().asarray(image.sizeInBytes())
    rows = np.frombuffer(buf, np.uint8).reshape(image.height(), bpl)
    if image.format() == QImage.Format.Format_RGBA8888:
        return rows[:, : image.width() * 4].reshape(image.height(), image.width(), 4)[:, :, :3].copy()
    return rows[:, : image.width()].copy()


def render_text_image(
    text: str,
    width: int,
    height: int,
    style: Optional[TextStyle] = None,
) -> np.ndarray:
    """Render centered (or top-left) multiline text onto an RGB canvas.

    Returns a contiguous ``(height, width, 3)`` uint8 array. A ``font_size`` of
    0 auto-fits the text to the canvas; a positive size caps the auto-fit.
    """
    style = style or TextStyle()
    text = (text or "").strip() or " "
    width = max(1, int(width))
    height = max(1, int(height))

    image = QImage(width, height, QImage.Format.Format_RGBA8888)
    image.fill(QColor(*style.bg))
    painter = QPainter(image)
    painter.setPen(QColor(*style.fg))
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    font = QFont()
    font.setBold(style.bold)
    font.setPixelSize(max(1, int(style.font_size)))

    rx0, ry0, rx1, ry1 = style.region
    rect = QRect(
        int(width * rx0),
        int(height * ry0),
        max(1, int(width * (rx1 - rx0))),
        max(1, int(height * (ry1 - ry0))),
    )
    if style.align == "topleft":
        flags = _topleft_flags()
    else:
        flags = _center_flags()
        mx, my = rect.width() // 20, rect.height() // 20
        rect = rect.adjusted(mx, my, -mx, -my)

    lo, hi = 1, max(1, style.font_size or height // 2)
    while lo < hi:
        px = (lo + hi + 1) // 2
        font.setPixelSize(px)
        painter.setFont(font)
        bounds = painter.boundingRect(rect, flags, text)
        if bounds.width() <= rect.width() and bounds.height() <= rect.height():
            lo = px
        else:
            hi = px - 1
    font.setPixelSize(lo)
    painter.setFont(font)
    painter.drawText(rect, flags, text)
    painter.end()
    return _qimage_to_array(image)


def _canvas_for_long_edge(target_shape: Tuple[int, ...], long_edge: int) -> Tuple[int, int]:
    th, tw = target_shape[:2]
    if tw >= th:
        width = max(16, int(long_edge))
        height = max(16, int(round(th * width / tw)))
    else:
        height = max(16, int(long_edge))
        width = max(16, int(round(tw * height / th)))
    return height, width


@lru_cache(maxsize=1)
def _text_detail(text: str, width: int, height: int, size: int, spacing: float, bold: bool) -> np.ndarray:
    """Wrap with Qt's word and CJK rules. Only very long words break internally."""
    font = QFont()
    font.setBold(bold)
    font.setPixelSize(size)
    fm = QFontMetrics(font)
    margin = min(size // 2, width // 20)
    usable = width - 2 * margin
    step = max(fm.height(), round(fm.height() * spacing))
    rows = max(1, (height - fm.height()) // step + 1)
    top = max(0, (height - (rows - 1) * step - fm.height()) // 2)
    text = text.strip().replace("E = mc²", "E\u00a0=\u00a0mc²").replace("\n", "\u2028")
    if not text:
        return np.zeros((height, width), np.float32)
    # Lay out a continuous stream, including a gap at the repeat boundary.
    cycle = text + "   "
    repeats = 1 + rows * (1 + usable // max(1, fm.horizontalAdvance(cycle)))
    layout = QTextLayout(cycle * repeats, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    option.setAlignment(Qt.AlignmentFlag.AlignJustify)
    layout.setTextOption(option)
    layout.beginLayout()
    for row in range(rows):
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(usable)
        line.setPosition(QPointF(margin, top + row * step))
    layout.endLayout()
    mask = QImage(width, height, QImage.Format.Format_Grayscale8)
    mask.fill(0)
    with QPainter(mask) as painter:
        painter.setPen(Qt.GlobalColor.white)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        layout.draw(painter, QPointF())
    return extract_high_frequency(_qimage_to_array(mask), max(1.0, size * 0.16))


def portrait_bands(
    target_rgb: np.ndarray,
    text: str,
    font_size: int,
    contrast: float = 0.55,
    long_edge: int = 1440,
    line_spacing: float = 1.08,
    bold: bool = True,
    sigma_low: Optional[float] = None,
) -> FusionOutput:
    """Combine a continuous, low-pass photo with a high-pass typeset paragraph."""
    height, width = _canvas_for_long_edge(target_rgb.shape, long_edge)
    size = max(4, min(int(font_size), width // 2, height // 2))
    gray = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_LINEAR)
    sigma = sigma_low if sigma_low is not None else min(size * .32, long_edge / 120)
    low = extract_low_frequency(gray, sigma)
    glyphs = _text_detail(text, width, height, size, line_spacing, bold)
    # Leave room for signed detail on both sides of the base. Keep light ink
    # even over highlights: changing its polarity mid-word creates seams.
    base = 0.16 + 0.58 * low
    detail = float(np.clip(contrast, 0, 1)) * (1.0 - 0.34 * low) * glyphs
    result = np.clip(base + detail, 0, 1)

    def rgb8(channel):
        return cv2.cvtColor(np.clip(np.rint(channel * 255), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)

    return FusionOutput(hybrid_uint8=rgb8(result), hybrid_float=cv2.cvtColor(result, cv2.COLOR_GRAY2RGB),
                        high_vis_uint8=rgb8(detail + 0.5), low_vis_uint8=rgb8(base))


def render_typographic_portrait(target_rgb, text, font_size, contrast=0.55, long_edge=1440,
                                 line_spacing=1.08, bold=True, sigma_low=None) -> np.ndarray:
    return portrait_bands(target_rgb, text, font_size, contrast, long_edge,
                          line_spacing, bold, sigma_low).hybrid_uint8
