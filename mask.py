"""
Spatial local protection mask M(x, y) in [0, 1] module:
- Brush painting and eraser
- Rectangular / elliptical ROI selection to generate a mask
- Automatic generation of a structural protection mask based on edge detection
- Automatic generation of a visual saliency mask based on fre-do spectral residual
- Gau feathering smoothing to avoid artifacts at local blending boundaries
"""

from typing import Tuple
import cv2
import numpy as np


class LocalMaskManager:
    """manage and edit 2D weight mask matrix M(x, y) in [0, 1]."""

    def __init__(self, height: int = 512, width: int = 512) -> None:
        self.raw_mask = np.zeros((height, width), dtype=np.float32)

    def resize_or_reset(self, height: int, width: int, keep_content: bool = False) -> None:
        if keep_content and self.raw_mask.size > 0:
            if self.raw_mask.shape != (height, width):
                self.raw_mask = cv2.resize(self.raw_mask, (width, height), interpolation=cv2.INTER_LINEAR)
                self.raw_mask = np.clip(self.raw_mask, 0.0, 1.0)
        else:
            self.raw_mask = np.zeros((height, width), dtype=np.float32)

    def clear(self) -> None:
        self.raw_mask.fill(0.0)

    def invert(self) -> None:
        self.raw_mask = 1.0 - self.raw_mask

    def has_active_mask(self) -> bool:
        return bool(np.max(self.raw_mask) > 1e-3)

    def paint_stroke(
        self,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        radius: int = 20,
        erase: bool = False,
        strength: float = 1.0,
    ) -> None:
        """paint (erase=False) or erase (erase=True) continuous brush strokes."""
        h, w = self.raw_mask.shape
        radius = max(1, int(radius))
        stroke_layer = np.zeros((h, w), dtype=np.float32)
        cv2.line(stroke_layer, pt1, pt2, color=1.0, thickness=radius * 2, lineType=cv2.LINE_AA)

        soft_k = max(3, (radius // 2) * 2 + 1)
        stroke_layer = cv2.GaussianBlur(stroke_layer, (soft_k, soft_k), sigmaX=max(1.0, radius * 0.35))
        mx = float(stroke_layer.max())
        if mx > 1e-5:
            stroke_layer = np.clip(stroke_layer / mx, 0.0, 1.0)

        val = float(np.clip(strength, 0.05, 1.0))
        if erase:
            self.raw_mask = np.clip(self.raw_mask - stroke_layer * val, 0.0, 1.0)
        else:
            self.raw_mask = np.clip(np.maximum(self.raw_mask, stroke_layer * val), 0.0, 1.0)

    def apply_roi_shape(
        self,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        shape: str = "rect",
        erase: bool = False,
    ) -> None:
        """apply rectangular (rect) or elliptical (ellipse) ROI to update the local mask."""
        h, w = self.raw_mask.shape
        x0, x1 = sorted((int(np.clip(pt1[0], 0, w - 1)), int(np.clip(pt2[0], 0, w - 1))))
        y0, y1 = sorted((int(np.clip(pt1[1], 0, h - 1)), int(np.clip(pt2[1], 0, h - 1))))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return

        layer = np.zeros((h, w), dtype=np.float32)
        if shape == "ellipse":
            center = ((x0 + x1) // 2, (y0 + y1) // 2)
            axes = (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2))
            cv2.ellipse(layer, center, axes, 0, 0, 360, 1.0, thickness=-1, lineType=cv2.LINE_AA)
        else:
            layer[y0:y1, x0:x1] = 1.0

        if erase:
            self.raw_mask = np.clip(self.raw_mask * (1.0 - layer), 0.0, 1.0)
        else:
            self.raw_mask = np.maximum(self.raw_mask, layer)

    def generate_from_edges(self, image: np.ndarray) -> np.ndarray:
        """
        generate weight matrix M based on image edge structure strength (Sobel gradient magnitude + morphological dilation smoothing)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
        if gray.dtype == np.uint8:
            gray_f = gray.astype(np.float32) / 255.0
        else:
            gray_f = gray.astype(np.float32)

        gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dilated = cv2.dilate(mag, kernel)
        smoothed = cv2.GaussianBlur(dilated, (31, 31), sigmaX=8.0)

        p98 = float(np.percentile(smoothed, 98))
        p35 = float(np.percentile(smoothed, 35))
        if p98 - p35 > 1e-6:
            norm = np.clip((smoothed - p35) / (p98 - p35), 0.0, 1.0)
        else:
            norm = np.zeros_like(smoothed)

        self.raw_mask = norm.astype(np.float32)
        return self.raw_mask

    def generate_from_saliency(self, image: np.ndarray) -> np.ndarray:
        """
        Based on `Spectral Residual Saliency` automatically calculate the visual saliency map as the weight matrix M(x, y) in [0, 1].
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image.copy()
        if gray.dtype == np.uint8:
            gray_f = gray.astype(np.float32) / 255.0
        else:
            gray_f = gray.astype(np.float32)

        h, w = gray_f.shape
        # Zoom
        small_w = 96
        small_h = max(32, int(round(h * small_w / max(1, w))))
        small = cv2.resize(gray_f, (small_w, small_h), interpolation=cv2.INTER_AREA)

        fft = np.fft.fft2(small)
        log_amp = np.log(np.abs(fft) + 1e-7)
        phase = np.angle(fft)
        avg_log_amp = cv2.blur(log_amp.astype(np.float32), (3, 3))
        spectral_residual = log_amp - avg_log_amp

        saliency_complex = np.exp(spectral_residual + 1j * phase)
        saliency = np.abs(np.fft.ifft2(saliency_complex)) ** 2
        saliency = cv2.GaussianBlur(saliency.astype(np.float32), (9, 9), sigmaX=2.5)

        saliency_full = cv2.resize(saliency, (w, h), interpolation=cv2.INTER_CUBIC)
        p98 = float(np.percentile(saliency_full, 98))
        p30 = float(np.percentile(saliency_full, 30))
        if p98 - p30 > 1e-6:
            norm = np.clip((saliency_full - p30) / (p98 - p30), 0.0, 1.0)
        else:
            norm = np.zeros((h, w), dtype=np.float32)

        self.raw_mask = norm.astype(np.float32)
        return self.raw_mask

    def get_feathered_mask(self, feather_sigma: float = 10.0) -> np.ndarray:
        """smooth edges of the local mask to avoid artifacts at blending boundaries."""
        if not self.has_active_mask():
            return np.zeros_like(self.raw_mask)
        if feather_sigma <= 0.3:
            return np.clip(self.raw_mask, 0.0, 1.0)

        ksize = int(np.ceil(feather_sigma * 6))
        if ksize % 2 == 0:
            ksize += 1
        ksize = max(3, ksize)
        blurred = cv2.GaussianBlur(
            self.raw_mask,
            (ksize, ksize),
            sigmaX=feather_sigma,
            sigmaY=feather_sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )
        return np.clip(blurred, 0.0, 1.0)
