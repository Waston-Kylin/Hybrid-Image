"""
Multi-scale downsampling preview module:
- Build standard Gau pyramid (1x, 1/2, 1/4, 1/8, 1/16)
- Generate on-screen multi-scale stepped comparison canvas
- Support continuous zooming at arbitrary ratios to simulate different viewing distances
"""

from typing import List, Tuple
import cv2
import numpy as np


SCALE_LABELS = ["1x", "1/2", "1/4", "1/8", "1/16"]


def build_gaussian_pyramid(image: np.ndarray, levels: int = 5) -> List[np.ndarray]:
    if image.dtype != np.uint8:
        curr = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    else:
        curr = image.copy()

    if curr.ndim == 2:
        curr = cv2.cvtColor(curr, cv2.COLOR_GRAY2RGB)

    pyramid = [curr]
    for _ in range(1, levels):
        h, w = curr.shape[:2]
        if h < 8 or w < 8:
            break
        curr = cv2.pyrDown(curr)
        pyramid.append(curr)
    return pyramid


def render_pyramid_canvas(
    image: np.ndarray,
    levels: int = 5,
    gap: int = 16,
    bg_color: Tuple[int, int, int] = (242, 244, 248),
) -> np.ndarray:
    pyramid = build_gaussian_pyramid(image, levels=levels)
    pad_outer = 18
    label_band = 28

    max_h = pyramid[0].shape[0]
    total_w = sum(lvl.shape[1] for lvl in pyramid) + gap * (len(pyramid) - 1) + pad_outer * 2
    total_h = max_h + pad_outer * 2 + label_band

    canvas = np.full((total_h, total_w, 3), bg_color, dtype=np.uint8)
    x_cursor = pad_outer
    baseline_y = pad_outer + max_h

    for idx, lvl in enumerate(pyramid):
        lh, lw = lvl.shape[:2]
        y0 = baseline_y - lh
        x0 = x_cursor

        # detail border
        cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + lw, y0 + lh), (195, 200, 210), thickness=1)
        canvas[y0 : y0 + lh, x0 : x0 + lw] = lvl

        label = SCALE_LABELS[idx] if idx < len(SCALE_LABELS) else f"1/{2**idx}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48 if lw >= 40 else 0.38
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
        tx = x0 + max(0, (lw - tw) // 2)
        ty = baseline_y + 20
        cv2.putText(canvas, label, (tx, ty), font, font_scale, (60, 65, 75), 1, cv2.LINE_AA)

        x_cursor += lw + gap

    return canvas


def resize_for_distance_preview(image: np.ndarray, scale_ratio: float) -> np.ndarray:
    """
    scale_ratio in [0.05, 1.0] downsample image,
    use actual downscaling to simulate the visual filtering effect
    """
    scale_ratio = float(np.clip(scale_ratio, 0.04, 1.0))
    if abs(scale_ratio - 1.0) < 1e-3:
        return image.copy()

    h, w = image.shape[:2]
    new_w = max(8, int(round(w * scale_ratio)))
    new_h = max(8, int(round(h * scale_ratio)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
