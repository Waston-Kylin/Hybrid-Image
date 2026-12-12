"""
Color strategy processing and dual-scale local protection fusion module:
- Implements I_hybrid = alpha * H1 + beta * L2
- Several color preservation modes (low-fre color + high-fre grayscale, full color, high-fre saturation adjustment, full grayscale, etc.)
- Local weight mask M(x, y) in [0, 1] that adjusts local high / low-fre blending ratio to suppress ghosting and overexposure
- Pixel value clipping / dynamic normalization for overflow prevention
"""

from dataclasses import dataclass
from enum import Enum
import cv2
import numpy as np

from filters import FilterDomain, extract_high_frequency, extract_low_frequency


class ColorStrategy(str, Enum):
    LOW_COLOR_HIGH_GRAY = "low_color_high_gray" # Low-fre color & high-fre grayscale
    BOTH_COLOR = "both_color" # Full color
    LOW_GRAY_HIGH_COLOR = "low_gray_high_color" # Low-fre gray & high-fre color
    BOTH_GRAY = "both_gray" # Full grayscale


class MaskProtectMode(str, Enum):
    # enhance high-fre details & suppress low-fre interference
    BOOST_NEAR_SUPPRESS_FAR = "boost_near_suppress_far"
    # suppress high-fre textures & protect smooth contours
    SUPPRESS_HIGH_PROTECT_FAR = "suppress_high_protect_far"
    PRESERVE_NEAR_IMAGE = "preserve_near_image" # restore near-view image in mask area


class OverflowMode(str, Enum):
    CLIP = "clip"
    NORMALIZE = "normalize"


@dataclass
class FusionParams:
    """Fusion parameters for the hybrid image synthesis"""
    sigma1: float = 8.0 # Near-view high-fre cutoff scale
    sigma2: float = 9.0 # Far-view low-fre cutoff scale
    alpha: float = 0.70 # Near-view high-fre weight coefficient
    beta: float = 1.00 # Low-fre weight coefficient
    filter_domain: FilterDomain = FilterDomain.SPATIAL_GAUSSIAN
    color_strategy: ColorStrategy = ColorStrategy.LOW_COLOR_HIGH_GRAY
    high_saturation: float = 0.35 # BOTH_COLOR / LOW_GRAY_HIGH_COLOR mode high-fre color saturation [0, 1]
    mask_mode: MaskProtectMode = MaskProtectMode.BOOST_NEAR_SUPPRESS_FAR
    mask_strength: float = 0.65 # Local mask protection strength [0, 1]
    overflow_mode: OverflowMode = OverflowMode.CLIP


@dataclass
class FusionOutput:
    hybrid_uint8: np.ndarray # final fused image (H, W, 3) uint8 RGB
    hybrid_float: np.ndarray # final fused image [0, 1] float32
    high_vis_uint8: np.ndarray # high-frequency component visualization (+0.5 bias) uint8 RGB
    low_vis_uint8: np.ndarray # low-frequency component visualization uint8 RGB


def _to_rgb_float(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        arr = img.astype(np.float32) / 255.0
    else:
        arr = np.clip(img.astype(np.float32), 0.0, 1.0)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr


def _rgb_to_gray3(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.stack([gray, gray, gray], axis=-1)


def _adjust_saturation(rgb: np.ndarray, sat_factor: float) -> np.ndarray:
    sat_factor = float(np.clip(sat_factor, 0.0, 1.5))
    if abs(sat_factor - 1.0) < 1e-3:
        return rgb
    gray3 = _rgb_to_gray3(rgb)
    return np.clip(gray3 + sat_factor * (rgb - gray3), 0.0, 1.0)


def apply_color_strategy(
    img_near: np.ndarray,
    img_far: np.ndarray,
    strategy: ColorStrategy,
    high_saturation: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    i1 = _to_rgb_float(img_near)
    i2 = _to_rgb_float(img_far)

    if strategy == ColorStrategy.LOW_COLOR_HIGH_GRAY:
        return _rgb_to_gray3(i1), i2
    if strategy == ColorStrategy.BOTH_COLOR:
        return _adjust_saturation(i1, high_saturation), i2
    if strategy == ColorStrategy.LOW_GRAY_HIGH_COLOR:
        return _adjust_saturation(i1, high_saturation), _rgb_to_gray3(i2)
    if strategy == ColorStrategy.BOTH_GRAY:
        return _rgb_to_gray3(i1), _rgb_to_gray3(i2)
    return i1, i2


def synthesize_hybrid_image(
    img_near_aligned: np.ndarray,
    img_far: np.ndarray,
    params: FusionParams,
    feathered_mask: np.ndarray | None = None,
) -> FusionOutput:
    """
    1. Color mapping strategy
    2. Extract high-fre component H1 from near-view image and low-fre component L2 from far-view image
    3. Combine local protection mask M(x, y) for adaptive high-fre and low-fre weighted fusion
    4. Prevent overflow, output final image and intermediate visualization images
    """
    i1, i2 = apply_color_strategy(
        img_near_aligned,
        img_far,
        params.color_strategy,
        params.high_saturation,
    )

    h1 = extract_high_frequency(i1, params.sigma1, domain=params.filter_domain)
    l2 = extract_low_frequency(i2, params.sigma2, domain=params.filter_domain)

    # Basic global dual-scale fusion
    base_hybrid = params.alpha * h1 + params.beta * l2

    if feathered_mask is not None and params.mask_strength > 1e-3 and float(np.max(feathered_mask)) > 1e-3:
        m = feathered_mask
        if m.shape[:2] != i1.shape[:2]:
            m = cv2.resize(m, (i1.shape[1], i1.shape[0]), interpolation=cv2.INTER_LINEAR)
        m3 = np.clip(m[:, :, np.newaxis], 0.0, 1.0)
        s = float(np.clip(params.mask_strength, 0.0, 1.0))
        w = s * m3  # Local effective protection weight in [0, 1]

        if params.mask_mode == MaskProtectMode.BOOST_NEAR_SUPPRESS_FAR:
            # enhance the near-view main features
            l1_base = i1 - h1
            h_term = params.alpha * (1.0 + 0.75 * w) * h1
            l_term = params.beta * ((1.0 - 0.7 * w) * l2 + (0.7 * w) * l1_base)
            raw_hybrid = h_term + l_term
        elif params.mask_mode == MaskProtectMode.SUPPRESS_HIGH_PROTECT_FAR:
            # Suppress high-fre noise in the near-view image and protect the far-view image
            raw_hybrid = params.alpha * (1.0 - w) * h1 + params.beta * l2
        else:
            # smoothly transition to the near-view original image
            raw_hybrid = (1.0 - w) * base_hybrid + w * i1
    else:
        raw_hybrid = base_hybrid

    if params.overflow_mode == OverflowMode.NORMALIZE:
        vmin = float(raw_hybrid.min())
        vmax = float(raw_hybrid.max())
        if vmax - vmin > 1e-6:
            hybrid_f = (raw_hybrid - vmin) / (vmax - vmin)
        else:
            hybrid_f = np.clip(raw_hybrid, 0.0, 1.0)
    else:
        hybrid_f = np.clip(raw_hybrid, 0.0, 1.0)

    hybrid_u8 = np.clip(np.round(hybrid_f * 255.0), 0, 255).astype(np.uint8)
    high_vis_f = np.clip(params.alpha * h1 + 0.5, 0.0, 1.0)
    high_vis_u8 = np.clip(np.round(high_vis_f * 255.0), 0, 255).astype(np.uint8)
    low_vis_f = np.clip(params.beta * l2, 0.0, 1.0)
    low_vis_u8 = np.clip(np.round(low_vis_f * 255.0), 0, 255).astype(np.uint8)

    return FusionOutput(
        hybrid_uint8=hybrid_u8,
        hybrid_float=hybrid_f,
        high_vis_uint8=high_vis_u8,
        low_vis_uint8=low_vis_u8,
    )
