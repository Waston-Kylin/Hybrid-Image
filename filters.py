"""
Spatial-domain and frequency-domain filter module:
- Support spatial-domain Gaussian filtering &
  frequency-domain FFT-based low-pass / high pass filtering (Gaussian / Butterworth / ideal)
- Allow independent adjustment of the cutoff parameters sigma1 (high-frequency image) &
  sigma2 (low-frequency image)
"""

from enum import Enum
import cv2
import numpy as np


class FilterDomain(str, Enum):
    SPATIAL_GAUSSIAN = "spatial_gaussian"
    FREQ_GAUSSIAN = "freq_gaussian"
    FREQ_BUTTERWORTH = "freq_butterworth"
    FREQ_IDEAL = "freq_ideal"


def _ensure_float32(image: np.ndarray) -> np.ndarray:
    """turn input image to float32 array in range [0, 1]."""
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    return image.astype(np.float32)


def spatial_gaussian_lowpass(image: np.ndarray, sigma: float) -> np.ndarray:
    """
    Spatial-domain Gaussian low-pass: L = G_sigma * I
    sigma <= 0 turn original image
    """
    img = _ensure_float32(image)
    if sigma <= 0.1:
        return img.copy()

    # kernal take odd number >= 6*sigma + 1, ensure small cutoff error
    ksize = int(np.ceil(sigma * 6))
    if ksize % 2 == 0:
        ksize += 1
    ksize = max(3, ksize)

    return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


def _build_frequency_lowpass_transfer(
    rows: int,
    cols: int,
    sigma_spatial: float,
    mode: FilterDomain,
    butterworth_order: int = 2,
) -> np.ndarray:
    """
    Frequency-domain low-pass transfer func H_lp(u, v) in [0, 1]
    Ensure consistent spatial-domain and frequency-domain slider feel
    Turn spatial scale parameter `sigma_spatial` into an equivalent frequency-domain cutoff
    radius D0 = min(H, W) / (2 * pi * sigma_spatial)
    """
    sigma_spatial = max(0.15, float(sigma_spatial))
    cy, cx = rows / 2.0, cols / 2.0
    y = np.arange(rows, dtype=np.float32) - cy
    x = np.arange(cols, dtype=np.float32) - cx
    u, v = np.meshgrid(x, y)
    dist2 = u * u + v * v
    dist = np.sqrt(dist2)

    # Spatial Gau `exp(-r^2 / (2*sigma^2))` and fre-do Gau exp(-2 * pi^2 * sigma^2 * (u^2/W^2 + v^2/H^2))
    # pixel fre cutoff radius D0, make sigma blur as getting big
    avg_dim = float(max(rows, cols))
    d0 = max(1.0, avg_dim / (2.0 * np.pi * sigma_spatial))

    if mode == FilterDomain.FREQ_GAUSSIAN:
        h = np.exp(-dist2 / (2.0 * d0 * d0))
    elif mode == FilterDomain.FREQ_BUTTERWORTH:
        ratio = np.maximum(dist / d0, 1e-6)
        h = 1.0 / (1.0 + np.power(ratio, 2 * butterworth_order))
    elif mode == FilterDomain.FREQ_IDEAL:
        h = (dist <= d0).astype(np.float32)
    else:
        raise ValueError(f"未知频域滤波类型: {mode}")

    return h.astype(np.float32)


def frequency_filter(
    image: np.ndarray,
    sigma: float,
    mode: FilterDomain,
    highpass: bool = False,
    butterworth_order: int = 2,
) -> np.ndarray:
    """
    Fre-do FFT low / high-pass filter
    Mirror padding to mitigate periodic-boundary ringing artifacts
    """
    img = _ensure_float32(image)
    if sigma <= 0.1:
        return np.zeros_like(img) if highpass else img.copy()

    h, w = img.shape[:2]
    pad_y = max(8, h // 8)
    pad_x = max(8, w // 8)

    padded = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REFLECT_101)
    ph, pw = padded.shape[:2]

    transfer_lp = _build_frequency_lowpass_transfer(ph, pw, sigma, mode, butterworth_order)
    transfer = (1.0 - transfer_lp) if highpass else transfer_lp

    if padded.ndim == 2:
        channels = [padded]
    else:
        channels = [padded[:, :, c] for c in range(padded.shape[2])]

    out_channels = []
    for ch in channels:
        fft_ch = np.fft.fft2(ch)
        fft_shift = np.fft.fftshift(fft_ch)
        filtered_shift = fft_shift * transfer
        filtered = np.fft.ifft2(np.fft.ifftshift(filtered_shift)).real.astype(np.float32)
        cropped = filtered[pad_y : pad_y + h, pad_x : pad_x + w]
        out_channels.append(cropped)

    if img.ndim == 2:
        return out_channels[0]
    return np.stack(out_channels, axis=-1)


def extract_low_frequency(
    image: np.ndarray,
    sigma2: float,
    domain: FilterDomain = FilterDomain.SPATIAL_GAUSSIAN,
) -> np.ndarray:
    """
    Low-fre (far): L2 = G_sigma2 * I2 / fre-do low-pass filter results
    return value in [0, 1]
    """
    if domain == FilterDomain.SPATIAL_GAUSSIAN:
        return spatial_gaussian_lowpass(image, sigma2)
    return frequency_filter(image, sigma2, mode=domain, highpass=False)


def extract_high_frequency(
    image: np.ndarray,
    sigma1: float,
    domain: FilterDomain = FilterDomain.SPATIAL_GAUSSIAN,
) -> np.ndarray:
    """
    High-fre (near):
    - Spa-do：H1 = I1 - G_sigma1 * I1
    - Fre-do：FFT high-pass filter H_hp = 1 - H_lp
    return value center around 0
    """
    img = _ensure_float32(image)
    if domain == FilterDomain.SPATIAL_GAUSSIAN:
        low = spatial_gaussian_lowpass(img, sigma1)
        return img - low
    return frequency_filter(img, sigma1, mode=domain, highpass=True)
