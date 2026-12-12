"""
Image read/write and default sample image loading utilities
"""

from pathlib import Path
from typing import Tuple
import cv2
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = CODE_DIR / "source"


def load_image_rgb(file_path: str | Path, max_dim: int = 720) -> np.ndarray:
    path_str = str(file_path)
    raw = np.fromfile(path_str, dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"无法读取图像文件：{path_str}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if max_dim > 0 and longest > max_dim:
        scale = max_dim / float(longest)
        nw = max(16, int(round(w * scale)))
        nh = max(16, int(round(h * scale)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return rgb


def save_image_rgb(file_path: str | Path, rgb: np.ndarray) -> None:
    path_obj = Path(file_path)
    ext = path_obj.suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        ext = ".png"
        path_obj = path_obj.with_suffix(ext)

    if rgb.dtype != np.uint8:
        rgb = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(ext, bgr)
    if not ok:
        raise ValueError(f"编码图像失败：{path_obj}")
    buf.tofile(str(path_obj))


def get_default_icon_path() -> Path | None:
    candidates = [
        SOURCE_DIR / "Einstein-Marilyn.png",
        CODE_DIR / "Einstein-Marilyn.png",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_default_pair() -> Tuple[np.ndarray, np.ndarray, str]:
    near_path = SOURCE_DIR / "einstein.png"
    far_path = SOURCE_DIR / "marilyn.png"

    if near_path.is_file() and far_path.is_file():
        near_img = load_image_rgb(near_path)
        far_img = load_image_rgb(far_path)
        return (
            near_img,
            far_img,
            "已加载默认示例图（近看：source/einstein.png | 远看：source/marilyn.png）。",
        )

    size = 380
    near_fallback = np.full((size, size, 3), 235, dtype=np.uint8)
    for step in range(30, size, 24):
        cv2.line(near_fallback, (step, 20), (step, size - 20), (50, 55, 65), 2, cv2.LINE_AA)
    cv2.putText(near_fallback, "NEAR", (95, 205), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (30, 30, 35), 4, cv2.LINE_AA)

    far_fallback = np.full((size, size, 3), 225, dtype=np.uint8)
    cv2.circle(far_fallback, (size // 2, size // 2), 125, (65, 105, 180), -1, cv2.LINE_AA)
    return near_fallback, far_fallback, "未检测到 source/ 示例图片，已生成基础几何测试图。"
