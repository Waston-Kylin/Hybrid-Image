"""Ready-made classroom examples built on the typography + fusion pipeline.

Each example produces a static image whose meaning changes with viewing
distance; the app's preview slider only resamples that image and never swaps
the source, wording, or blending weights.
"""

from pathlib import Path

import numpy as np

from io_utils import SOURCE_DIR, load_image_rgb, save_image_rgb
from typography import render_typographic_portrait

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"

# Readable typographic portrait: a paragraph of physics cycled across the photo.
PORTRAIT_TEXT = (
    "E = mc²   Energy equals mass times the speed of light squared. "
    "In Einstein’s equation, m is the mass of an object at rest and c is the speed of light in a vacuum. "
    "Even a grain of sand has a remarkable amount of rest energy."
)
PORTRAIT_FONT_SIZE = 22
PORTRAIT_CONTRAST = 0.59

# Example registry: (group label, entry label, key). The GUI builds a grouped
# "加载示例" dropdown from this list and dispatches on `key`.
EXAMPLES = [
    ("2图模式", "经典：爱因斯坦 × 梦露", "classic2"),
    ("2图模式", "公式肖像：文字构成爱因斯坦", "portrait"),
    ("3图模式", "默认：文字 / 爱因斯坦 / 梦露", "classic3"),
]


def build_einstein_portrait(
    long_edge: int = 1440,
    font_size: int = PORTRAIT_FONT_SIZE,
    contrast: float = PORTRAIT_CONTRAST,
    text: str = PORTRAIT_TEXT,
) -> np.ndarray:
    """Return the typographic portrait as a uint8 RGB array."""
    target = load_image_rgb(SOURCE_DIR / "einstein.png", max_dim=0)
    return render_typographic_portrait(target, text, font_size, contrast, long_edge)


def generate_examples() -> list[Path]:
    """Write the example PNG and return its path."""
    EXAMPLES_DIR.mkdir(exist_ok=True)
    portrait_path = EXAMPLES_DIR / "einstein_typography.png"
    save_image_rgb(portrait_path, build_einstein_portrait())
    return [portrait_path]
