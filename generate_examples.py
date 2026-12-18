"""Regenerate the example PNGs in ``examples/``.

Usage::

    python generate_examples.py

Uses the exact same builders the app's "创意示例" menu calls, so the exported
files always match what the UI can reproduce.
"""

import sys

from PyQt6.QtWidgets import QApplication

from examples import generate_examples


def main() -> int:
    app = QApplication(sys.argv)  # Qt font database is required for text layout
    for path in generate_examples():
        print(f"已生成：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
