import argparse
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from PyQt6.QtWidgets import QApplication

from gui import HybridImageWindow
from widgets import apply_application_icon, init_platform_taskbar_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多尺度藏图系统")
    parser.add_argument("--near", type=str, default="", help="可选：预加载近看主体图像路径")
    parser.add_argument("--far", type=str, default="", help="可选：预加载远看主体图像路径")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    init_platform_taskbar_id()

    app = QApplication(sys.argv)
    app.setApplicationName("Hybrid-Image")

    window = HybridImageWindow(near_path=args.near, far_path=args.far)
    apply_application_icon(app, window)

    window.show_fitted_to_screen()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
