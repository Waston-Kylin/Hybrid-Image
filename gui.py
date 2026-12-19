"""
UI:
- Image input / output & feature alignment
- Spatial / frequency-domain filtering & color strategy
- Visibility sliders for sigma1, sigma2, alpha, beta and overflow mode
- Local mask protection (brush, eraser, rectangle/ellipse selection, edge/saliency auto mask, feathering)
- Multi-scale preview (1x ~ 1/16 Gaussian pyramid for near/far viewing distance simulation)
"""

import sys
from typing import Callable, Optional, Tuple
import cv2
import numpy as np
from PyQt6.QtCore import QRect, Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QPlainTextEdit,
    QStackedWidget,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtGui import QPixmap

from alignment import align_auto_features, align_manual_points, match_canvas_size
from examples import (
    EXAMPLES,
    PORTRAIT_CONTRAST,
    PORTRAIT_FONT_SIZE,
    PORTRAIT_TEXT,
)
from filters import FilterDomain
from fusion import (
    ColorStrategy,
    FusionOutput,
    FusionParams,
    MaskProtectMode,
    OverflowMode,
    synthesize_hybrid_image,
    synthesize_triple_hybrid_image,
)
from io_utils import SOURCE_DIR, load_default_pair, load_image_rgb, save_image_rgb
from mask import LocalMaskManager
from pyramid import render_pyramid_canvas, resize_for_distance_preview
from typography import TextStyle, render_text_image, portrait_bands
from widgets import (
    BaseImageCanvas,
    MaskInteractiveCanvas,
    PointSelectCanvas,
    PyramidStripWidget,
    numpy_rgb_to_qimage,
)


DEMO_TEXT = "HYBRID\nIMAGE"


class HybridImageWindow(QMainWindow):
    """Main window"""

    def __init__(self, near_path: str = "", far_path: str = "") -> None:
        super().__init__()
        self.setWindowTitle("多尺度藏图 (Hybrid Image)")
        self.setMinimumSize(820, 560)

        # main image & condition data
        self.raw_near_img: Optional[np.ndarray] = None
        self.texts = {"near": "", "mid": "", "far": ""}
        self.text_styles = {"near": TextStyle(), "mid": TextStyle(), "far": TextStyle()}
        self.far_img: Optional[np.ndarray] = None
        self.aligned_near_img: Optional[np.ndarray] = None
        self.raw_mid_img: Optional[np.ndarray] = None
        self.aligned_mid_img: Optional[np.ndarray] = None
        self.triple_mode: bool = False
        self._loading_example = False
        self._dirty = {"mix": False, "portrait": False}
        self._example_key = ""
        self._mix_preset = ""
        self._text_size = (1440, 960)

        # Typographic-portrait editor state.
        self.portrait_mode: bool = False
        self.portrait_photo: Optional[np.ndarray] = None
        self.portrait_text = ""
        self.portrait_font_size: int = PORTRAIT_FONT_SIZE
        self.portrait_contrast: float = PORTRAIT_CONTRAST
        self.portrait_result: Optional[np.ndarray] = None

        self.params = FusionParams()
        self.mask_manager = LocalMaskManager()
        self.feather_sigma: float = 12.0
        self.distance_scale: float = 1.0
        self.preview_channel: str = "hybrid" # hybrid | high | mid | low | mask

        self.last_output: Optional[FusionOutput] = None
        self.last_pyramid_rgb: Optional[np.ndarray] = None

        # Debounce timer
        self._update_timer = QTimer(self)
        self._update_timer.setSingleShot(True)
        self._update_timer.timeout.connect(self._recompute_all)

        self._build_ui()
        if near_path or far_path:
            # Explicit command-line inputs keep the original two-image workflow.
            near, far, _ = load_default_pair()
            self.raw_near_img = load_image_rgb(near_path) if near_path else near
            self.far_img = load_image_rgb(far_path) if far_path else far
            self._reset_to_basic_alignment(clear_mask=True)
        else:
            self._load_example("classic2")

    # interface
    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root_layout.addWidget(main_splitter)

        # Left: images
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        upper_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left upper: I1 & I2
        self.sources = QStackedWidget()
        inputs_container = QWidget()
        inputs_layout = QVBoxLayout(inputs_container)
        inputs_layout.setContentsMargins(0, 0, 0, 0)
        inputs_layout.setSpacing(6)

        near_header = QHBoxLayout()
        self.lbl_near_title = QLabel("近看 · 高频")
        self.lbl_near_title.setStyleSheet("font-weight: 600;")
        self.btn_load_near = QPushButton("加载近看图")
        self.btn_load_near.clicked.connect(lambda: self._load_photo("near"))
        near_header.addWidget(self.lbl_near_title)
        near_header.addStretch()
        self.btn_type_near = QPushButton("打字输入")
        self.btn_type_near.clicked.connect(lambda: self._on_input_text("near"))
        near_header.addWidget(self.btn_type_near)
        near_header.addWidget(self.btn_load_near)
        inputs_layout.addLayout(near_header)

        self.canvas_near = PointSelectCanvas("近看：打字或加载图片")
        self.canvas_near.points_changed.connect(self._on_points_updated)
        inputs_layout.addWidget(self.canvas_near, stretch=1)

        self.mid_header = QWidget()
        mid_layout = QHBoxLayout(self.mid_header)
        mid_layout.setContentsMargins(0, 0, 0, 0)
        mid_layout.setSpacing(6)

        self.lbl_mid_title = QLabel("中景 · 中频")
        self.lbl_mid_title.setStyleSheet("font-weight: 600;")
        self.btn_align_mid = QPushButton("自动对齐")
        self.btn_align_mid.clicked.connect(self._on_align_mid)
        self.btn_load_mid = QPushButton("加载中景图")
        self.btn_load_mid.clicked.connect(lambda: self._load_photo("mid"))
        self.btn_type_mid = QPushButton("打字输入")
        self.btn_type_mid.clicked.connect(lambda: self._on_input_text("mid"))
        mid_layout.addWidget(self.lbl_mid_title)
        mid_layout.addStretch()
        mid_layout.addWidget(self.btn_type_mid)
        mid_layout.addWidget(self.btn_align_mid)
        mid_layout.addWidget(self.btn_load_mid)
        inputs_layout.addWidget(self.mid_header)

        self.canvas_mid = BaseImageCanvas("中景：打字或加载图片")
        inputs_layout.addWidget(self.canvas_mid, stretch=1)
        self.mid_header.hide()
        self.canvas_mid.hide()

        far_header = QHBoxLayout()
        self.lbl_far_title = QLabel("远看 · 低频")
        self.lbl_far_title.setStyleSheet("font-weight: 600;")
        self.btn_load_far = QPushButton("加载远看图")
        self.btn_load_far.clicked.connect(lambda: self._load_photo("far"))
        far_header.addWidget(self.lbl_far_title)
        far_header.addStretch()
        self.btn_type_far = QPushButton("打字输入")
        self.btn_type_far.clicked.connect(lambda: self._on_input_text("far"))
        far_header.addWidget(self.btn_type_far)
        far_header.addWidget(self.btn_load_far)
        inputs_layout.addLayout(far_header)

        self.canvas_far = PointSelectCanvas("远看：打字或加载图片")
        self.canvas_far.points_changed.connect(self._on_points_updated)
        inputs_layout.addWidget(self.canvas_far, stretch=1)

        for canvas in (self.canvas_near, self.canvas_mid, self.canvas_far):
            canvas.setMinimumHeight(84)

        self.sources.addWidget(inputs_container)
        portrait_sources = QWidget()
        column = QVBoxLayout(portrait_sources)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(QLabel("输入文字 · 高频"))
        self.body_editor = QPlainTextEdit()
        self.body_editor.setPlaceholderText("在此输入正文，文字将按阅读顺序循环排满照片。")
        self.body_editor.textChanged.connect(self._on_portrait_text_changed)
        column.addWidget(self.body_editor, 1)
        photo_row = QHBoxLayout()
        photo_row.addWidget(QLabel("目标照片 · 低频"))
        photo_row.addStretch()
        self.btn_photo = QPushButton("加载照片")
        self.btn_photo.clicked.connect(lambda: self._load_photo("portrait"))
        photo_row.addWidget(self.btn_photo)
        column.addLayout(photo_row)
        self.canvas_photo = BaseImageCanvas("请加载一张照片")
        column.addWidget(self.canvas_photo, 2)
        self.sources.addWidget(portrait_sources)
        upper_splitter.addWidget(self.sources)

        # Middle: results
        center_container = QWidget()
        center_layout = QVBoxLayout(center_container)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(6)

        preview_bar = QHBoxLayout()
        lbl_main = QLabel("预览")
        lbl_main.setStyleSheet("font-weight: 600;")
        self.combo_view_mode = QComboBox()
        self.combo_view_mode.addItem("混合结果", "hybrid") # I_hybrid
        self.combo_view_mode.addItem("近看高频分量", "high") # H1
        self.combo_view_mode.addItem("远看低频分量", "low") # L2
        self.combo_view_mode.addItem("局部权重掩膜", "mask") # M(x,y)
        self.combo_view_mode.currentIndexChanged.connect(self._on_view_mode_changed)

        preview_bar.addWidget(lbl_main)
        preview_bar.addWidget(self.combo_view_mode)
        preview_bar.addStretch()

        lbl_zoom = QLabel("距离")
        self.slider_distance = QSlider(Qt.Orientation.Horizontal)
        self.slider_distance.setRange(6, 100)
        self.slider_distance.setValue(100)
        self.slider_distance.setMinimumWidth(80)
        self.lbl_distance_val = QLabel("100% (近看)")
        self.lbl_distance_val.setFixedWidth(86)
        self.slider_distance.valueChanged.connect(self._on_distance_slider_changed)

        preview_bar.addWidget(lbl_zoom)
        preview_bar.addWidget(self.slider_distance)
        preview_bar.addWidget(self.lbl_distance_val)
        center_layout.addLayout(preview_bar)

        self.canvas_main = MaskInteractiveCanvas("融合结果预览")
        self.canvas_main.stroke_drawn.connect(self._on_mask_stroke)
        self.canvas_main.shape_selected.connect(self._on_mask_shape)
        self.canvas_main.wheel_zoom.connect(self._on_wheel_zoom)
        self.canvas_main.setToolTip("滚动鼠标滚轮调整观看距离")
        center_layout.addWidget(self.canvas_main, stretch=1)

        upper_splitter.addWidget(center_container)
        upper_splitter.setStretchFactor(0, 3)
        upper_splitter.setStretchFactor(1, 5)

        # Bottom: preview
        pyramid_group = QGroupBox("多尺度降采样预览")
        pyramid_layout = QVBoxLayout(pyramid_group)
        pyramid_layout.setContentsMargins(6, 6, 6, 6)
        self.pyramid_widget = PyramidStripWidget()
        pyramid_layout.addWidget(self.pyramid_widget)

        vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        vertical_splitter.addWidget(upper_splitter)
        vertical_splitter.addWidget(pyramid_group)
        vertical_splitter.setStretchFactor(0, 11)
        vertical_splitter.setStretchFactor(1, 5)

        left_layout.addWidget(vertical_splitter)
        main_splitter.addWidget(left_panel)

        # Right: parameters & control center
        sidebar = QWidget()
        sidebar.setMinimumWidth(370)
        sidebar.setMaximumWidth(440)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 0, 0)
        self._build_workspace_bar(side)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        side.addWidget(self.scroll, 1)

        ctrl_container = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_container)
        ctrl_layout.setContentsMargins(8, 8, 8, 8)
        ctrl_layout.setSpacing(10)

        self.group_io = self._build_io_and_align_group()
        self.group_filter = self._build_filter_and_color_group()
        self.group_visibility = self._build_visibility_sliders_group()
        self.group_mask = self._build_local_mask_group()
        self.group_portrait = self._build_portrait_group()
        self.advanced = QCheckBox("高级设置：对齐、滤波与局部保护")
        self.advanced.toggled.connect(self._show_advanced)
        for widget in (self.group_portrait, self.group_visibility, self.advanced,
                       self.group_io, self.group_filter, self.group_mask):
            ctrl_layout.addWidget(widget)
        ctrl_layout.addStretch()
        self.scroll.setWidget(ctrl_container)
        main_splitter.addWidget(sidebar)
        self._set_mode("dual")
        main_splitter.setStretchFactor(0, 7)
        main_splitter.setStretchFactor(1, 3)

        self.statusBar().showMessage("加载成功：支持调节高低频参数、特征对齐、局部掩膜保护与多尺度金字塔预览。")

    def show_fitted_to_screen(self) -> None:
        """Full screen or maximized window"""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            self.resize(1360, 860)
            self.showMaximized()
            return

        avail: QRect = screen.availableGeometry()
        if sys.platform == "darwin":
            self.setGeometry(avail)
            self.show()
        else:
            norm_w = min(avail.width(), max(820, int(avail.width() * 0.88)))
            norm_h = min(avail.height(), max(560, int(avail.height() * 0.88)))
            norm_x = avail.x() + max(0, (avail.width() - norm_w) // 2)
            norm_y = avail.y() + max(0, (avail.height() - norm_h) // 2)
            self.setGeometry(norm_x, norm_y, norm_w, norm_h)
            self.showMaximized()

    def _create_labeled_slider(
        self,
        parent_layout: QVBoxLayout,
        title: str,
        min_val: int,
        max_val: int,
        init_val: int,
        formatter: Callable[[int], str],
        on_change: Callable[[int], None],
    ) -> Tuple[QSlider, QLabel]:
        row_top = QHBoxLayout()
        lbl_name = QLabel(title)
        lbl_val = QLabel(formatter(init_val))
        lbl_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lbl_val.setStyleSheet("color: #1f5fa8; font-weight: 600;")
        row_top.addWidget(lbl_name)
        row_top.addStretch()
        row_top.addWidget(lbl_val)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(init_val)

        def _handle(v: int) -> None:
            lbl_val.setText(formatter(v))
            on_change(v)

        slider.valueChanged.connect(_handle)
        parent_layout.addLayout(row_top)
        parent_layout.addWidget(slider)
        return slider, lbl_val

    def _build_workspace_bar(self, layout: QVBoxLayout) -> None:
        def tabs(labels, on_click=None):
            row = QHBoxLayout()
            group = QButtonGroup(self)
            buttons = []
            for label, mode in labels:
                button = QPushButton(label)
                button.setCheckable(True)
                button.setMinimumHeight(30)
                button.setStyleSheet("QPushButton:checked {background:#19558e; color:white; "
                                     "font-weight:600; border:1px solid #174878; border-radius:4px;}")
                group.addButton(button)
                handler = on_click if on_click is not None else self._set_mode
                button.clicked.connect(lambda checked, m=mode: handler(m))
                row.addWidget(button, 1)
                buttons.append(button)
            return row, buttons

        row, (self.btn_dual, self.btn_triple) = tabs(
            [("双图", "dual"), ("三图", "triple")],
            on_click=self._on_band_tab_clicked,
        )
        self.btn_new = QPushButton("新建")
        self.btn_new.setToolTip("清空当前创作区，保留所选模式")
        self.btn_new.setMinimumHeight(30)
        self.btn_new.clicked.connect(self._new_work)
        row.addWidget(self.btn_new)
        layout.addLayout(row)
        self.dual_tools = QWidget()
        row, (self.btn_mix, self.btn_portrait) = tabs([("普通混合", "dual"), ("文字像素画", "portrait")])
        row.setContentsMargins(0, 0, 0, 0)
        self.dual_tools.setLayout(row)
        layout.addWidget(self.dual_tools)
        self.group_examples = self._build_example_selector()
        layout.addWidget(self.group_examples)
        row = QHBoxLayout()
        self.btn_save = QPushButton("保存成品")
        self.btn_save.clicked.connect(self._on_save_hybrid)
        self.btn_pyramid = QPushButton("保存金字塔")
        self.btn_pyramid.clicked.connect(self._on_save_pyramid)
        self.btn_pixels = QPushButton("原始像素")
        self.btn_pixels.clicked.connect(self._view_fullres)
        for button in (self.btn_save, self.btn_pyramid, self.btn_pixels):
            row.addWidget(button)
        layout.addLayout(row)

    def _show_advanced(self) -> None:
        show = not self.portrait_mode and self.advanced.isChecked()
        for group in (self.group_io, self.group_filter):
            group.setVisible(show)
        self.group_mask.setVisible(show)

    def _build_example_selector(self) -> QGroupBox:
        box = QGroupBox("加载示例")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(6, 6, 6, 6)

        self.combo_examples = QComboBox()
        self.combo_examples.addItem("请选择示例…", "")
        self.combo_examples.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        last_group = None
        for group, label, key in EXAMPLES:
            if group != last_group:
                if last_group is not None:
                    self.combo_examples.insertSeparator(self.combo_examples.count())
                self.combo_examples.addItem(f"── {group} ──", None)
                self.combo_examples.model().item(self.combo_examples.count() - 1).setEnabled(False)
                last_group = group
            self.combo_examples.addItem(label, key)
        self.combo_examples.setCurrentIndex(0)
        self.combo_examples.model().item(0).setEnabled(False)
        # activated also fires when the user deliberately reloads the same preset.
        self.combo_examples.activated.connect(self._on_example_selected)
        layout.addWidget(self.combo_examples)
        return box

    def _build_io_and_align_group(self) -> QGroupBox:
        box = QGroupBox("图像管理与特征对齐")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        btn_swap = QPushButton("交换近/远看图")
        btn_swap.clicked.connect(self._on_swap_images)
        layout.addWidget(btn_swap)
        self.chk_manual_pick = QCheckBox("手动选点（近看、远看各选一点，右键撤销）")
        self.chk_manual_pick.setStyleSheet("QCheckBox { font-size: 12px; }")
        self.chk_manual_pick.toggled.connect(self._on_toggle_manual_pick)
        layout.addWidget(self.chk_manual_pick)

        self.lbl_points_status = QLabel("当前选点：I1 已选 0 点 | I2 已选 0 点")
        self.lbl_points_status.setStyleSheet("color: #555; font-size: 12px;")
        layout.addWidget(self.lbl_points_status)

        row_manual = QHBoxLayout()
        btn_apply_manual = QPushButton("执行手动选点对齐")
        btn_apply_manual.clicked.connect(self._on_apply_manual_align)
        btn_clear_pts = QPushButton("清空选点")
        btn_clear_pts.clicked.connect(self._on_clear_points)
        row_manual.addWidget(btn_apply_manual)
        row_manual.addWidget(btn_clear_pts)
        layout.addLayout(row_manual)

        row_auto_cfg = QHBoxLayout()
        self.combo_detector = QComboBox()
        self.combo_detector.addItem("SIFT 特征", "SIFT")
        self.combo_detector.addItem("ORB 特征", "ORB")
        self.combo_transform = QComboBox()
        self.combo_transform.addItem("仿射变换", "affine")
        self.combo_transform.addItem("相似变换", "similarity")
        self.combo_transform.addItem("单应性变换", "homography")
        row_auto_cfg.addWidget(self.combo_detector)
        row_auto_cfg.addWidget(self.combo_transform)
        layout.addLayout(row_auto_cfg)

        row_auto_btn = QHBoxLayout()
        btn_auto_align = QPushButton("自动特征匹配对齐")
        btn_auto_align.clicked.connect(self._on_apply_auto_align)
        btn_reset_align = QPushButton("重置为基础对齐")
        btn_reset_align.clicked.connect(self._on_reset_alignment)
        row_auto_btn.addWidget(btn_auto_align)
        row_auto_btn.addWidget(btn_reset_align)
        layout.addLayout(row_auto_btn)

        return box

    def _build_filter_and_color_group(self) -> QGroupBox:
        box = QGroupBox("滤波器设计与色彩策略")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        row_f = QHBoxLayout()
        row_f.addWidget(QLabel("滤波器类型:"))
        self.combo_filter = QComboBox()
        self.combo_filter.addItem("空间域高斯滤波", FilterDomain.SPATIAL_GAUSSIAN)
        self.combo_filter.addItem("频域 FFT 高斯滤波", FilterDomain.FREQ_GAUSSIAN)
        self.combo_filter.addItem("频域 FFT 巴特沃斯滤波", FilterDomain.FREQ_BUTTERWORTH)
        self.combo_filter.addItem("频域 FFT 理想滤波", FilterDomain.FREQ_IDEAL)
        self.combo_filter.currentIndexChanged.connect(self._on_filter_or_color_changed)
        row_f.addWidget(self.combo_filter, stretch=1)
        layout.addLayout(row_f)

        row_c = QHBoxLayout()
        row_c.addWidget(QLabel("色彩保留模式:"))
        self.combo_color = QComboBox()
        self.combo_color.addItem("低频彩色 + 高频灰度", ColorStrategy.LOW_COLOR_HIGH_GRAY)
        self.combo_color.addItem("全彩色", ColorStrategy.BOTH_COLOR)
        self.combo_color.addItem("低频灰度 + 高频彩色", ColorStrategy.LOW_GRAY_HIGH_COLOR)
        self.combo_color.addItem("全灰度", ColorStrategy.BOTH_GRAY)
        self.combo_color.currentIndexChanged.connect(self._on_filter_or_color_changed)
        row_c.addWidget(self.combo_color, stretch=1)
        layout.addLayout(row_c)

        self.slider_high_sat, _ = self._create_labeled_slider(
            layout,
            "高频图色彩饱和度（彩色高频模式）",
            0,
            100,
            int(self.params.high_saturation * 100),
            lambda v: f"{v}%",
            self._on_high_sat_changed,
        )
        self.slider_high_sat.setEnabled(False)

        row_ov = QHBoxLayout()
        row_ov.addWidget(QLabel("像素防溢出处理:"))
        self.combo_overflow = QComboBox()
        self.combo_overflow.addItem("像素值截断（亮度稳定）", OverflowMode.CLIP)
        self.combo_overflow.addItem("线性归一化", OverflowMode.NORMALIZE)
        self.combo_overflow.currentIndexChanged.connect(self._on_filter_or_color_changed)
        row_ov.addWidget(self.combo_overflow, stretch=1)
        layout.addLayout(row_ov)

        return box

    def _build_visibility_sliders_group(self) -> QGroupBox:
        box = QGroupBox("调节显现程度")
        layout = QVBoxLayout(box)
        layout.setSpacing(5)

        self.slider_sigma1, _ = self._create_labeled_slider(
            layout,
            "高频截止尺度（越大保留近看结构越多）",
            5,
            300,
            int(self.params.sigma1 * 10),
            lambda v: f"{v / 10.0:.1f}",
            lambda v: self._set_param_and_schedule("sigma1", v / 10.0),
        )

        self.slider_sigma2, _ = self._create_labeled_slider(
            layout,
            "低频截止尺度（越大远看图越模糊平滑）",
            10,
            450,
            int(self.params.sigma2 * 10),
            lambda v: f"{v / 10.0:.1f}",
            lambda v: self._set_param_and_schedule("sigma2", v / 10.0),
        )

        self.slider_alpha, _ = self._create_labeled_slider(
            layout,
            "高频细节权重（近看主体显现强度）",
            0,
            300,
            int(self.params.alpha * 100),
            lambda v: f"{v / 100.0:.2f}",
            lambda v: self._set_param_and_schedule("alpha", v / 100.0),
        )

        self.slider_beta, _ = self._create_labeled_slider(
            layout,
            "低频轮廓权重（远看主体显现强度）",
            0,
            250,
            int(self.params.beta * 100),
            lambda v: f"{v / 100.0:.2f}",
            lambda v: self._set_param_and_schedule("beta", v / 100.0),
        )

        self.mid_weight = QWidget()
        mid_layout = QVBoxLayout(self.mid_weight)
        mid_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.mid_weight)
        self.slider_alpha_mid, _ = self._create_labeled_slider(
            mid_layout,
            "中频结构权重（中景主体显现强度）",
            0,
            300,
            int(self.params.alpha_mid * 100),
            lambda v: f"{v / 100.0:.2f}",
            lambda v: self._set_param_and_schedule("alpha_mid", v / 100.0),
        )
        self.slider_alpha_mid.setEnabled(False)

        return box

    def _build_local_mask_group(self) -> QGroupBox:
        box = QGroupBox("保护局部")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        row_tool = QHBoxLayout()
        row_tool.addWidget(QLabel("主画布交互:"))
        self.combo_mask_tool = QComboBox()
        self.combo_mask_tool.addItem("仅浏览", "none")
        self.combo_mask_tool.addItem("画笔涂抹保护区（右键擦除）", "brush")
        self.combo_mask_tool.addItem("橡皮擦除保护区", "eraser")
        self.combo_mask_tool.addItem("矩形框选局部区域", "rect")
        self.combo_mask_tool.addItem("椭圆框选局部区域", "ellipse")
        self.combo_mask_tool.currentIndexChanged.connect(self._on_mask_tool_changed)
        row_tool.addWidget(self.combo_mask_tool, stretch=1)
        layout.addLayout(row_tool)

        self.chk_show_mask = QCheckBox("在主视图叠加显示半透明红色掩膜区域")
        self.chk_show_mask.setChecked(True)
        self.chk_show_mask.toggled.connect(self.canvas_main.set_show_mask_overlay)
        layout.addWidget(self.chk_show_mask)

        row_mode = QHBoxLayout()
        row_mode.addWidget(QLabel("局部保护作用:"))
        self.combo_mask_mode = QComboBox()
        self.combo_mask_mode.addItem("强化近看特征・抑制低频干扰", MaskProtectMode.BOOST_NEAR_SUPPRESS_FAR)
        self.combo_mask_mode.addItem("抑制近看纹理・保护远看平滑区", MaskProtectMode.SUPPRESS_HIGH_PROTECT_FAR)
        self.combo_mask_mode.addItem("局部平滑还原近看原图", MaskProtectMode.PRESERVE_NEAR_IMAGE)
        self.combo_mask_mode.currentIndexChanged.connect(self._on_mask_mode_changed)
        row_mode.addWidget(self.combo_mask_mode, stretch=1)
        layout.addLayout(row_mode)

        grid_auto = QGridLayout()
        btn_edge_mask = QPushButton("基于边缘自动生成")
        btn_edge_mask.clicked.connect(self._on_auto_edge_mask)
        btn_sal_mask = QPushButton("基于显著性自动生成")
        btn_sal_mask.clicked.connect(self._on_auto_saliency_mask)
        btn_inv_mask = QPushButton("反转掩膜")
        btn_inv_mask.clicked.connect(self._on_invert_mask)
        btn_clr_mask = QPushButton("清空掩膜")
        btn_clr_mask.clicked.connect(self._on_clear_mask)

        grid_auto.addWidget(btn_edge_mask, 0, 0)
        grid_auto.addWidget(btn_sal_mask, 0, 1)
        grid_auto.addWidget(btn_inv_mask, 1, 0)
        grid_auto.addWidget(btn_clr_mask, 1, 1)
        layout.addLayout(grid_auto)

        self.slider_brush, _ = self._create_labeled_slider(
            layout,
            "画笔半径",
            3,
            90,
            22,
            lambda v: f"{v} px",
            self.canvas_main.set_brush_radius,
        )

        self.slider_feather, _ = self._create_labeled_slider(
            layout,
            "掩膜边缘羽化平滑度",
            0,
            45,
            int(self.feather_sigma),
            lambda v: f"σ = {v}",
            self._on_feather_changed,
        )

        self.slider_mask_strength, _ = self._create_labeled_slider(
            layout,
            "局部掩膜保护强度",
            0,
            100,
            int(self.params.mask_strength * 100),
            lambda v: f"{v}%",
            lambda v: self._set_param_and_schedule("mask_strength", v / 100.0),
        )

        return box

    def _build_portrait_group(self) -> QGroupBox:
        box = QGroupBox("文字像素画")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        hint = QLabel("在左侧填写正文并加载照片。近看读文字，缩小后看轮廓。点击「原始像素」可查看细节。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.slider_portrait_font, _ = self._create_labeled_slider(
            layout,
            "文字字号",
            14,
            64,
            self.portrait_font_size,
            lambda v: f"{v} px",
            self._on_portrait_font_changed,
        )

        self.slider_portrait_contrast, _ = self._create_labeled_slider(
            layout,
            "文字对比度",
            20,
            95,
            int(self.portrait_contrast * 100),
            lambda v: f"{v}%",
            self._on_portrait_contrast_changed,
        )

        return box

    @property
    def _workspace(self) -> str:
        return "portrait" if self.portrait_mode else "mix"

    def _set_mode(self, mode: str) -> None:
        # The two ordinary modes share sources; the portrait keeps its own draft.
        old = (self.triple_mode, self.portrait_mode)
        self.triple_mode = mode == "triple"
        self.portrait_mode = mode == "portrait"
        self.btn_dual.setChecked(not self.triple_mode)
        self.btn_triple.setChecked(self.triple_mode)
        self.dual_tools.setVisible(not self.triple_mode)
        self.btn_portrait.setChecked(self.portrait_mode)
        self.btn_mix.setChecked(not self.portrait_mode)
        self.sources.setCurrentIndex(int(self.portrait_mode))
        self.mid_header.setVisible(self.triple_mode)
        self.canvas_mid.setVisible(self.triple_mode)
        self.mid_weight.setVisible(self.triple_mode)
        self.advanced.setVisible(not self.portrait_mode)
        self.group_visibility.setVisible(not self.portrait_mode)
        self.group_portrait.setVisible(self.portrait_mode)
        self._show_advanced()
        self.scroll.verticalScrollBar().setValue(0)
        if old != (self.triple_mode, self.portrait_mode):
            self._select_example("")
            self.combo_view_mode.setCurrentIndex(0)
            self.slider_distance.setValue(100)
        mask_index = self.combo_view_mode.findData("mask")
        if self.portrait_mode and mask_index >= 0:
            self.combo_view_mode.removeItem(mask_index)
        elif not self.portrait_mode and mask_index < 0:
            self.combo_view_mode.addItem("局部权重掩膜", "mask")
        self._update_mid_controls()
        self._update_canvas_tool_mode()
        self._schedule_recompute()
        if old != (self.triple_mode, self.portrait_mode) and not self._loading_example:
            self.statusBar().showMessage("在左侧添加素材，或点击新建清空当前创作区。")

    def _active_canvas_tool_mode(self) -> str:
        if self.portrait_mode or self._missing_sources():
            return "none"
        return self.combo_mask_tool.currentData()

    def _update_canvas_tool_mode(self) -> None:
        if hasattr(self, "canvas_main"):
            self.canvas_main.set_tool_mode(self._active_canvas_tool_mode())

    def _select_example(self, key: str) -> None:
        self._example_key = key
        self.combo_examples.setCurrentIndex(self.combo_examples.findData(key))

    def _on_band_tab_clicked(self, mode: str) -> None:
        if not self._dirty["mix"]:
            if mode == "triple" and self._mix_preset == "classic2":
                self._load_example("classic3")
                return
            if mode == "dual" and self._mix_preset == "classic3":
                self._load_example("classic2")
                return
        self._set_mode(mode)

    def _edited(self) -> None:
        if not self._loading_example:
            self._dirty[self._workspace] = True
            if self._workspace == "mix":
                self._mix_preset = ""
            self._select_example("")
        self._schedule_recompute()

    def _on_example_selected(self, index: int) -> None:
        key = self.combo_examples.itemData(index)
        if key:
            self._load_example(key)

    def _new_work(self) -> None:
        self._replace_workspace("", self.portrait_mode)

    def _load_example(self, key: str) -> None:
        if key not in {entry[2] for entry in EXAMPLES}:
            raise ValueError(key)
        self._replace_workspace(key, key == "portrait")

    def _replace_workspace(self, key: str, portrait: bool) -> None:
        target = "portrait" if portrait else "mix"
        if self._dirty[target]:
            name = "文字像素画" if portrait else "混合图像"
            answer = QMessageBox.question(
                self, "替换未保存的作品？", f"{name}有未保存的修改。继续将替换这些内容。",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Discard:
                self._select_example(self._example_key)
                return
        self._loading_example = True
        try:
            if portrait:
                photo = load_image_rgb(SOURCE_DIR / "einstein.png", max_dim=0) if key else None
                self._set_mode("portrait")
                self.portrait_photo = photo
                self.canvas_photo.set_image(photo)
                self.body_editor.setPlainText(PORTRAIT_TEXT if key else "")
                self.slider_portrait_font.setValue(PORTRAIT_FONT_SIZE)
                self.slider_portrait_contrast.setValue(round(PORTRAIT_CONTRAST * 100))
            else:
                self._reset_mix(key)
            self.combo_view_mode.setCurrentIndex(0)
            self.slider_distance.setValue(100)
            self._dirty[target] = False
            self._select_example(key)
            self._recompute_all()
            self.statusBar().showMessage("滚动鼠标滚轮调整观看距离。" if key else "新建作品：请在左侧添加素材。")
        except (OSError, ValueError) as exc:
            self._select_example(self._example_key)
            QMessageBox.warning(self, "示例加载失败", str(exc))
        finally:
            self._loading_example = False

    def _reset_mix(self, key: str) -> None:
        triple = key == "classic3" if key else self.triple_mode
        self._mix_preset = key if key in ("classic2", "classic3") else ""
        self.texts = {band: "" for band in ("near", "mid", "far")}
        self.text_styles = {band: TextStyle() for band in self.texts}
        self.raw_near_img = self.raw_mid_img = self.far_img = None
        preset = FusionParams(sigma1=4.0, sigma2=6.0, alpha=1.00, alpha_mid=1.15) if triple else FusionParams()
        if key:
            einstein, self.far_img, _ = load_default_pair()
            if triple:
                self.texts["near"] = DEMO_TEXT
                self.raw_mid_img = einstein
            else:
                self.raw_near_img = einstein
        self._set_mode("triple" if triple else "dual")
        self.advanced.setChecked(False)
        self.chk_manual_pick.setChecked(False)
        self.combo_mask_tool.setCurrentIndex(0)
        self.combo_mask_mode.setCurrentIndex(0)
        self.chk_show_mask.setChecked(True)
        self.slider_feather.setValue(12)
        self.slider_brush.setValue(22)
        self.slider_mask_strength.setValue(round(preset.mask_strength * 100))
        self.combo_filter.setCurrentIndex(0)
        self.combo_color.setCurrentIndex(self.combo_color.findData(preset.color_strategy))
        self.combo_overflow.setCurrentIndex(0)
        self.slider_high_sat.setValue(round(preset.high_saturation * 100))
        self.slider_sigma1.setValue(round(preset.sigma1 * 10))
        self.slider_sigma2.setValue(round(preset.sigma2 * 10))
        self.slider_alpha.setValue(round(preset.alpha * 100))
        self.slider_alpha_mid.setValue(round(preset.alpha_mid * 100))
        self.slider_beta.setValue(round(preset.beta * 100))
        self._reset_to_basic_alignment(clear_mask=True)

    def _on_input_text(self, band: str = "near") -> None:
        title = {"near": "近看文字", "mid": "中景文字", "far": "远看文字"}[band]
        text, ok = QInputDialog.getMultiLineText(self, title, "输入文字（可换行）：", self.texts[band])
        if ok and text.strip():
            self.texts[band] = text.strip()
            self._source_changed(band)

    def _on_portrait_text_changed(self) -> None:
        self.portrait_text = self.body_editor.toPlainText().strip()
        self._edited()
        if self._update_timer.isActive():
            self._update_timer.start(140)

    def _on_portrait_font_changed(self, val: int) -> None:
        self.portrait_font_size = val
        self._edited()

    def _on_portrait_contrast_changed(self, val: int) -> None:
        self.portrait_contrast = val / 100.0
        self._edited()

    def _view_fullres(self) -> None:
        if not self._flush_result():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("成品 · 原始像素")
        layout = QVBoxLayout(dialog)
        scroll = QScrollArea(dialog)
        label = QLabel()
        image = self.last_output.hybrid_uint8
        label.setPixmap(QPixmap.fromImage(numpy_rgb_to_qimage(image)))
        label.adjustSize()
        scroll.setWidget(label)
        layout.addWidget(scroll)
        screen = self.screen().availableGeometry()
        h, w = image.shape[:2]
        dialog.resize(min(w + 40, int(screen.width() * .85)), min(h + 40, int(screen.height() * .8)))
        dialog.exec()

    def _load_photo(self, band: str) -> None:
        title = {"near": "近看图", "mid": "中景图", "far": "远看图", "portrait": "目标照片"}[band]
        path, _ = QFileDialog.getOpenFileName(self, "选择" + title, str(SOURCE_DIR),
                                               "图像文件 (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not path:
            return
        try:
            img = load_image_rgb(path, max_dim=1440 if band == "portrait" else 720)
        except (ValueError, OSError, cv2.error) as exc:
            QMessageBox.critical(self, "读取图像失败", str(exc))
            return
        if band == "portrait":
            self.portrait_photo = img
            self.canvas_photo.set_image(img)
            self._edited()
        else:
            self.texts[band] = ""
            self.text_styles[band] = TextStyle()
            if band == "near":
                self.raw_near_img = img
            elif band == "mid":
                self.raw_mid_img = img
            else:
                self.far_img = img
            self._source_changed(band)
        self.statusBar().showMessage(f"已加载{title}：{path}")

    def _source_changed(self, band: str) -> None:
        if band == "far":
            self._reset_to_basic_alignment(clear_mask=True)
        elif band == "near":
            self.chk_manual_pick.setChecked(False)
            self._reset_near_alignment()
        else:
            self._reset_mid_alignment()
        self._update_mid_controls()
        self._edited()

    def _on_swap_images(self) -> None:
        if self.raw_near_img is None or self.far_img is None:
            return
        self.raw_near_img, self.far_img = self.far_img, self.raw_near_img
        for sources in (self.texts, self.text_styles):
            sources["near"], sources["far"] = sources["far"], sources["near"]
        self._source_changed("far")

    def _update_mid_controls(self) -> None:
        enabled = self.triple_mode and self.raw_mid_img is not None
        self.slider_alpha_mid.setEnabled(enabled)
        self.btn_align_mid.setEnabled(enabled and self.far_img is not None)
        index = self.combo_view_mode.findData("mid")
        if enabled and index == -1:
            self.combo_view_mode.insertItem(2, "中景中频分量", "mid")
        elif not enabled and index != -1:
            if self.preview_channel == "mid":
                self.combo_view_mode.setCurrentIndex(0)
            self.combo_view_mode.removeItem(index)

    def _on_align_mid(self) -> None:
        if self.raw_mid_img is None or self.far_img is None:
            return
        det = self.combo_detector.currentData()
        trans = self.combo_transform.currentData()
        res = align_auto_features(self.raw_mid_img, self.far_img, detector_type=det, transform_type=trans)
        self.aligned_mid_img = res.aligned_image
        self.canvas_mid.set_image(self.aligned_mid_img)
        self._edited()
        if res.success:
            self.statusBar().showMessage("中景图：" + res.message)
        else:
            QMessageBox.information(self, "中景图自动对齐", res.message)

    def _canvas_shape(self) -> tuple[int, int]:
        return self.far_img.shape[:2] if self.far_img is not None else self._text_size[::-1]

    def _reset_near_alignment(self) -> None:
        th, tw = self._canvas_shape()
        if self.texts["near"]:
            # Reflow the text rather than cropping it when the far image changes.
            self.raw_near_img = render_text_image(self.texts["near"], tw, th, self.text_styles["near"])
        if self.raw_near_img is not None:
            self.aligned_near_img = match_canvas_size(self.raw_near_img, (th, tw))
        else:
            self.aligned_near_img = None
        self.canvas_near.clear_points()
        self.canvas_far.clear_points()
        self._refresh_near_canvas_source()

    def _reset_mid_alignment(self) -> None:
        th, tw = self._canvas_shape()
        if self.texts["mid"]:
            self.raw_mid_img = render_text_image(self.texts["mid"], tw, th, self.text_styles["mid"])
        if self.raw_mid_img is not None:
            self.aligned_mid_img = match_canvas_size(self.raw_mid_img, (th, tw))
        else:
            self.aligned_mid_img = None
        self.canvas_mid.set_image(self.aligned_mid_img)

    def _reset_to_basic_alignment(self, clear_mask: bool = False) -> None:
        if self.texts["far"]:
            self.far_img = render_text_image(self.texts["far"], *self._text_size, self.text_styles["far"])
        th, tw = self._canvas_shape()
        self._reset_near_alignment()
        self._reset_mid_alignment()
        self.canvas_far.set_image(self.far_img)
        self.mask_manager.resize_or_reset(th, tw, keep_content=not clear_mask)
        self._update_mid_controls()
        self._schedule_recompute()

    def _refresh_near_canvas_source(self) -> None:
        """
        point-selection mode display original I1 to ensure that point-selection coordinates do not undergo repeated transformation stacking
        normal conditions, display the aligned I1
        """
        if self.chk_manual_pick.isChecked():
            self.canvas_near.set_image(self.raw_near_img)
        else:
            self.canvas_near.set_image(self.aligned_near_img)

    def _on_toggle_manual_pick(self, checked: bool) -> None:
        self.canvas_near.set_pick_enabled(checked)
        self.canvas_far.set_pick_enabled(checked)
        self._refresh_near_canvas_source()
        if checked:
            self.statusBar().showMessage("手动选点模式已开启：请在左上方 I1 和左下方 I2 依次点击对应特征点，右键撤销。")

    def _on_points_updated(self) -> None:
        n1 = len(self.canvas_near.points)
        n2 = len(self.canvas_far.points)
        self.lbl_points_status.setText(f"当前选点：I1 已选 {n1} 点 | I2 已选 {n2} 点")

    def _on_clear_points(self) -> None:
        self.canvas_near.clear_points()
        self.canvas_far.clear_points()

    def _on_apply_manual_align(self) -> None:
        if self.raw_near_img is None or self.far_img is None:
            return
        res = align_manual_points(
            self.raw_near_img,
            self.far_img.shape[:2],
            self.canvas_near.points,
            self.canvas_far.points,
            transform_mode=self.combo_transform.currentData(),
        )
        if not res.success:
            QMessageBox.warning(self, "手动对齐", res.message)
            return

        self.aligned_near_img = res.aligned_image
        self.chk_manual_pick.setChecked(False)
        self._refresh_near_canvas_source()
        self._edited()
        self.statusBar().showMessage(res.message)

    def _on_apply_auto_align(self) -> None:
        if self.raw_near_img is None or self.far_img is None:
            return
        det = self.combo_detector.currentData()
        trans = self.combo_transform.currentData()
        res = align_auto_features(
            self.raw_near_img,
            self.far_img,
            detector_type=det,
            transform_type=trans,
        )
        self.aligned_near_img = res.aligned_image
        self.chk_manual_pick.setChecked(False)
        self._refresh_near_canvas_source()
        self._edited()
        if res.success:
            self.statusBar().showMessage(res.message)
        else:
            QMessageBox.information(self, "自动特征对齐", res.message)

    def _on_reset_alignment(self) -> None:
        self.chk_manual_pick.setChecked(False)
        self._reset_to_basic_alignment(clear_mask=False)
        self._edited()
        self.statusBar().showMessage("已重置为基础居中尺寸对齐。")

    # Filter, color and display parameters
    def _set_param_and_schedule(self, attr: str, value: float) -> None:
        setattr(self.params, attr, value)
        self._edited()

    def _on_filter_or_color_changed(self) -> None:
        self.params.filter_domain = self.combo_filter.currentData()
        self.params.color_strategy = self.combo_color.currentData()
        self.params.overflow_mode = self.combo_overflow.currentData()

        has_high_color = self.params.color_strategy in (
            ColorStrategy.BOTH_COLOR,
            ColorStrategy.LOW_GRAY_HIGH_COLOR,
        )
        self.slider_high_sat.setEnabled(has_high_color)
        self._edited()

    def _on_high_sat_changed(self, val: int) -> None:
        self.params.high_saturation = val / 100.0
        self._edited()

    def _on_view_mode_changed(self) -> None:
        self.preview_channel = self.combo_view_mode.currentData()
        self._refresh_main_canvas_only()

    def _on_distance_slider_changed(self, val: int) -> None:
        self.distance_scale = val / 100.0
        tag = "近看" if val >= 65 else ("中距" if val >= 28 else "远看")
        self.lbl_distance_val.setText(f"{val}% ({tag})")
        self._refresh_main_canvas_only()

    def _on_wheel_zoom(self, step: int) -> None:
        val = self.slider_distance.value() + step * 4
        val = max(self.slider_distance.minimum(), min(self.slider_distance.maximum(), val))
        self.slider_distance.setValue(val)

    # 局部保护掩膜交互
    def _on_mask_tool_changed(self) -> None:
        mode = self.combo_mask_tool.currentData()
        self._update_canvas_tool_mode()
        if mode != "none":
            self.statusBar().showMessage("局部保护编辑：在主预览图上按住左键涂抹 / 框选保护区域，按住右键擦除。")

    def _on_mask_mode_changed(self) -> None:
        self.params.mask_mode = self.combo_mask_mode.currentData()
        self._edited()

    def _on_feather_changed(self, val: int) -> None:
        self.feather_sigma = float(val)
        self._edited()

    def _on_mask_stroke(self, pt1: tuple, pt2: tuple, is_erase: bool) -> None:
        self.mask_manager.paint_stroke(
            pt1,
            pt2,
            radius=self.slider_brush.value(),
            erase=is_erase,
        )
        self._edited()

    def _on_mask_shape(self, pt1: tuple, pt2: tuple, shape: str, is_erase: bool) -> None:
        self.mask_manager.apply_roi_shape(pt1, pt2, shape=shape, erase=is_erase)
        self._edited()

    def _on_auto_edge_mask(self) -> None:
        if self.aligned_near_img is None:
            return
        self.mask_manager.generate_from_edges(self.aligned_near_img)
        self._edited()
        self.statusBar().showMessage("已根据近看图的梯度边缘结构生成局部保护权重掩膜。")

    def _on_auto_saliency_mask(self) -> None:
        if self.aligned_near_img is None:
            return
        self.mask_manager.generate_from_saliency(self.aligned_near_img)
        self._edited()
        self.statusBar().showMessage("已根据近看图的频域谱残差显著性生成局部保护权重掩膜。")

    def _on_invert_mask(self) -> None:
        self.mask_manager.invert()
        self._edited()
        self.statusBar().showMessage("已反转局部权重掩膜。")

    def _on_clear_mask(self) -> None:
        self.mask_manager.clear()
        self._edited()
        self.statusBar().showMessage("已清空局部保护掩膜。")

    def _missing_sources(self) -> list[str]:
        if self.portrait_mode:
            return [name for name, missing in (("正文", not self.portrait_text),
                    ("目标照片", self.portrait_photo is None)) if missing]
        inputs = [("近看", self.aligned_near_img), ("远看", self.far_img)]
        if self.triple_mode:
            inputs.insert(1, ("中景", self.aligned_mid_img))
        return [name for name, image in inputs if image is None]

    def _schedule_recompute(self) -> None:
        missing = self._missing_sources()
        ready = not missing
        for control in (self.btn_save, self.btn_pyramid, self.btn_pixels, self.combo_view_mode,
                        self.slider_distance, self.group_mask):
            control.setEnabled(ready)
        self.group_io.setEnabled(self.raw_near_img is not None and self.far_img is not None)
        self._update_canvas_tool_mode()
        if missing:
            self._update_timer.stop()
            self.last_output = self.last_pyramid_rgb = self.portrait_result = None
            self.canvas_main.update_mask_overlay(None)
            self.canvas_main.set_image(None)
            self.canvas_main.set_placeholder("请添加：" + "、".join(missing))
            self.pyramid_widget.set_pyramid_canvas(None)
        elif not self._update_timer.isActive():
            self._update_timer.start(18)

    def _flush_result(self) -> bool:
        if self._update_timer.isActive():
            self._recompute_all()
        return self.last_output is not None

    def _recompute_all(self) -> None:
        self._update_timer.stop()
        if self._missing_sources():
            self._schedule_recompute()
            return
        if self.portrait_mode:
            self.last_output = portrait_bands(self.portrait_photo, self.portrait_text,
                                              self.portrait_font_size, self.portrait_contrast)
            self.portrait_result = self.last_output.hybrid_uint8
        else:
            feathered = self.mask_manager.get_feathered_mask(self.feather_sigma)
            if self.triple_mode:
                self.last_output = synthesize_triple_hybrid_image(
                    self.aligned_near_img, self.aligned_mid_img, self.far_img, self.params, feathered)
            else:
                self.last_output = synthesize_hybrid_image(
                    self.aligned_near_img, self.far_img, self.params, feathered)
        self.last_pyramid_rgb = render_pyramid_canvas(self.last_output.hybrid_uint8, levels=5)
        self.pyramid_widget.set_pyramid_canvas(self.last_pyramid_rgb)
        self._refresh_main_canvas_only()

    def _refresh_main_canvas_only(self) -> None:
        if self.last_output is None:
            return
        output = self.last_output
        base_img = output.hybrid_uint8
        feathered = None if self.portrait_mode else self.mask_manager.get_feathered_mask(self.feather_sigma)
        if self.preview_channel == "high":
            base_img = output.high_vis_uint8
        elif self.preview_channel == "low":
            base_img = output.low_vis_uint8
        elif self.preview_channel == "mid" and output.mid_vis_uint8 is not None:
            base_img = output.mid_vis_uint8
        elif self.preview_channel == "mask" and feathered is not None:
            base_img = cv2.cvtColor(np.rint(feathered * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
            feathered = None
        self.canvas_main.update_mask_overlay(feathered)
        scaled_img = resize_for_distance_preview(base_img, self.distance_scale)
        self.canvas_main.set_display_scale(self.distance_scale)
        self.canvas_main.set_image(scaled_img, source_shape=base_img.shape[:2])

    # Save results
    def _on_save_hybrid(self) -> None:
        if not self._flush_result():
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存结果图像",
            "hybrid_result.png",
            "PNG 图像 (*.png);;JPEG 图像 (*.jpg)",
        )
        if not path:
            return
        try:
            save_image_rgb(path, self.last_output.hybrid_uint8)
            self._dirty[self._workspace] = False
            self.statusBar().showMessage(f"混合图像已保存至：{path}")
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))

    def _on_save_pyramid(self) -> None:
        if not self._flush_result():
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存高斯金字塔多尺度预览图",
            "hybrid_pyramid_preview.png",
            "PNG 图像 (*.png);;JPEG 图像 (*.jpg)",
        )
        if not path:
            return
        try:
            save_image_rgb(path, self.last_pyramid_rgb)
            self.statusBar().showMessage(f"高斯金字塔预览图已保存至：{path}")
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
