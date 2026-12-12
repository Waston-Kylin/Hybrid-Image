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
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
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

from alignment import align_auto_features, align_manual_points, match_canvas_size
from filters import FilterDomain
from fusion import (
    ColorStrategy,
    FusionOutput,
    FusionParams,
    MaskProtectMode,
    OverflowMode,
    synthesize_hybrid_image,
)
from io_utils import SOURCE_DIR, load_default_pair, load_image_rgb, save_image_rgb
from mask import LocalMaskManager
from pyramid import render_pyramid_canvas, resize_for_distance_preview
from widgets import MaskInteractiveCanvas, PointSelectCanvas, PyramidStripWidget


class HybridImageWindow(QMainWindow):
    """Main window"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("双尺度藏图 (Hybrid Image)")
        self.setMinimumSize(820, 560)

        # main image & condition data
        self.raw_near_img: Optional[np.ndarray] = None
        self.far_img: Optional[np.ndarray] = None
        self.aligned_near_img: Optional[np.ndarray] = None

        self.params = FusionParams()
        self.mask_manager = LocalMaskManager()
        self.feather_sigma: float = 12.0
        self.distance_scale: float = 1.0
        self.preview_channel: str = "hybrid" # hybrid | high | low | mask

        self.last_output: Optional[FusionOutput] = None
        self.last_pyramid_rgb: Optional[np.ndarray] = None

        # Debounce timer
        self._update_timer = QTimer(self)
        self._update_timer.setSingleShot(True)
        self._update_timer.setInterval(18)
        self._update_timer.timeout.connect(self._recompute_all)

        self._build_ui()
        self._load_builtin_demo()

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
        inputs_container = QWidget()
        inputs_layout = QVBoxLayout(inputs_container)
        inputs_layout.setContentsMargins(0, 0, 0, 0)
        inputs_layout.setSpacing(6)

        near_header = QHBoxLayout()
        self.lbl_near_title = QLabel("近看主体（高频细节）")
        self.lbl_near_title.setStyleSheet("font-weight: 600;")
        btn_load_near = QPushButton("加载近看图")
        btn_load_near.clicked.connect(self._on_load_near)
        near_header.addWidget(self.lbl_near_title)
        near_header.addStretch()
        near_header.addWidget(btn_load_near)
        inputs_layout.addLayout(near_header)

        self.canvas_near = PointSelectCanvas("请加载近看主体图像 I1")
        self.canvas_near.points_changed.connect(self._on_points_updated)
        inputs_layout.addWidget(self.canvas_near, stretch=1)

        far_header = QHBoxLayout()
        self.lbl_far_title = QLabel("远看主体（低频轮廓）")
        self.lbl_far_title.setStyleSheet("font-weight: 600;")
        btn_load_far = QPushButton("加载远看图")
        btn_load_far.clicked.connect(self._on_load_far)
        far_header.addWidget(self.lbl_far_title)
        far_header.addStretch()
        far_header.addWidget(btn_load_far)
        inputs_layout.addLayout(far_header)

        self.canvas_far = PointSelectCanvas("请加载远看主体图像 I2")
        self.canvas_far.points_changed.connect(self._on_points_updated)
        inputs_layout.addWidget(self.canvas_far, stretch=1)

        upper_splitter.addWidget(inputs_container)

        # Middle: results
        center_container = QWidget()
        center_layout = QVBoxLayout(center_container)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(6)

        preview_bar = QHBoxLayout()
        lbl_main = QLabel("主视图与局部掩膜编辑：")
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

        lbl_zoom = QLabel("动态距离缩放:")
        self.slider_distance = QSlider(Qt.Orientation.Horizontal)
        self.slider_distance.setRange(6, 100)
        self.slider_distance.setValue(100)
        self.slider_distance.setFixedWidth(130)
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
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(390)
        scroll.setMaximumWidth(480)

        ctrl_container = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_container)
        ctrl_layout.setContentsMargins(8, 8, 8, 8)
        ctrl_layout.setSpacing(10)

        ctrl_layout.addWidget(self._build_io_and_align_group())
        ctrl_layout.addWidget(self._build_filter_and_color_group())
        ctrl_layout.addWidget(self._build_visibility_sliders_group())
        ctrl_layout.addWidget(self._build_local_mask_group())
        ctrl_layout.addStretch()

        scroll.setWidget(ctrl_container)
        main_splitter.addWidget(scroll)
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

    def _build_io_and_align_group(self) -> QGroupBox:
        box = QGroupBox("图像管理与特征对齐")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        row_io = QGridLayout()
        btn_demo = QPushButton("加载默认示例图")
        btn_demo.clicked.connect(self._load_builtin_demo)
        btn_swap = QPushButton("交换近/远看图")
        btn_swap.clicked.connect(self._on_swap_images)
        btn_save_hybrid = QPushButton("保存混合图像")
        btn_save_hybrid.clicked.connect(self._on_save_hybrid)
        btn_save_pyr = QPushButton("保存金字塔预览")
        btn_save_pyr.clicked.connect(self._on_save_pyramid)

        row_io.addWidget(btn_demo, 0, 0)
        row_io.addWidget(btn_swap, 0, 1)
        row_io.addWidget(btn_save_hybrid, 1, 0)
        row_io.addWidget(btn_save_pyr, 1, 1)
        layout.addLayout(row_io)

        self.chk_manual_pick = QCheckBox("手动选点（在左图 I1 与 I2 依次点击，右键撤销）")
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

    # Load data
    def _load_builtin_demo(self) -> None:
        near, far, msg = load_default_pair()
        self.raw_near_img = near
        self.far_img = far
        self._reset_to_basic_alignment(clear_mask=True)
        self.statusBar().showMessage(msg)

    def _default_dialog_dir(self) -> str:
        return str(SOURCE_DIR) if SOURCE_DIR.is_dir() else ""

    def _on_load_near(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择近看主体图像（高频细节）",
            self._default_dialog_dir(),
            "图像文件 (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not path:
            return
        try:
            self.raw_near_img = load_image_rgb(path)
            if self.far_img is None:
                self.far_img = self.raw_near_img.copy()
                self.canvas_far.set_image(self.far_img)
            self._reset_to_basic_alignment(clear_mask=False)
            self.statusBar().showMessage(f"已加载近看图像：{path}")
        except Exception as exc:
            QMessageBox.critical(self, "读取图像失败", str(exc))

    def _on_load_far(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择远看主体图像（低频轮廓）",
            self._default_dialog_dir(),
            "图像文件 (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not path:
            return
        try:
            self.far_img = load_image_rgb(path)
            if self.raw_near_img is None:
                self.raw_near_img = self.far_img.copy()
            self.canvas_far.clear_points()
            self.canvas_far.set_image(self.far_img)
            self._reset_to_basic_alignment(clear_mask=True)
            self.statusBar().showMessage(f"已加载远看图像：{path}")
        except Exception as exc:
            QMessageBox.critical(self, "读取图像失败", str(exc))

    def _on_swap_images(self) -> None:
        if self.raw_near_img is None or self.far_img is None:
            return
        self.raw_near_img, self.far_img = self.far_img, self.raw_near_img
        self.canvas_far.set_image(self.far_img)
        self._reset_to_basic_alignment(clear_mask=True)
        self.statusBar().showMessage("已交换近看主体与远看主体。")

    def _reset_to_basic_alignment(self, clear_mask: bool = False) -> None:
        if self.raw_near_img is None or self.far_img is None:
            return
        th, tw = self.far_img.shape[:2]
        self.aligned_near_img = match_canvas_size(self.raw_near_img, (th, tw))
        self.canvas_near.clear_points()
        self.canvas_far.clear_points()
        self.canvas_far.set_image(self.far_img)
        self._refresh_near_canvas_source()
        self.mask_manager.resize_or_reset(th, tw, keep_content=not clear_mask)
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
        self._schedule_recompute()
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
        self._schedule_recompute()
        if res.success:
            self.statusBar().showMessage(res.message)
        else:
            QMessageBox.information(self, "自动特征对齐", res.message)

    def _on_reset_alignment(self) -> None:
        self.chk_manual_pick.setChecked(False)
        self._reset_to_basic_alignment(clear_mask=False)
        self.statusBar().showMessage("已重置为基础居中尺寸对齐。")

    # Filter, color and display parameters
    def _set_param_and_schedule(self, attr: str, value: float) -> None:
        setattr(self.params, attr, value)
        self._schedule_recompute()

    def _on_filter_or_color_changed(self) -> None:
        self.params.filter_domain = self.combo_filter.currentData()
        self.params.color_strategy = self.combo_color.currentData()
        self.params.overflow_mode = self.combo_overflow.currentData()

        has_high_color = self.params.color_strategy in (
            ColorStrategy.BOTH_COLOR,
            ColorStrategy.LOW_GRAY_HIGH_COLOR,
        )
        self.slider_high_sat.setEnabled(has_high_color)
        self._schedule_recompute()

    def _on_high_sat_changed(self, val: int) -> None:
        self.params.high_saturation = val / 100.0
        self._schedule_recompute()

    def _on_view_mode_changed(self) -> None:
        self.preview_channel = self.combo_view_mode.currentData()
        self._refresh_main_canvas_only()

    def _on_distance_slider_changed(self, val: int) -> None:
        self.distance_scale = val / 100.0
        tag = "近看" if val >= 65 else ("中距" if val >= 28 else "远看")
        self.lbl_distance_val.setText(f"{val}% ({tag})")
        self._refresh_main_canvas_only()

    # 局部保护掩膜交互
    def _on_mask_tool_changed(self) -> None:
        mode = self.combo_mask_tool.currentData()
        self.canvas_main.set_tool_mode(mode)
        if mode != "none":
            self.statusBar().showMessage("局部保护编辑：在主预览图上按住左键涂抹 / 框选保护区域，按住右键擦除。")

    def _on_mask_mode_changed(self) -> None:
        self.params.mask_mode = self.combo_mask_mode.currentData()
        self._schedule_recompute()

    def _on_feather_changed(self, val: int) -> None:
        self.feather_sigma = float(val)
        self._schedule_recompute()

    def _on_mask_stroke(self, pt1: tuple, pt2: tuple, is_erase: bool) -> None:
        self.mask_manager.paint_stroke(
            pt1,
            pt2,
            radius=self.slider_brush.value(),
            erase=is_erase,
        )
        self._schedule_recompute()

    def _on_mask_shape(self, pt1: tuple, pt2: tuple, shape: str, is_erase: bool) -> None:
        self.mask_manager.apply_roi_shape(pt1, pt2, shape=shape, erase=is_erase)
        self._schedule_recompute()

    def _on_auto_edge_mask(self) -> None:
        if self.aligned_near_img is None:
            return
        self.mask_manager.generate_from_edges(self.aligned_near_img)
        self._schedule_recompute()
        self.statusBar().showMessage("已根据近看图的梯度边缘结构生成局部保护权重掩膜。")

    def _on_auto_saliency_mask(self) -> None:
        if self.aligned_near_img is None:
            return
        self.mask_manager.generate_from_saliency(self.aligned_near_img)
        self._schedule_recompute()
        self.statusBar().showMessage("已根据近看图的频域谱残差显著性生成局部保护权重掩膜。")

    def _on_invert_mask(self) -> None:
        self.mask_manager.invert()
        self._schedule_recompute()
        self.statusBar().showMessage("已反转局部权重掩膜。")

    def _on_clear_mask(self) -> None:
        self.mask_manager.clear()
        self._schedule_recompute()
        self.statusBar().showMessage("已清空局部保护掩膜。")

    # Main conbination calculation & multi-scale pyramid refresh
    def _schedule_recompute(self) -> None:
        if not self._update_timer.isActive():
            self._update_timer.start()

    def _recompute_all(self) -> None:
        if self.aligned_near_img is None or self.far_img is None:
            return

        feathered = self.mask_manager.get_feathered_mask(self.feather_sigma)
        self.last_output = synthesize_hybrid_image(
            self.aligned_near_img,
            self.far_img,
            self.params,
            feathered_mask=feathered,
        )
        self.canvas_main.update_mask_overlay(feathered if self.preview_channel != "mask" else None)

        self.last_pyramid_rgb = render_pyramid_canvas(self.last_output.hybrid_uint8, levels=5)
        self.pyramid_widget.set_pyramid_canvas(self.last_pyramid_rgb)
        self._refresh_main_canvas_only()

    def _refresh_main_canvas_only(self) -> None:
        if self.last_output is None:
            return

        feathered = self.mask_manager.get_feathered_mask(self.feather_sigma)
        if self.preview_channel == "high":
            base_img = self.last_output.high_vis_uint8
            self.canvas_main.update_mask_overlay(feathered)
        elif self.preview_channel == "low":
            base_img = self.last_output.low_vis_uint8
            self.canvas_main.update_mask_overlay(feathered)
        elif self.preview_channel == "mask":
            m_u8 = np.clip(np.round(feathered * 255.0), 0, 255).astype(np.uint8)
            base_img = cv2.cvtColor(m_u8, cv2.COLOR_GRAY2RGB)
            self.canvas_main.update_mask_overlay(None)
        else:
            base_img = self.last_output.hybrid_uint8
            self.canvas_main.update_mask_overlay(feathered)

        scaled_img = resize_for_distance_preview(base_img, self.distance_scale)
        self.canvas_main.set_display_scale(self.distance_scale)
        self.canvas_main.set_image(scaled_img)

    # Save results
    def _on_save_hybrid(self) -> None:
        if self.last_output is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存双尺度混合图像",
            "hybrid_result.png",
            "PNG 图像 (*.png);;JPEG 图像 (*.jpg)",
        )
        if not path:
            return
        try:
            save_image_rgb(path, self.last_output.hybrid_uint8)
            self.statusBar().showMessage(f"混合图像已保存至：{path}")
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))

    def _on_save_pyramid(self) -> None:
        if self.last_pyramid_rgb is None:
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
