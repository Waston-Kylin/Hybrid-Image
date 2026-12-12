# Hybrid Image — Dual-Scale Image Synthesis

An interactive desktop application for creating **Hybrid Images** that change interpretation with viewing distance by combining the high-frequency details of a near-view image ($I_1$) with the low-frequency structure of a far-view image ($I_2$):

$$I_{\text{hybrid}} = \alpha H_1 + \beta L_2$$

The system supports manual/automatic feature alignment, spatial and frequency-domain filtering, color retention strategies, local ROI mask protection, and real-time Gaussian pyramid multi-scale previews.

## Dependencies

- [Python (>= 3.10)](https://www.python.org/)
- [NumPy](https://numpy.org/)
- [OpenCV](https://opencv.org/) (`opencv-python`)
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/)

Install the required packages via `pip`:

```bash
pip install numpy opencv-python PyQt6
```

## Usage

Run the application directly from the repository root:

```bash
python main.py
```

By default, the program loads `source/einstein.png` (near-view subject $I_1$) and `source/marilyn.png` (far-view subject $I_2$).

You can also preload custom images from the command line:

```bash
python main.py --near path/to/near_image.png --far path/to/far_image.png
```

### Quick Workflow

1. **Load Images**: Click **加载近看图** ($I_1$) and **加载远看图** ($I_2$), or click **加载默认示例图** to restore the built-in Einstein–Marilyn pair. Use **交换近/远看图** to swap the two inputs.
2. **Align Features**: If key structures (such as eyes or facial contours) are misaligned, align $I_1$ to $I_2$ using either manual point selection or automatic `SIFT` / `ORB` feature matching.
3. **Tune Frequency & Blending**: Adjust the filter type, color strategy, cutoff scales ($\sigma_1, \sigma_2$), and blending weights ($\alpha, \beta$) in real time.
4. **Protect Local Regions (Optional)**: Paint, box-select, or auto-generate a spatial mask $M(x, y) \in [0, 1]$ on the main canvas to suppress ghosting or preserve critical local details.
5. **Preview & Export**: Check the bottom **Gaussian Pyramid** (`1x` to `1/16`) or drag the **Dynamic Distance Zoom** slider to simulate viewing from afar, then save the hybrid image or pyramid strip.


## Adjustable Parameters & Controls

### 1. View & Multi-Scale Preview Controls
- **View Mode (`主视图与局部掩膜编辑`)**: Switches the main canvas among the final hybrid image (`I_hybrid`), extracted high-frequency component (`H1`), extracted low-frequency component (`L2`), and the feathered spatial weight mask (`M(x, y)`).
- **Dynamic Distance Zoom (`动态距离缩放`, `6% – 100%`)**: Physically downsamples and scales the main preview image to simulate stepping away from the screen.
- **Gaussian Pyramid Preview (`1x`, `1/2`, `1/4`, `1/8`, `1/16`)**: Displays five octave scales side by side so both near-view details (`1x`) and far-view silhouettes (`1/8`, `1/16`) can be verified simultaneously.

### 2. Image Alignment Controls
- **Manual Point Selection Mode (`手动选点模式`)**: Left-click corresponding landmarks on $I_1$ and $I_2$ (right-click to undo the last point), then click **执行手动选点对齐**. Supports 2-point similarity transform, 3-point affine transform, and $\ge 4$-point affine or homography estimation.
- **Feature Detector (`SIFT` / `ORB`)**: Selects the keypoint detector/descriptor used for automatic feature matching.
- **Transform Model (`Affine` / `Similarity` / `Homography`)**: Chooses the geometric transformation model estimated via RANSAC (or manual point fitting).

### 3. Filter Design & Color Strategy
- **Filter Type (`滤波器类型`)**:
  - *Spatial Gaussian*: Computes $L = G_\sigma * I$ and $H_1 = I_1 - G_{\sigma_1} * I_1$ in the spatial domain.
  - *Freq FFT Gaussian / Butterworth / Ideal*: Applies 2D FFT low-pass and high-pass transfer functions in the frequency domain with reflection padding to minimize boundary ringing.
- **Color Retention Mode (`色彩保留模式`)**:
  - *Low-Freq Color + High-Freq Grayscale (Recommended)*: Preserves natural color from the far-view image while preventing high-frequency chromatic noise from distracting near-view perception.
  - *Full Color*: Retains RGB color in both frequency bands.
  - *Low-Freq Grayscale + High-Freq Color*: Keeps color only in high-frequency details.
  - *Full Grayscale*: Synthesizes a pure grayscale hybrid image.
- **High-Frequency Color Saturation (`高频图色彩饱和度`, `0% – 100%`)**: Controls color saturation of $I_1$ when a color high-frequency mode is active.
- **Overflow Handling (`像素防溢出处理`)**:
  - *Clip `[0, 255]`*: Clamps out-of-range pixel intensities directly to maintain stable overall brightness during slider adjustments.
  - *Min-Max Normalize*: Linearly rescales output intensities to `[0, 1]` to prevent highlight/shadow clipping under extreme weights.

### 4. Visibility & Blending Sliders
- **High-Frequency Cutoff Scale $\sigma_1$ (`0.5 – 30.0`)**: Controls how much structure is retained in the near-view high-pass component $H_1$. Larger $\sigma_1$ keeps broader structural features from $I_1$; smaller $\sigma_1$ keeps only fine edges.
- **Low-Frequency Cutoff Scale $\sigma_2$ (`1.0 – 45.0`)**: Controls the blur level of the far-view low-pass component $L_2$. Larger $\sigma_2$ produces a smoother, more abstract far-view silhouette.
- **High-Frequency Weight $\alpha$ (`0.00 – 3.00`)**: Scales the contrast and prominence of the near-view details.
- **Low-Frequency Weight $\beta$ (`0.00 – 2.50`)**: Scales the brightness and dominance of the far-view base image.

### 5. Local ROI Protection (Spatial Mask $M(x, y) \in [0, 1]$)
- **Canvas Interaction Tool (`主画布交互`)**: Selects `View Only`, `Brush` (left-click paint, right-click erase), `Eraser`, `Rectangle ROI`, or `Ellipse ROI`.
- **Show Mask Overlay (`叠加显示半透明红色掩膜区域`)**: Toggles a translucent red overlay indicating active mask regions on the main canvas.
- **Local Protection Mode (`局部保护作用`)**:
  - *Boost Near Features & Suppress Far Interference*: Enhances $H_1$ and smoothly transitions $L_2$ toward $I_1$'s local base luminance inside masked areas to prevent ghosting or overexposure on key features (e.g., eyes, nose, text).
  - *Suppress Near Texture & Protect Far Smoothness*: Attenuates high-frequency clutter from $I_1$ in background or smooth regions of $I_2$.
  - *Preserve Original Near Image*: Smoothly blends the masked region back toward the original near-view image $I_1$.
- **Automatic Mask Generators**:
  - *Edge-Based (`基于边缘自动生成`)*: Generates $M(x, y)$ from Sobel gradient magnitudes and morphological smoothing of $I_1$.
  - *Saliency-Based (`基于显著性自动生成`)*: Computes a visual saliency map via frequency-domain Spectral Residual analysis.
  - *Invert / Clear (`反转掩膜` / `清空掩膜`)*: Inverts $M \leftarrow 1 - M$ or resets the mask to zero.
- **Brush Radius (`画笔半径`, `3 – 90 px`)**: Sets the stroke radius for manual painting and erasing.
- **Mask Feather Smoothness (`掩膜边缘羽化平滑度`, $\sigma \in [0, 45]$)**: Applies Gaussian feathering to $M(x, y)$ to ensure seamless transitions without hard boundary seams.
- **Mask Protection Strength (`局部掩膜保护强度`, `0% – 100%`)**: Controls how strongly the spatial mask modulates local blending.

## Documentation

- [main.py](main.py): Application entry point. Parses optional CLI arguments (`--near`, `--far`), initializes cross-platform taskbar/Dock identifiers, applies the application icon, and launches the maximized main window.
- [gui.py](gui.py): Main PyQt6 window (`HybridImageWindow`). Organizes the layout, connects interactive sliders and buttons with debounced real-time updates, coordinates alignment and mask callbacks, and handles image import/export.
- [widgets.py](widgets.py): Custom PyQt6 interactive UI components, including `PointSelectCanvas` (landmark picking with numbered markers), `MaskInteractiveCanvas` (brush/eraser strokes, rectangle/ellipse ROI selection, mask overlay, and distance zoom rendering), `PyramidStripWidget` (multi-scale pyramid viewer), and rounded icon rendering.
- [filters.py](filters.py): Spatial and frequency-domain filtering module. Implements spatial Gaussian blur as well as 2D FFT Gaussian, Butterworth, and Ideal low-pass/high-pass filters with independent cutoff parameters $\sigma_1$ and $\sigma_2$.
- [alignment.py](alignment.py): Image sizing and geometric registration module. Provides aspect-preserving canvas matching, manual landmark registration (similarity, affine, homography), and automatic `SIFT` / `ORB` + KNN ratio test + RANSAC alignment with reflection border padding.
- [fusion.py](fusion.py): Dual-scale synthesis and color processing module. Applies color retention strategies and saturation adjustments, combines $H_1$ and $L_2$ with spatial ROI mask modulation, and handles pixel clipping or normalization.
- [mask.py](mask.py): Spatial weight mask manager (`LocalMaskManager`). Supports soft brush painting/erasing, rectangular and elliptical ROI shapes, Sobel edge-density mask generation, Spectral Residual saliency mask generation, and Gaussian boundary feathering.
- [pyramid.py](pyramid.py): Multi-scale preview module. Builds a 5-level Gaussian pyramid (`1x`, `1/2`, `1/4`, `1/8`, `1/16`), renders a labeled comparison canvas for live preview and export, and performs area-integrated downsampling for dynamic viewing-distance simulation.
- [io_utils.py](io_utils.py): Cross-platform file I/O utilities using relative paths (`pathlib.Path`). Supports Unicode/non-ASCII file paths via `numpy.fromfile` and `cv2.imdecode` / `cv2.imencode`, and loads default sample assets from `source/`.
- [source/](./source/): Default sample assets directory containing `einstein.png` (near-view input), `marilyn.png` (far-view input), and `Einstein-Marilyn.png` (application icon).
