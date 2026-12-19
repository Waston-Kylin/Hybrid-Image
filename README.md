# Hybrid Image — Dual-Scale Image Synthesis

An interactive desktop application for creating **Hybrid Images** that change interpretation with viewing distance. The classic two-image mode combines the high-frequency details of a near-view image ($I_1$) with the low-frequency structure of a far-view image ($I_2$):

$$I_{\text{hybrid}} = \alpha H_1 + \beta L_2$$

The three-band mode adds a mid-view image ($I_{\text{mid}}$) whose band-pass structure appears at intermediate viewing distances, and the typographic portrait mode turns typed text into near-view detail over a blurred target photo. Any of the source bands can also be supplied as typed text. The system additionally supports manual/automatic feature alignment, spatial and frequency-domain filtering, color retention strategies, local ROI mask protection, built-in examples, and real-time Gaussian pyramid multi-scale previews.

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

By default, the program opens in two-image mode (`双图`) with the classic preset: `source/einstein.png` as the near-view image ($I_1$) and `source/marilyn.png` as the far-view image ($I_2$). Switch to **三图** or use the **加载示例** selector to explore the three-band preset (`HYBRID IMAGE` / Einstein / Marilyn) or the typographic portrait.

You can also preload custom images from the command line:

```bash
python main.py --near path/to/near_image.png --far path/to/far_image.png
```

Command-line inputs start the classic two-image workflow; an omitted input falls back to the corresponding built-in image.

### Workspace & Built-in Examples

- **Workspace Bar (`双图` / `三图` / `新建`)**: Switches between two-image and three-band mixing; **新建** clears the current creation area while keeping the selected mode. The mixing and typographic-portrait workspaces keep separate drafts, and replacing unsaved work asks for confirmation.
- **Mode Toggle (`普通混合` / `文字像素画`)**: Shown while **三图** is not selected; switches between the image-mixing workspace and the readable typographic-portrait editor. **文字像素画** opens the portrait editor for that draft, and **普通混合** returns to two-image mixing.
- **Example Selector (`加载示例`)**: Provides grouped ready-made presets:
  - **2图模式 — 经典：爱因斯坦 × 梦露**: the startup preset, loading the classic two-image pair (`source/einstein.png` as high-frequency near view, `source/marilyn.png` as low-frequency far view).
  - **2图模式 — 公式肖像：文字构成爱因斯坦**: opens **文字像素画** with the `E = mc²` paragraph and Einstein as the target photo, using 22 px text and 59% contrast. The pre-generated result is `examples/einstein_typography.png`.
  - **3图模式 — 默认：文字 / 爱因斯坦 / 梦露**: the default three-band preset, using near-view text `HYBRID IMAGE`, mid-view Einstein, and far-view Marilyn with $\sigma_1=4.0$, $\sigma_2=6.0$, $\alpha=1.00$, $\alpha_{\text{mid}}=1.15$, and $\beta=1.0$.
- **Static Output**: Every example and user composition produces one static hybrid image. The distance slider and mouse wheel only resample that image; they never swap sources, wording, or blending weights.
- **Regenerating the Example**: Run `python generate_examples.py` to rebuild `examples/einstein_typography.png` with the same builder the GUI uses, so the exported file matches the in-app portrait.

### Quick Workflow

1. **Choose a Mode & Load Sources**: Pick **双图** or **三图** and **普通混合** or **文字像素画**. In mixing mode, load or type each source: **加载近看图** / **加载中景图** (three-band only) / **加载远看图**, or **打字输入** to render multiline text into that band. Use **加载示例** for a preset or **新建** to start from scratch.
2. **Align Features**: If key structures (such as eyes or facial contours) are misaligned, align $I_1$ to $I_2$ using either manual point selection or automatic `SIFT` / `ORB` feature matching. In three-band mode, **自动对齐** aligns the mid-view image to the far-view reference. **交换近/远看图** swaps the near and far sources.
3. **Tune Frequency & Blending**: Adjust the filter type, color strategy, cutoff scales ($\sigma_1, \sigma_2$), and blending weights ($\alpha, \alpha_{\text{mid}}, \beta$) in real time. In **文字像素画**, adjust **文字字号** and **文字对比度** instead.
4. **Protect Local Regions (Optional)**: Paint, box-select, or auto-generate a spatial mask $M(x, y) \in [0, 1]$ on the main canvas to suppress ghosting or preserve critical local details.
5. **Preview & Export**: Inspect the final image and individual frequency components with the **预览** selector, check the bottom **Gaussian Pyramid** (`1x` to `1/16`), or drag the **Dynamic Distance Zoom** slider / scroll the mouse wheel over the main canvas to simulate viewing from afar. **原始像素** opens the full-resolution result; **保存成品** and **保存金字塔** export the PNG/JPEG files.

## Hybrid Modes & Principles

### 1. Three-Band Hybrid Mode (`三图模式`)

The three-band mode extends the two-image blend with a mid-view source $I_{\text{mid}}$. The two cutoff sliders act as band boundaries and are order-insensitive:

$$s_{\text{small}} = \min(\sigma_1, \sigma_2), \qquad s_{\text{large}} = \max(\sigma_1, \sigma_2)$$

The three frequency components are extracted with the selected filter type (`空间域高斯滤波` or an FFT filter):

$$H_1 = I_{\text{near}} - G_{s_{\text{small}}} * I_{\text{near}}$$
$$B_{\text{mid}} = G_{s_{\text{small}}} * I_{\text{mid}} - G_{s_{\text{large}}} * I_{\text{mid}}$$
$$L_{\text{far}} = G_{s_{\text{large}}} * I_{\text{far}}$$

and combined as:

$$I_{\text{hybrid}} = \alpha H_1 + \alpha_{\text{mid}} B_{\text{mid}} + \beta L_{\text{far}}$$

- $H_1$ is the near-view high-pass detail, $B_{\text{mid}}$ is the band-pass structure of the mid-view image (the difference between two low-pass blurs), and $L_{\text{far}}$ is the low-pass far-view base.
- At close range, high-frequency details dominate; at intermediate distances they fade first and the mid-frequency band becomes prominent; from further away only the far-view silhouette remains.
- The near-view source uses the high-frequency color role, while both the mid-view and far-view sources use the low-frequency color role (for example, under **低频彩色 + 高频灰度**, the near view is grayscale and both mid and far views keep their color).
- In **预览**, a **中景中频分量** entry appears when a mid-view source is available so $B_{\text{mid}}$ can be inspected separately.
- Local ROI protection keeps the mid-frequency term unchanged in the first two protection modes; in **局部平滑还原近看原图** the whole result blends smoothly toward the original near-view image.

### 2. Typed Text as a Source Band (`打字输入`)

Each of the near, mid, and far source headers has a **打字输入** button that opens a multiline text dialog. Text is rasterized by Qt into a same-size RGB image and then enters exactly the same alignment and frequency-separation pipeline as a photo:

- **Near-view text** is treated as the high-frequency detail source ($H_1$ in both two-image and three-band modes).
- **Mid-view text** becomes the band-pass source ($B_{\text{mid}}$) in three-band mode.
- **Far-view text** becomes the low-frequency base ($L_2$ / $L_{\text{far}}$).

The text renderer auto-fits the content to the canvas, uses white bold text on a black background by default, and supports CJK, Latin, and mathematical characters (such as `E = mc²`) through the system font fallback. When the far-view canvas changes, typed near/mid text is re-rendered for the new canvas rather than cropped. Because rasterized text is simply another source image, its blending theory is the same as photo sources and requires no separate formula.

### 3. Typographic Portrait (`文字像素画`)

The **文字像素画** workspace uses a different, readability-oriented synthesis. Instead of blending three arbitrary source bands, it paints a paragraph of text as high-frequency glyph detail over the low-frequency structure of a target photo:

- The paragraph is typeset in reading order and repeated to fill the canvas, with word/CJK wrapping, justification, and adjustable **文字字号** (`14 – 64 px`) and **文字对比度** (`20% – 95%`).
- Let $T$ be the grayscale typeset glyph mask and $s$ the text pixel size. The photo base and text detail are extracted as:

$$L_{\text{photo}} = G_{\sigma_{\text{low}}} * I_{\text{photo}}, \qquad \sigma_{\text{low}} = \min(0.32\,s,\ \text{long\_edge}/120)$$
$$D_{\text{text}} = T - G_{\sigma_{\text{text}}} * T, \qquad \sigma_{\text{text}} = \max(1,\ 0.16\,s)$$

- The final grayscale image is obtained by:

$$I = \operatorname{clip}\!\left(0.16 + 0.58\,L_{\text{photo}} + k\,(1 - 0.34\,L_{\text{photo}})\,D_{\text{text}},\ 0,\ 1\right)$$

where $k$ is the **文字对比度** setting. The base term keeps the photo's large-scale luminance inside a readable dynamic range, while the high-pass glyph term supplies sharp text strokes. The $(1 - 0.34\,L_{\text{photo}})$ factor leaves headroom for the signed glyph term over bright photo regions, preventing glyph strokes from clipping into solid white. The output is replicated to RGB for saving. At close range the text is readable; when downsampled or viewed from afar, the glyph detail averages out and the target photo's low-frequency structure emerges.

## Adjustable Parameters & Controls

### 1. View & Multi-Scale Preview Controls
- **View Mode (`预览`)**: Switches the main canvas among the final hybrid image (`I_hybrid`), extracted high-frequency component (`H1`), mid-frequency component (`中景中频分量`, three-band mode only), extracted low-frequency component (`L2`), and the feathered spatial weight mask (`M(x, y)`). In **文字像素画**, the high/low entries show the glyph detail and photo base; the mask entry is hidden.
- **Dynamic Distance Zoom (`动态距离缩放`, `6% – 100%`)**: Physically downsamples and scales the main preview image to simulate stepping away from the screen. The slider is mirrored by the mouse wheel over the main canvas (4% per step) and never modifies the underlying static result.
- **Gaussian Pyramid Preview (`1x`, `1/2`, `1/4`, `1/8`, `1/16`)**: Displays five octave scales side by side so both near-view details (`1x`) and far-view silhouettes (`1/8`, `1/16`) can be verified simultaneously.

### 2. Image Alignment Controls
- **Manual Point Selection Mode (`手动选点模式`)**: Left-click corresponding landmarks on $I_1$ and $I_2$ (right-click to undo the last point), then click **执行手动选点对齐**. Supports 2-point similarity transform, 3-point affine transform, and $\ge 4$-point affine or homography estimation.
- **Feature Detector (`SIFT` / `ORB`)**: Selects the keypoint detector/descriptor used for automatic feature matching.
- **Transform Model (`Affine` / `Similarity` / `Homography`)**: Chooses the geometric transformation model estimated via RANSAC (or manual point fitting).
- **Mid-View Auto Alignment (`自动对齐`, three-band mode)**: Aligns the mid-view image to the far-view reference with the selected detector and transform model.

### 3. Filter Design & Color Strategy
- **Filter Type (`滤波器类型`)**:
  - *Spatial Gaussian (`空间域高斯滤波`)*: Computes $L = G_\sigma * I$ and $H_1 = I_1 - G_{\sigma_1} * I_1$ in the spatial domain.
  - *Freq FFT Gaussian / Butterworth / Ideal (`频域 FFT 高斯 / 巴特沃斯 / 理想滤波`)*: Applies 2D FFT low-pass and high-pass transfer functions in the frequency domain with reflection padding to minimize boundary ringing. In three-band mode the same selected filter computes $H_1$, $B_{\text{mid}}$, and $L_{\text{far}}$.
- **Color Retention Mode (`色彩保留模式`)**:
  - *Low-Freq Color + High-Freq Grayscale (Recommended)*: Preserves natural color from the far-view (and mid-view) image while preventing high-frequency chromatic noise from distracting near-view perception.
  - *Full Color*: Retains RGB color in both frequency bands.
  - *Low-Freq Grayscale + High-Freq Color*: Keeps color only in high-frequency details.
  - *Full Grayscale*: Synthesizes a pure grayscale hybrid image.
- **High-Frequency Color Saturation (`高频图色彩饱和度`, `0% – 100%`)**: Controls color saturation of $I_1$ when a color high-frequency mode is active.
- **Overflow Handling (`像素防溢出处理`)**:
  - *Clip `[0, 255]`*: Clamps out-of-range pixel intensities directly to maintain stable overall brightness during slider adjustments.
  - *Min-Max Normalize*: Linearly rescales output intensities to `[0, 1]` to prevent highlight/shadow clipping under extreme weights.

### 4. Visibility & Blending Sliders
- **High-Frequency Cutoff Scale $\sigma_1$ (`0.5 – 30.0`)**: In two-image mode, controls how much structure is retained in the near-view high-pass component $H_1$. Larger $\sigma_1$ keeps broader structural features from $I_1$; smaller $\sigma_1$ keeps only fine edges. In three-band mode, $\sigma_1$ and $\sigma_2$ act as the two band boundaries and are sorted with $\min$/$\max$, so their order does not matter.
- **Low-Frequency Cutoff Scale $\sigma_2$ (`1.0 – 45.0`)**: Controls the blur level of the far-view low-pass component $L_2$. Larger $\sigma_2$ produces a smoother, more abstract far-view silhouette; in three-band mode it forms the other band boundary.
- **High-Frequency Weight $\alpha$ (`0.00 – 3.00`)**: Scales the contrast and prominence of the near-view details.
- **Low-Frequency Weight $\beta$ (`0.00 – 2.50`)**: Scales the brightness and dominance of the far-view base image.
- **Mid-Frequency Weight $\alpha_{\text{mid}}$ (`0.00 – 3.00`)**: Scales the contrast and prominence of the band-pass mid-view structure $B_{\text{mid}}$; enabled in three-band mode once a mid-view source is loaded.
- **Portrait Controls (`文字像素画`)**: **文字字号** (`14 – 64 px`) sets the glyph pixel size (capped to half the canvas) for the portrait text layout, and **文字对比度** (`20% – 95%`) sets the glyph detail strength $k$ in the portrait formula.

### 5. Local ROI Protection (Spatial Mask $M(x, y) \in [0, 1]$)
- **Canvas Interaction Tool (`主画布交互`)**: Selects `View Only`, `Brush` (left-click paint, right-click erase), `Eraser`, `Rectangle ROI`, or `Ellipse ROI`.
- **Show Mask Overlay (`叠加显示半透明红色掩膜区域`)**: Toggles a translucent red overlay indicating active mask regions on the main canvas.
- **Local Protection Mode (`局部保护作用`)**:
  - *Boost Near Features & Suppress Far Interference*: Enhances $H_1$ and smoothly transitions $L_2$ toward $I_1$'s local base luminance inside masked areas to prevent ghosting or overexposure on key features (e.g., eyes, nose, text). In three-band mode, the mid-frequency term $B_{\text{mid}}$ is added unchanged.
  - *Suppress Near Texture & Protect Far Smoothness*: Attenuates high-frequency clutter from $I_1$ in background or smooth regions of $I_2$; the mid-frequency term is preserved unchanged.
  - *Preserve Original Near Image*: Smoothly blends the masked region back toward the original near-view image $I_1$ (in three-band mode, blends the complete hybrid result toward $I_1$).
- **Automatic Mask Generators**:
  - *Edge-Based (`基于边缘自动生成`)*: Generates $M(x, y)$ from Sobel gradient magnitudes and morphological smoothing of $I_1$.
  - *Saliency-Based (`基于显著性自动生成`)*: Computes a visual saliency map via frequency-domain Spectral Residual analysis.
  - *Invert / Clear (`反转掩膜` / `清空掩膜`)*: Inverts $M \leftarrow 1 - M$ or resets the mask to zero.
- **Brush Radius (`画笔半径`, `3 – 90 px`)**: Sets the stroke radius for manual painting and erasing.
- **Mask Feather Smoothness (`掩膜边缘羽化平滑度`, $\sigma \in [0, 45]$)**: Applies Gaussian feathering to $M(x, y)$ to ensure seamless transitions without hard boundary seams.
- **Mask Protection Strength (`局部掩膜保护强度`, `0% – 100%`)**: Controls how strongly the spatial mask modulates local blending.

## Documentation

- [main.py](main.py): Application entry point. Parses optional CLI arguments (`--near`, `--far`; these start the two-image workflow), initializes cross-platform taskbar/Dock identifiers, applies the application icon, and launches the maximized main window with the default two-image Einstein–Marilyn example.
- [gui.py](gui.py): Main PyQt6 window (`HybridImageWindow`). Organizes the layout, connects interactive sliders and buttons with debounced real-time updates, manages the dual/triple and mixing/typographic-portrait workspaces, typed-text source dialogs, grouped example presets, unsaved-change confirmation, alignment and mask callbacks, mouse-wheel distance zoom, and image import/export.
- [widgets.py](widgets.py): Custom PyQt6 interactive UI components, including `BaseImageCanvas` (scaled source preview with placeholder support), `PointSelectCanvas` (landmark picking with numbered markers), `MaskInteractiveCanvas` (brush/eraser strokes, rectangle/ellipse ROI selection, mask overlay, wheel-driven distance zoom, and distance zoom rendering), `PyramidStripWidget` (multi-scale pyramid viewer), and rounded icon rendering.
- [filters.py](filters.py): Spatial and frequency-domain filtering module. Implements spatial Gaussian blur as well as 2D FFT Gaussian, Butterworth, and Ideal low-pass/high-pass filters with independent cutoff parameters $\sigma_1$ and $\sigma_2$.
- [alignment.py](alignment.py): Image sizing and geometric registration module. Provides aspect-preserving canvas matching, manual landmark registration (similarity, affine, homography), and automatic `SIFT` / `ORB` + KNN ratio test + RANSAC alignment with reflection border padding.
- [fusion.py](fusion.py): Two-image and three-band synthesis and color processing module. Applies color retention strategies and saturation adjustments, combines $H_1$ and $L_2$ (plus $B_{\text{mid}}$ in three-band mode) with spatial ROI mask modulation, and handles pixel clipping or normalization.
- [typography.py](typography.py): Qt-based text rendering and typographic-portrait synthesis module. Provides `TextStyle`, `render_text_image` (auto-fit multiline text rendering with CJK and math support), and `portrait_bands` / `render_typographic_portrait` (readable low-pass photo plus high-pass glyph detail).
- [examples.py](examples.py): Built-in example registry (`EXAMPLES`) and builders (`build_einstein_portrait`, `generate_examples`) shared by the GUI example selector and the export script.
- [generate_examples.py](generate_examples.py): Standalone script that regenerates the example PNGs in `examples/` using the same builders as the GUI.
- [test_typography.py](test_typography.py): Regression tests for text rendering, typographic portraits, example loading, workspace switching, CLI dual mode, and export. Run all tests with `python -m unittest discover -v`.
- [mask.py](mask.py): Spatial weight mask manager (`LocalMaskManager`). Supports soft brush painting/erasing, rectangular and elliptical ROI shapes, Sobel edge-density mask generation, Spectral Residual saliency mask generation, and Gaussian boundary feathering.
- [pyramid.py](pyramid.py): Multi-scale preview module. Builds a 5-level Gaussian pyramid (`1x`, `1/2`, `1/4`, `1/8`, `1/16`), renders a labeled comparison canvas for live preview and export, and performs area-integrated downsampling for dynamic viewing-distance simulation.
- [io_utils.py](io_utils.py): Cross-platform file I/O utilities using relative paths (`pathlib.Path`). Supports Unicode/non-ASCII file paths via `numpy.fromfile` and `cv2.imdecode` / `cv2.imencode`, and loads default sample assets from `source/`.
- [source/](./source/): Default sample assets directory containing `einstein.png` (near-view input in the default two-image mode and mid-view input in the three-band preset), `marilyn.png` (far-view input), and `Einstein-Marilyn.png` (application icon).
- [examples/](./examples/): Pre-generated example outputs, including `einstein_typography.png` (the typographic-portrait preset).
