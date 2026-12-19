"""Regression tests for the typography module and the creative examples."""

import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from fusion import (
    ColorStrategy,
    FusionParams,
    synthesize_hybrid_image,
    synthesize_triple_hybrid_image,
)
from gui import DEMO_TEXT, HybridImageWindow
from io_utils import SOURCE_DIR, load_default_pair, load_image_rgb
from typography import TextStyle, render_text_image, render_typographic_portrait


class TextRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_render_multilingual_odd_width(self):
        image = render_text_image("混合图像\nHybrid Image", 365, 240)
        self.assertEqual(image.shape, (240, 365, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(image.flags.c_contiguous)
        self.assertGreater(image.max(), 0)
        # Margins stay empty (no ink on the outer border columns).
        self.assertFalse(image[:, [0, -1]].any())

    def test_render_manual_font_size(self):
        small = render_text_image("图形学", 400, 400, TextStyle(font_size=48))
        large = render_text_image("图形学", 400, 400, TextStyle(font_size=200))
        self.assertGreater(int(large.sum()), int(small.sum()))
        self.assertGreater(int((large > 0).sum()), int((small > 0).sum()))


class TypographicPortraitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_preserves_local_luminance_structure(self):
        # Left half dark, right half bright: the far view must keep that split.
        target = np.zeros((120, 160, 3), dtype=np.uint8)
        target[:, 80:] = 255
        portrait = render_typographic_portrait(target, "AB 测试文本", 24, 0.5, long_edge=320)
        self.assertEqual(portrait.dtype, np.uint8)
        self.assertEqual(portrait.shape[2], 3)

        small = cv2.resize(cv2.cvtColor(portrait, cv2.COLOR_RGB2GRAY), (32, 24), interpolation=cv2.INTER_AREA)
        left = float(small[:, :16].mean())
        right = float(small[:, 16:].mean())
        self.assertLess(left + 30, right, "dark side must stay darker than bright side")

    def test_text_strokes_add_high_frequency_detail(self):
        target = np.full((100, 140, 3), 128, dtype=np.uint8)
        portrait = render_typographic_portrait(target, "E = mc² 质量与能量", 24, 0.5, long_edge=280)
        gray = cv2.cvtColor(portrait, cv2.COLOR_RGB2GRAY)
        self.assertGreater(float(gray.std()), 20.0, "glyph strokes must create local contrast")

    def test_portrait_matches_einstein_far_view(self):
        einstein, _, _ = load_default_pair()
        portrait = render_typographic_portrait(
            einstein, "E = mc² 质量与能量可以相互转化", 30, 0.55, long_edge=720
        )
        target = cv2.resize(cv2.cvtColor(einstein, cv2.COLOR_RGB2GRAY), (48, 48)).astype(np.float32)
        far = cv2.resize(cv2.cvtColor(portrait, cv2.COLOR_RGB2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        corr = float(np.corrcoef(target.ravel(), far.ravel())[0, 1])
        self.assertGreater(corr, 0.85)


class CreativeExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_default_two_and_three_image_demos_unchanged(self):
        einstein, marilyn, _ = load_default_pair()
        classic = synthesize_hybrid_image(einstein, marilyn, FusionParams()).hybrid_uint8

        window = HybridImageWindow()
        self.addCleanup(window.close)
        window._recompute_all()
        self.assertFalse(window.triple_mode)
        self.assertEqual(window.texts["near"], "")
        self.assertIsNone(window.last_output.mid_vis_uint8)
        np.testing.assert_array_equal(window.last_output.hybrid_uint8, classic)

        # Switching to untouched 3-image tab loads the 3-image default preset,
        # and switching back to 2-image tab restores Einstein as the near image.
        window.btn_triple.click()
        window._recompute_all()
        self.assertTrue(window.triple_mode)
        self.assertEqual(window.texts["near"], DEMO_TEXT)
        self.assertIsNotNone(window.last_output.mid_vis_uint8)

        window.btn_dual.click()
        window._recompute_all()
        self.assertFalse(window.triple_mode)
        self.assertEqual(window.texts["near"], "")
        np.testing.assert_array_equal(window.last_output.hybrid_uint8, classic)

    def test_example_dropdown_loads_all_examples(self):
        from examples import EXAMPLES

        self.assertEqual([e[2] for e in EXAMPLES], ["classic2", "portrait", "classic3"])

        window = HybridImageWindow()
        self.addCleanup(window.close)

        window._load_example("classic2")
        window._recompute_all()
        self.assertFalse(window.triple_mode)
        self.assertEqual(window.texts, {"near": "", "mid": "", "far": ""})
        self.assertIsNone(window.last_output.mid_vis_uint8)
        self.assertEqual(window.combo_examples.currentData(), "classic2")

        window._load_example("classic3")
        window._recompute_all()
        self.assertTrue(window.triple_mode)
        self.assertEqual(window.texts["near"], DEMO_TEXT)
        self.assertIsNotNone(window.last_output.mid_vis_uint8)

        window._load_example("portrait")
        window._recompute_all()
        self.assertTrue(window.portrait_mode)
        self.assertFalse(window.triple_mode)
        self.assertTrue(window.btn_dual.isChecked())
        self.assertTrue(window.btn_save.isEnabled())
        self.assertIsNotNone(window.portrait_result)
        self.assertTrue(window.group_examples.isEnabled())
        self.assertEqual(window.combo_examples.currentData(), "portrait")

        # The dropdown must stay usable inside portrait mode to switch back out.
        window._load_example("classic2")
        window._recompute_all()
        self.assertFalse(window.portrait_mode)
        self.assertFalse(window.triple_mode)


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = HybridImageWindow()
        self.addCleanup(self.w.close)

    def choose(self, key):
        combo = self.w.combo_examples
        index = combo.findData(key)
        combo.setCurrentIndex(index)
        combo.activated.emit(index)

    def photo(self, band, name="einstein.png"):
        with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(SOURCE_DIR / name), '')):
            self.w._load_photo(band)

    def text(self, band, value):
        with patch.object(QInputDialog, 'getMultiLineText', return_value=(value, True)):
            self.w._on_input_text(band)

    def test_new_and_missing_middle(self):
        w = self.w
        w.btn_triple.click()
        w.slider_alpha.setValue(126)
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Discard):
            w.btn_new.click()
        self.assertTrue(w.triple_mode)
        self.assertIsNone(w.last_output)
        self.assertIsNone(w.last_pyramid_rgb)
        self.assertFalse(w._update_timer.isActive())
        self.assertFalse(w.btn_save.isEnabled())
        self.assertFalse(w.group_mask.isEnabled())
        self.text('near', '图形学')
        self.assertIsNone(w.far_img)
        self.photo('far', 'marilyn.png')
        self.assertEqual(w._missing_sources(), ['中景'])
        self.assertFalse(w._flush_result())
        self.assertEqual(w.raw_near_img.shape, w.far_img.shape)
        w.btn_dual.click()
        self.assertTrue(w._flush_result())
        w.btn_triple.click()
        self.assertIsNone(w.last_output)
        self.photo('mid')
        self.assertTrue(w._flush_result())
        self.assertIsNotNone(w.last_output.mid_vis_uint8)

    def test_middle_first_and_all_text(self):
        w = self.w
        w.btn_triple.click()
        w.btn_new.click()
        self.text('mid', '中间')
        self.text('far', '远')
        self.assertIsNone(w.raw_near_img)
        self.text('near', '近')
        w._flush_result()
        self.assertEqual(w.last_output.hybrid_uint8.shape, (960, 1440, 3))
        self.assertTrue(w.slider_alpha_mid.isEnabled())
        mid = w.aligned_mid_img
        w.btn_dual.click()
        w.btn_triple.click()
        self.assertIs(w.aligned_mid_img, mid)

    def test_cancel_and_reload(self):
        w = self.w
        self.text('near', '保留文字')
        w._flush_result()
        result = w.last_output
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Cancel):
            self.choose('classic3')
            w.btn_new.click()
        self.assertFalse(w.triple_mode)
        self.assertEqual(w.combo_examples.currentIndex(), 0)
        self.assertIs(w.last_output, result)
        self.assertEqual(w.texts['near'], '保留文字')
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Discard):
            self.choose('classic2')
        w.slider_distance.setValue(37)
        self.choose('classic2')
        self.assertEqual(w.slider_distance.value(), 100)

    def test_portrait_draft_and_export(self):
        w = self.w
        self.choose('classic2')
        self.text('near', '独立草稿')
        w.btn_portrait.click()
        self.assertFalse(w.btn_save.isEnabled())
        w.body_editor.setPlainText('E = mc²\n图形学与能量')
        self.photo('portrait')
        self.assertTrue(w._flush_result())
        original = w.last_output.hybrid_uint8
        w.combo_view_mode.setCurrentIndex(w.combo_view_mode.findData('high'))
        self.assertFalse(np.array_equal(w.last_output.high_vis_uint8, original))
        self.assertFalse(np.array_equal(w.last_output.low_vis_uint8, original))
        w.slider_distance.setValue(28)
        self.assertIs(w.last_output.hybrid_uint8, original)
        w.slider_portrait_font.setValue(26)
        w.slider_portrait_contrast.setValue(74)
        w.body_editor.setPlainText('New words for export')
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / 'portrait.png')
            with patch.object(QFileDialog, 'getSaveFileName', return_value=(path, '')):
                w.btn_save.click()
            saved = load_image_rgb(path, max_dim=0)
            np.testing.assert_array_equal(saved, w.last_output.hybrid_uint8)
            self.assertFalse(np.array_equal(original, saved))
        w.btn_mix.click()
        self.assertEqual(w.texts['near'], '独立草稿')
        w.btn_portrait.click()
        self.assertEqual(w.body_editor.toPlainText(), 'New words for export')
        w.btn_new.click()
        self.assertIsNone(w.portrait_photo)
        self.assertEqual(w.portrait_text, '')
        self.assertIsNone(w.last_output)
        self.assertFalse(w.btn_pyramid.isEnabled())

    def test_cli_dual(self):
        w = HybridImageWindow(near_path=str(SOURCE_DIR / 'einstein.png'))
        self.addCleanup(w.close)
        self.assertTrue(w.btn_dual.isChecked() and w.btn_mix.isChecked())
        self.assertTrue(w._flush_result())
        self.assertIsNone(w.last_output.mid_vis_uint8)


if __name__ == "__main__":
    unittest.main()
