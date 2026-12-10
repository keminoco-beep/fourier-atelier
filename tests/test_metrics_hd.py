"""以独立整图公式对照高清分条测量；不需要外部图片或输出文件。"""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from atelier_fourier import metrics


def measure(ref, rgb, plan=None):
    doc = {'plan': {'working_size': [32, 24]} if plan is None else plan, 'strokes': []}
    return metrics.assess(ref, rgb, doc, 123)


def dense_ssim(x, y):
    def blocks(im):
        a = np.asarray(im.convert('L'), np.float64)
        a = np.pad(a, ((0, -a.shape[0] % 8), (0, -a.shape[1] % 8)), mode='edge')
        return a.reshape(a.shape[0] // 8, 8, a.shape[1] // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    x, y = blocks(x), blocks(y)
    mx, my = x.mean(1), y.mean(1)
    dx, dy = x - mx[:, None], y - my[:, None]
    scores = ((2 * mx * my + 6.5025) * (2 * (dx * dy).mean(1) + 58.5225)
              / ((mx * mx + my * my + 6.5025) * ((dx * dx + dy * dy).mean(1) + 58.5225)))
    return round(float(scores.mean()), 5)


def dense_gradient(rgb):
    luma = rgb.astype(np.float32) @ np.array([.2126, .7152, .0722], np.float32)
    xy = [np.gradient(luma, axis=i) if luma.shape[i] > 1 else np.zeros_like(luma) for i in (1, 0)]
    return np.hypot(*xy)


class MetricsHD(unittest.TestCase):
    def test_dense_agreement_with_resize_seams_and_degenerate_axes(self):
        rng = np.random.default_rng(310)
        for h, w in ((137, 83), (130, 1), (1, 8192), (1, 1)):
            with self.subTest(size=(w, h)):
                src = Image.fromarray(rng.integers(0, 256, (h + 2, w + 1, 3), dtype=np.uint8))
                ref = src.resize((w, h), Image.Resampling.LANCZOS)
                rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                expected = np.asarray(ref)
                delta = np.abs(expected.astype(float) - rgb)
                grad, other = dense_gradient(expected), dense_gradient(rgb)
                threshold = max(6., float(np.percentile(grad, 85)))
                self.assertAlmostEqual(metrics._edge_threshold(ref), threshold, places=5)
                edge, flat = grad >= threshold, grad < 2
                actual = measure(src, rgb)
                mse = (delta ** 2).mean()
                self.assertEqual(actual['rgb_mae'], round(float(delta.mean()), 3))
                self.assertEqual(actual['rgb_rmse'], round(math.sqrt(mse), 3))
                self.assertEqual(actual['psnr_db'], round(10 * math.log10(255**2 / mse), 3))
                for mask, key in ((edge, 'edge_rgb_mae'), (flat, 'flat_rgb_mae')):
                    self.assertEqual(actual[key], round(float(delta[mask].mean()), 3) if mask.any() else None)
                ratio = other[edge].sum(dtype=float) / grad[edge].sum(dtype=float) if edge.any() else None
                self.assertEqual(actual['edge_strength_ratio'], None if ratio is None else round(float(ratio), 4))
                self.assertEqual(actual['native_luma_ssim_block8'], dense_ssim(ref, Image.fromarray(rgb)))
                if max(w, h) <= 640:
                    self.assertEqual(actual['luma_ssim_block8'], actual['native_luma_ssim_block8'])

    def test_global_p85_ties_include_all_equal_gradients(self):
        # 整图为线性灰度坡，P85 正好命中重复梯度；改动只落在条带交界附近。
        gray = np.minimum(np.arange(141) * 8, 248).astype(np.uint8)
        data = np.repeat(np.tile(gray, (135, 1))[:, :, None], 3, axis=2)
        out = data.copy()
        out[63:66] = 220
        grad = dense_gradient(data)
        edges = grad >= max(6., float(np.percentile(grad, 85)))
        actual = measure(Image.fromarray(data), out)
        delta = np.abs(out.astype(float) - data)
        self.assertEqual(actual['edge_rgb_mae'], round(float(delta[edges].mean()), 3))

    def test_outer_5pct_union_corners_and_collapsed_bands(self):
        for h, w in ((101, 43), (257, 1), (1, 37), (1, 1)):
            with self.subTest(size=(w, h)):
                bx, by = math.ceil(w * .05), math.ceil(h * .05)
                yy, xx = np.ogrid[:h, :w]
                masks = {k: np.broadcast_to(v, (h, w)) for k, v in {
                    'top': yy < by, 'bottom': yy >= h - by, 'left': xx < bx, 'right': xx >= w - bx,
                }.items()}
                rgb = np.full((h, w, 3), 7, np.uint8)
                for i, mask in enumerate(masks.values(), 1):
                    rgb[mask] += 13 * i
                actual = measure(Image.new('RGB', (w, h)), rgb)
                union = np.logical_or.reduce(list(masks.values()))
                self.assertEqual(actual['border_band_px'], {'x': bx, 'y': by})
                self.assertEqual(actual['outer_5pct_rgb_mae'], round(float(rgb[union].mean()), 3))
                self.assertEqual(actual['side_5pct_rgb_mae'], {k: round(float(rgb[v].mean()), 3) for k, v in masks.items()})

    def test_native_texture_is_not_640_grid(self):
        # 同均值的单像素纹理在缩略图上接近一致，原生 SSIM 应明确区分。
        h, w = 131, 2048
        gray = (np.indices((h, w)).sum(0) % 2 * 255).astype(np.uint8)
        ref = Image.fromarray(gray).convert('RGB')
        out = np.full((h, w, 3), 128, np.uint8)
        result = measure(ref, out)
        small = (640, round(h * 640 / w))
        expected = dense_ssim(ref.resize(small, Image.Resampling.LANCZOS),
                              Image.fromarray(out).resize(small, Image.Resampling.LANCZOS))
        self.assertEqual(result['ssim_evaluation_long_side'], 640)
        self.assertEqual(result['luma_ssim_block8'], expected)
        self.assertGreater(expected, .99)
        self.assertLess(result['native_luma_ssim_block8'], .01)

    def test_exact_flat_8192_strip_and_metadata_report(self):
        im = Image.new('RGB', (8192, 73), (42, 7, 190))
        doc = {'plan': {'working_size': [80, 1], 'detail_size': [320, 3], 'stages': ['铺底', '刻画']},
               'strokes': [{'p': 1, 'b': 'flat', 'dt': 25}]}
        with patch.object(metrics, '_gradient', wraps=metrics._gradient) as gradient:
            result = metrics.assess(im, np.asarray(im), doc, 123)
            self.assertLessEqual(max(call.args[0].shape[0] for call in gradient.call_args_list), metrics._STRIP_ROWS + 2)
        self.assertTrue(result['exact_match'])
        for key in ('psnr_db', 'edge_strength_ratio', 'edge_rgb_mae'):
            self.assertIsNone(result[key])
        for key in ('flat_rgb_mae', 'outer_5pct_rgb_mae', 'rgb_mae', 'rgb_rmse'):
            self.assertEqual(result[key], 0.)
        for key in ('native_luma_ssim_block8', 'luma_ssim_block8'):
            self.assertEqual(result[key], 1.)
        self.assertEqual(result['analysis_px'], result['underpaint_analysis_px'])
        self.assertEqual(result['detail_analysis_px'], doc['plan']['detail_size'])
        self.assertEqual(result['plan_stages'], doc['plan']['stages'])
        self.assertEqual(result['stage_counts'], {'铺底': 0, '刻画': 1})
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        text = metrics.report(result)
        for term in ('铺底规划 [80, 1]', '细节规划 [320, 3]', '铺底 → 刻画', '原生导出尺寸', '上限 640 px', '外圈 5%'):
            self.assertIn(term, text)
        legacy = measure(Image.new('RGB', (1, 1)), np.zeros((1, 1, 3), np.uint8))
        self.assertIsNone(legacy['detail_analysis_px'])
        self.assertIn('细节规划 未记录', metrics.report(legacy))
