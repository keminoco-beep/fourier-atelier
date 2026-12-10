"""从公开 API 验证笔谱、绘画与回放，不借用规划器的内部算法。"""

import copy
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from atelier_fourier import model
from atelier_fourier.render import draw, paper, render
from atelier_fourier.pipeline import paint


ROOT = Path(__file__).resolve().parents[1]
BRUSHES = {'flat', 'filbert', 'bristle', 'liner', 'glaze'}
DOC_KEYS = {'format', 'engine', 'size', 'paper', 'strokes'}
STROKE_KEYS = {'g', 'w', 'c', 'a', 'b', 'p', 'r', 'dt', 's'}


def score(strokes, size=(128, 80)):
    return {'format': 'atelier-fourier/1', 'engine': '1.0', 'size': list(size),
            'paper': [255, 255, 255], 'strokes': strokes}


def mark(points=((12, 40), (116, 40)), width=(6, 6, 6), brush='liner'):
    return {'g': model.fit(points=np.asarray(points), long_side=128),
            'w': [round(k * 1_000_000 / 128) for k in width],
            'c': [[32, 48, 64] for _ in range(3)], 'a': [255, 255, 255],
            'b': brush, 'p': 1, 'r': 0, 'dt': 420, 's': 13}


def ink(rgb):
    return np.min(rgb, axis=2) < 210


def cli(*args, cwd=ROOT):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT), env.get('PYTHONPATH'))))
    return subprocess.run([sys.executable, '-B', '-m', 'atelier_fourier', *map(str, args)],
                          cwd=cwd, env=env, capture_output=True, check=False)


class GeometryAndPlaybackTests(unittest.TestCase):
    def test_cosine_coefficients_follow_open_curve_at_pixel_scale(self):
        t = np.linspace(0, 1, 51)
        points = np.column_stack((12 + 100*t, 55 - 38*np.sin(np.pi*t)))
        g = np.asarray(model.fit(points=points, long_side=128))
        self.assertEqual(g.ndim, 2)
        self.assertEqual(g.shape[1], 2)
        self.assertTrue(np.issubdtype(g.dtype, np.integer))
        phase = np.linspace(0, np.pi, 401)[:, None]
        sampled = (np.cos(phase * np.arange(len(g))) @ g) * (128 / 1_000_000)
        np.testing.assert_allclose(sampled[[0, -1]], points[[0, -1]], atol=1)
        # 双向最近距离既检查是否跟上拱顶，也检查笔迹是否偏离路径。
        distances = np.linalg.norm(sampled[:, None] - points[None, :], axis=2)
        self.assertLess(distances.min(axis=1).max(), 3)
        self.assertLess(distances.min(axis=0).max(), 3)

    def test_curve_does_not_become_a_chord(self):
        stroke = mark(points=((12, 62), (32, 34), (64, 16), (96, 34), (116, 62)))
        mask = ink(render(score([stroke]), 128))
        self.assertTrue(mask[11:23, 57:71].any())
        self.assertFalse(mask[55:68, 57:71].any())

    def test_full_width_changes_coverage_across_the_same_stroke(self):
        slender = ink(render(score([mark(width=(3, 3, 3))]), 128))
        broad = ink(render(score([mark(width=(3, 17, 3))]), 128))
        center = slice(60, 68)
        self.assertGreater(broad[:, center].sum(), 2 * slender[:, center].sum())
        self.assertGreater(broad[:, center].sum(), 1.4 * broad[:, 18:26].sum())

    def test_material_changes_deposited_paint_not_the_path(self):
        flat = mark(width=(14, 14, 14), brush='flat')
        bristle = dict(flat, b='bristle')
        a, b = (render(score([s]), 128) for s in (flat, bristle))
        self.assertFalse(np.array_equal(a, b))
        for rgb in (a, b):
            mask = ink(rgb)
            self.assertTrue(mask[34:47, 60:68].any())
            self.assertFalse(mask[:24].any())

    def test_fraction_reveals_only_the_current_prefix(self):
        stroke = mark()
        doc = score([stroke])
        blank, half, full = [paper(doc, 128) for _ in range(3)]
        draw(blank, stroke, fraction=0)
        draw(half, stroke, fraction=.5)
        draw(full, stroke, fraction=1)
        self.assertTrue((blank == 255).all())
        self.assertTrue(ink(half)[35:46, 22:34].any())
        self.assertFalse(ink(half)[:, 88:].any())
        self.assertTrue(ink(full)[35:46, 96:109].any())
        self.assertLess(ink(half).sum(), ink(full).sum())
        np.testing.assert_array_equal(full, render(doc, 128))

    def test_transparent_mark_leaves_colored_paper_intact(self):
        doc = score([dict(mark(), a=[0, 0, 0])])
        doc['paper'] = [231, 220, 199]
        rgb = render(doc, 64)
        self.assertEqual(rgb.shape, (40, 64, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(np.all(rgb == doc['paper']))

    def test_save_load_preserves_document_and_pixels(self):
        doc = score([mark(), mark(points=((54, 64), (54, 16)), brush='flat')])
        doc['strokes'][1]['c'] = [[172, 55, 36] for _ in range(3)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'crossing.fpaint.gz'
            model.save(doc, p)
            with gzip.open(p, 'rt', encoding='utf-8') as f:
                self.assertEqual(json.load(f), doc)
            restored = model.load(p)
        self.assertEqual(restored, doc)
        expected = render(doc, 128)
        np.testing.assert_array_equal(render(restored, 128), expected)
        reverse = render(score(doc['strokes'][::-1]), 128)
        self.assertTrue(np.any(reverse[37:44, 51:58] != expected[37:44, 51:58]))


class PaintingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        swatches = Image.new('RGB', (80, 60), 'white')
        artist = ImageDraw.Draw(swatches)
        artist.rectangle((5, 9, 35, 51), fill=(33, 140, 162))
        artist.ellipse((44, 12, 76, 49), fill=(216, 107, 43))
        cls.source = cls.root / 'reference.png'
        swatches.save(cls.source)
        cls.out = cls.root / 'first'
        cls.params = dict(quality='standard', seed=7, resolution=80)
        cls.metrics = paint(cls.source, cls.out, **cls.params)
        cls.doc = model.load(cls.out / 'painting.fpaint.gz')
        with Image.open(cls.out / 'painting.png') as im:
            cls.rgb = np.asarray(im.convert('RGB'))

    def test_white_reference_is_blank_white_paper(self):
        out = self.root / 'white'
        paint(Image.new('RGB', (36, 48), 'white'), out, resolution=48)
        doc = model.load(out / 'painting.fpaint.gz')
        self.assertEqual(doc['strokes'], [])
        with Image.open(out / 'painting.png') as im:
            self.assertEqual(im.size, (36, 48))
            self.assertTrue(np.all(np.asarray(im.convert('RGB')) == 255))

    def test_black_line_is_visible_along_its_diagonal_only(self):
        side = 64
        im = Image.new('RGB', (side, side), 'white')
        ImageDraw.Draw(im).line((8, 55, 55, 8), fill='black', width=3)
        out = self.root / 'diagonal'
        paint(im, out, resolution=side)
        with Image.open(out / 'painting.png') as painted:
            light = np.asarray(painted.convert('L'))
        self.assertGreater(light[:12, :12].mean(), 240)
        y, x = np.indices(light.shape)
        core = (x > 12) & (x < 51) & (np.abs(x+y-63) <= 1)
        self.assertLess(light[core].mean(), 150)
        self.assertGreater(light[(np.abs(x+y-63) > 8)].mean(), 245)

    def test_palette_and_position_of_two_shapes(self):
        cool = np.median(self.rgb[16:45, 10:29], axis=(0, 1))
        warm = np.median(self.rgb[23:40, 52:68], axis=(0, 1))
        self.assertGreater(cool[2], cool[0] + 50)
        self.assertGreater(warm[0], warm[2] + 80)
        self.assertGreater(self.rgb[:5, :].mean(), 240)
        self.assertGreater(self.rgb[25:40, 38:42].mean(), 225)

    def test_diagnostics_and_vector_only_schema(self):
        self.assertIsInstance(self.metrics, dict)
        self.assertEqual(json.loads((self.out/'metrics.json').read_text('utf-8')), self.metrics)
        self.assertTrue((self.out/'report.txt').read_text('utf-8').strip())
        with gzip.open(self.out/'painting.fpaint.gz', 'rt', encoding='utf-8') as f:
            doc = json.load(f)
        self.assertEqual(doc['format'], 'atelier-fourier/1')
        self.assertEqual(doc['engine'], '1.0')
        self.assertEqual(doc['size'], [80, 60])
        self.assertEqual(doc['paper'], [255, 255, 255])
        self.assertTrue(doc['strokes'])
        stages, brushes = set(), set()
        def check_extras(v):
            if isinstance(v, dict):
                for k, item in v.items():
                    self.assertNotIn(k.lower(), {'bitmap', 'raster', 'pixels', 'data_uri', 'base64', 'rgba'})
                    check_extras(item)
            elif isinstance(v, list):
                w, h = doc['size']
                if len(v) in (w, h) and all(isinstance(row, list) for row in v):
                    other = h if len(v) == w else w
                    self.assertFalse(all(len(row) in (other, 3*other, 4*other) for row in v),
                                     '附加元数据不应包含整幅像素矩阵')
                if len(v) in (w*h, 3*w*h, 4*w*h):
                    self.assertFalse(all(type(x) is int and 0 <= x <= 255 for x in v),
                                     '附加元数据不应包含展平的像素缓冲区')
                for item in v:
                    check_extras(item)
            elif isinstance(v, str):
                self.assertNotIn('data:image/', v.lower())
                self.assertNotRegex(v, r'iVBORw0KGgo|/9j/|UklGR[A-Za-z0-9+/]{12,}|[A-Za-z0-9+/=]{512,}')
        check_extras({k: v for k, v in doc.items() if k not in DOC_KEYS})
        for s in doc['strokes']:
            self.assertTrue(STROKE_KEYS <= set(s))
            check_extras({k: v for k, v in s.items() if k not in STROKE_KEYS})
            self.assertIsInstance(s['g'], list)
            self.assertTrue(s['g'])
            for pair in s['g']:
                self.assertEqual(len(pair), 2)
                self.assertTrue(all(type(n) is int for n in pair))
            for key in ('w', 'c', 'a'):
                self.assertEqual(len(s[key]), 3)
            self.assertTrue(all(type(n) is int and n >= 0 for n in s['w']))
            for triple in [s['a'], *s['c']]:
                self.assertEqual(len(triple), 3)
                self.assertTrue(all(type(n) is int and 0 <= n <= 255 for n in triple))
            self.assertIn(s['b'], BRUSHES)
            for k in ('p', 'r', 'dt', 's'):
                self.assertIs(type(s[k]), int)
            self.assertGreaterEqual(s['dt'], 0)
            stages.add(s['p'])
            brushes.add(s['b'])
        self.assertTrue(len(stages) > 1 or len(brushes) > 1)

    def test_same_seed_reproduces_score_and_paint(self):
        out = self.root / 'repeat'
        paint(self.source, out, **self.params)
        self.assertEqual(model.load(out / 'painting.fpaint.gz'), self.doc)
        with Image.open(out / 'painting.png') as im:
            np.testing.assert_array_equal(im.convert('RGB'), self.rgb)

    def test_strokes_alone_reproduce_saved_png_at_two_sizes(self):
        # 不传源文件、统计及元数据；新进程只拿白纸、画幅与绘画指令。
        doc = {k: copy.deepcopy(self.doc[k]) for k in DOC_KEYS}
        with tempfile.TemporaryDirectory() as d:
            cwd = Path(d)
            model.save(doc, cwd / 'only.fpaint.gz')
            for size in (80, 160):
                p = cli('render', 'only.fpaint.gz', '-o', 'output.png', '--resolution', size, cwd=cwd)
                self.assertEqual(p.returncode, 0, p.stderr.decode(errors='replace'))
                with Image.open(cwd / 'output.png') as im:
                    a = np.asarray(im.convert('RGB'))
                self.assertEqual(a.shape, (size*3//4, size, 3))
                if size == 80:
                    np.testing.assert_array_equal(a, self.rgb)
                else:
                    np.testing.assert_array_equal(a, render(doc, 160))
                    self.assertGreater(a[62, 39, 2], int(a[62, 39, 0]) + 50)
        np.testing.assert_array_equal(render(dict(doc, strokes=[]), 80), np.full_like(self.rgb, 255))


class CommandTests(unittest.TestCase):
    def test_video_shows_active_stroke_but_not_the_next_one(self):
        from atelier_fourier.video import ffmpeg_executable
        try:
            exe = ffmpeg_executable()
        except RuntimeError as e:
            self.skipTest(str(e))
        first = dict(mark(points=((12, 22), (116, 22))), dt=900)
        last = dict(mark(points=((12, 58), (116, 58))), dt=100)
        doc = score([first, last])
        with tempfile.TemporaryDirectory() as d:
            cwd = Path(d)
            model.save(doc, cwd/'source.fpaint.gz')
            p = cli('video', 'source.fpaint.gz', '-o', 'strokes.mp4', '--resolution', 128,
                    '--seconds', 1, '--fps', 5, cwd=cwd)
            self.assertEqual(p.returncode, 0, p.stderr.decode(errors='replace'))
            decoded = subprocess.run([exe, '-nostdin', '-v', 'error', '-i', str(cwd/'strokes.mp4'),
                                      '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'], capture_output=True)
            self.assertEqual(decoded.returncode, 0, decoded.stderr.decode(errors='replace'))
        frames = np.frombuffer(decoded.stdout, np.uint8).reshape(-1, 80, 128, 3)
        self.assertEqual(len(frames), 5)
        start, mid, end = (ink(f) for f in frames[[0, 2, -1]])
        self.assertFalse(start.any())
        self.assertTrue(mid[18:27, 22:34].any())
        self.assertFalse(mid[18:27, 96:109].any())
        self.assertFalse(mid[48:].any())
        self.assertTrue(end[53:64, 96:109].any())
        np.testing.assert_array_equal(frames[-1], render(doc, 128))

    def test_each_command_has_offline_help(self):
        for command in ('paint', 'render', 'video', 'gui'):
            with self.subTest(command=command):
                p = cli(command, '--help')
                self.assertEqual(p.returncode, 0)
                self.assertIn(command.encode(), p.stdout)


if __name__ == '__main__':
    unittest.main()
