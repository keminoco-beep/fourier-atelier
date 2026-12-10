"""流式 MP4 的资源边界和实际解码回归；长测用 ATELIER_LONG_EXPORT=1 开启。"""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from atelier_fourier import video
from atelier_fourier.render import draw, paper, render


def stroke(y, color, dt):
    return {"g": [[510000, y], [-160000, 0]], "w": [7000, 13000, 7000], "c": [color] * 3,
            "a": [150, 190, 130], "b": "liner", "s": 5, "p": 1, "r": 0, "dt": dt}


def decode(path, *output):
    return subprocess.run([video.ffmpeg_executable(), "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
                           "-map", "0:v:0", "-threads", "1", "-pix_fmt", "rgb24", *output, "pipe:1"],
                          capture_output=True, check=True).stdout


class StreamExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "painting.mp4"
        self.doc = {"size": [127, 79], "paper": [238, 224, 194], "strokes": []}

    def test_preflight_does_not_multiply_pixels_by_frames(self):
        self.assertEqual(video.preflight_video((16, 9), self.dest, resolution=1280, seconds=110, fps=30),
                         (1280, 720, 3300))
        self.assertGreater(1280 * 720 * 3300, 3_000_000_000)
        self.assertEqual(video.preflight_video((8192, 4320), self.dest, resolution=8192, seconds=3600, fps=120),
                         (8192, 4320, 432000))
        self.assertFalse(self.dest.exists())

    def test_invalid_numeric_parameters_and_encoder_limit(self):
        for args in [(0, 1, 1), (8193, 1, 1), (True, 1, 1), (64, True, 1), (64, 0, 1),
                     (64, -1, 24), (64, float('inf'), 1), (64, float('nan'), 1), (64, '1', 1),
                     (64, 1, False), (64, 1, 121), (64, 1e308, 120), (64, 10**400, 120),
                     (64, video.MAX_ENCODER_FRAMES + 1, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                video.frame_count(*args)
        self.assertEqual(video.frame_count(64, video.MAX_ENCODER_FRAMES, 1), video.MAX_ENCODER_FRAMES)
        self.assertEqual(video.frame_count(64, 0.001, 1), 1)
        self.assertEqual(video.frame_count(64, 0.25, 10), 3)

    def assert_old_intact(self):
        self.assertEqual(self.dest.read_bytes(), b"original")
        self.assertEqual(list(self.dest.parent.iterdir()), [self.dest])

    def test_single_frame_budget_precedes_allocation(self):
        self.dest.write_bytes(b"original")
        with patch.object(video, 'paper') as allocate, patch.object(video.subprocess, 'Popen') as launch:
            with self.assertRaisesRegex(ValueError, "单帧"):
                video.export_video(dict(self.doc, size=[1, 1]), self.dest, resolution=8192, fps=1, seconds=1)
            allocate.assert_not_called()
            launch.assert_not_called()
        self.assert_old_intact()

    def test_low_disk_preflight_preserves_destination(self):
        self.dest.write_bytes(b"original")
        with patch.object(video.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)), \
                patch.object(video, 'paper') as allocate, patch.object(video.subprocess, 'Popen') as launch:
            with self.assertRaisesRegex(OSError, "磁盘空间不足"):
                video.export_video(self.doc, self.dest)
            allocate.assert_not_called()
            launch.assert_not_called()
        self.assert_old_intact()

    def test_low_disk_during_encoding_preserves_destination(self):
        self.dest.write_bytes(b"original")
        samples = [SimpleNamespace(free=2**40), SimpleNamespace(free=0)]
        with patch.object(video.shutil, 'disk_usage', side_effect=samples) as usage, \
                patch.object(video.time, 'monotonic', return_value=0), patch.object(video, 'draw', wraps=draw) as pen:
            with self.assertRaisesRegex(OSError, "磁盘空间不足"):
                video.export_video(dict(self.doc, strokes=[stroke(300000, [31, 50, 69], 1)]), self.dest,
                                   resolution=64, fps=1, seconds=128)
            self.assertEqual(usage.call_count, 2)
            self.assertEqual(pen.call_count, 31)
        self.assert_old_intact()

    def test_lossless_partial_frames_reused_buffer_and_padded_edges(self):
        first, second = stroke(270000, [36, 107, 168], 2), stroke(290000, [198, 74, 16], 4)
        doc = dict(self.doc, strokes=[first, second])
        with patch.object(video, 'draw', wraps=draw) as pen:
            video.export_video(doc, self.dest, resolution=127, fps=7, seconds=1)
        partial = [args[0] for args, _ in pen.call_args_list if len(args) == 3]
        self.assertEqual(len(partial), 4)
        self.assertTrue(all(np.shares_memory(partial[0], buf) for buf in partial[1:]))
        frames = np.frombuffer(decode(self.dest, '-f', 'rawvideo'), np.uint8).reshape(7, 80, 128, 3)
        for i, frame in enumerate(frames):
            expected = paper(doc, 127)
            if i:
                draw(expected, first, min(1, i / 2))
            if i > 2:
                draw(expected, second, (i - 2) / 4)
            np.testing.assert_array_equal(frame[:79, :127], expected)
            self.assertTrue(np.all(frame[79] == 255) and np.all(frame[:, 127] == 255))
        self.assertFalse(np.array_equal(frames[0], frames[-1]))

    def test_one_frame_at_8192_is_decodable(self):
        doc = dict(self.doc, size=[8192, 1], strokes=[stroke(0, [63, 128, 92], 1)])
        video.export_video(doc, self.dest, resolution=8192, fps=1, seconds=1)
        frame = np.frombuffer(decode(self.dest, '-f', 'rawvideo'), np.uint8).reshape(2, 8192, 3)
        np.testing.assert_array_equal(frame[:1], render(doc, 8192))
        self.assertTrue((frame[1] == 255).all())

    def test_interface_settings_match(self):
        from atelier_fourier.__main__ import _parser
        from comfy_node import AtelierFourierPaint, AtelierFourierVideo

        args = _parser().parse_args(['video', 'src', '-o', 'dest.mp4'])
        options = AtelierFourierVideo.INPUT_TYPES()['required']
        for name in ('resolution', 'seconds', 'fps'):
            self.assertEqual(getattr(args, name), options[name][1]['default'])
        for node in (AtelierFourierPaint, AtelierFourierVideo):
            self.assertEqual(node.INPUT_TYPES()['required']['resolution'][1]['max'], video.MAX_RESOLUTION)
        self.assertEqual(options['fps'][1]['max'], video.MAX_FPS)
        self.assertGreater(options['seconds'][1]['max'], 3600)

    def test_cli_gui_and_comfy_forward_long_export_options(self):
        import sys
        from atelier_fourier import __main__ as cli, model
        from atelier_fourier.gui import Studio
        from comfy_node import AtelierFourierVideo

        options = {'resolution': 8192, 'seconds': 7200.5, 'fps': 120}
        gui = SimpleNamespace(**{k: SimpleNamespace(get=lambda v=v: str(v)) for k, v in options.items()})
        self.assertEqual(Studio.options(gui, video=True), options)
        project = self.dest.parent / 'test.fpaint.gz'
        model.save(model.new_document((16, 9)), project)
        cli_args = cli._parser().parse_args(['video', str(project), '-o', str(self.dest), '--resolution', '8192',
                                             '--seconds', '7200.5', '--fps', '120'])
        with patch.object(cli, 'export_video') as encode, patch('builtins.print'):
            cli._run(cli_args)
            self.assertEqual(encode.call_args.kwargs, options)
        with patch.dict(sys.modules, {'folder_paths': SimpleNamespace(get_output_directory=lambda: self.dest.parent)}), \
                patch('comfy_node.export_video', return_value=self.dest) as encode:
            self.assertEqual(AtelierFourierVideo().save_video(project, **options), (str(self.dest),))
            self.assertEqual(encode.call_args.kwargs, options)

    @unittest.skipUnless(os.environ.get('ATELIER_LONG_EXPORT') == '1', '设置 ATELIER_LONG_EXPORT=1 运行真实长导出')
    def test_real_export_over_old_product(self):
        doc = dict(self.doc, size=[1280, 720], strokes=[stroke(270000, [26, 103, 164], 1)])
        start = time.monotonic()
        video.export_video(doc, self.dest, resolution=1280, seconds=110, fps=30)
        encode_time = time.monotonic() - start
        # FFmpeg 解码每一帧，仅把摘要通过管道返回，避免给测试进程囤积 9 GB RGB。
        records = decode(self.dest, '-f', 'framemd5').decode('ascii')
        width, height = map(int, re.search(r'#dimensions 0:\s*(\d+)x(\d+)', records).groups())
        self.assertEqual((width, height), (1280, 720))
        self.assertRegex(records, r'#tb 0:\s*1/30\b')
        frames = [line.split(',') for line in records.splitlines() if line and not line.startswith('#')]
        self.assertEqual(len(frames), 3300)
        self.assertEqual([int(row[2]) for row in frames], list(range(3300)))
        self.assertEqual(int(frames[-1][3]), 1)
        for i in (0, 1650, 3299):
            expected = paper(doc, 1280)
            if i:
                draw(expected, doc['strokes'][0], i / 3299)
            self.assertEqual(frames[i][-1].strip(), hashlib.md5(expected).hexdigest())
        self.assertNotEqual(frames[0][-1], frames[-1][-1])
        print(f'真实 MP4：{width}×{height}，{len(frames)} 帧，30 fps，110 秒，{self.dest.stat().st_size} 字节；'
              f'编码 {encode_time:.2f} 秒，全帧解码校验 {time.monotonic() - start - encode_time:.2f} 秒；'
              f'末帧 RGB MD5 {frames[-1][-1].strip()}')


if __name__ == '__main__':
    unittest.main()
