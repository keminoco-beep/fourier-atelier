"""Frozen v1 rendering contract: upgrading the planner must not alter existing art.

The fixture lives in `examples/frozen-v1/` and is never regenerated; `examples/result/`
is the live output of the current version and is expected to change with every release.
"""
from pathlib import Path
import hashlib
import unittest
from PIL import Image
from atelier_fourier.model import load
from atelier_fourier.render import render


class FrozenV1(unittest.TestCase):
    def test_v1_score_and_replay(self):
        root = Path(__file__).resolve().parents[1] / 'examples' / 'frozen-v1'
        score = root / 'painting.fpaint.gz'
        digest = lambda raw: hashlib.sha256(raw).hexdigest()
        self.assertEqual(digest(score.read_bytes()), '44f8968e638aace41db67767e7428e1db592415daf0599641352ac4c395d9cdc')
        self.assertEqual(digest(render(load(score), 128).tobytes()), '4bd342a588b741b1cb493e4f6148621e8d489972c0f73cacbcc8541eeecde113')
        with Image.open(root / 'painting.png') as im:
            self.assertEqual(digest(im.tobytes()), '2ac235656a83513849fa8fd829a3376f8c66951fe35ac10471fc7107a804f404')
