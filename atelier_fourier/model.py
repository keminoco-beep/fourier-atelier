"""开放笔迹的定点余弦模型、工程校验与存取。"""

import gzip
import json
import math
import os
import tempfile
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np


SCALE = 1_000_000
BRUSHES = frozenset(('flat', 'filbert', 'bristle', 'liner', 'glaze'))
MAX_COEFFS = 257
_MAX_RAW = 48 * 1024 * 1024
_MAX_GZ = 24 * 1024 * 1024
_MAX_STROKES = 100_000
_STROKE_KEYS = frozenset(('g', 'w', 'c', 'a', 'b', 'p', 'r', 'dt', 's'))
_DOC_KEYS = frozenset(('format', 'engine', 'size', 'paper', 'strokes'))


@lru_cache(maxsize=6)
def _grid(n):
    t = np.arange(n + 1) * (np.pi / n)
    return (1 - np.cos(t)) * 0.5, np.cos(t[:, None] * np.arange(min(n + 1, MAX_COEFFS)))


def fit(points: np.ndarray, long_side: int) -> list[list[int]]:
    """输入像素中心坐标。先沿弧长重采样，再作端点平滑的偶延拓。"""
    if isinstance(long_side, (bool, np.bool_)) or not isinstance(long_side, (int, np.integer)) or not 1 <= long_side <= 65535:
        raise ValueError('输入长边须为 1 至 65535 的整数')
    xy = np.asarray(points, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not 1 <= len(xy) <= 262144:
        raise ValueError('输入笔迹须为非空的 (n, 2) 像素坐标')
    if not np.isfinite(xy).all() or np.max(np.abs(xy)) > 8 * long_side:
        raise ValueError('笔迹坐标超出范围')
    unit = SCALE / long_side
    if len(xy) == 1:
        return np.rint(xy * unit).astype(np.int64).tolist()
    ds = np.hypot(*(np.diff(xy, axis=0).T))
    if not ds.all():
        xy = xy[np.r_[True, ds > 0]]
        ds = ds[ds > 0]
    if not len(ds):
        return np.rint(xy * unit).astype(np.int64).tolist()
    start, end = xy[0], xy[-1]
    mid, half = (start + end) * 0.5, (start - end) * 0.5
    arc = np.r_[0., ds.cumsum()]
    tol = min(0.22, max(0.025, arc[-1] * 0.0025))
    simple = len(xy) == 2
    if not simple:
        residual = xy - (start + (arc / arc[-1])[:, None] * (end - start))
        simple = np.max(np.einsum('ij,ij->i', residual, residual)) <= tol * tol
    if simple:
        return np.rint(np.array([mid, half]) * unit).astype(np.int64).tolist()
    n = min(1024, max(64, 1 << (min(len(xy), 256) * 4 - 1).bit_length()))
    # 折角很尖时按需加密，避免低采样率把折角当成低频形状。
    while True:
        u, basis = _grid(n)
        samples = np.column_stack([np.interp(u * arc[-1], arc, col) for col in xy.T])
        coeff = np.fft.rfft(np.concatenate((samples, samples[-2:0:-1])), axis=0).real / n
        coeff[[0, -1]] *= 0.5
        accurate = False
        for count in (3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257):
            if count > n // 2:
                break
            c = coeff[:count].copy()
            c[0] += mid - c[::2].sum(axis=0)
            c[1] += half - c[1::2].sum(axis=0)
            diff = basis[:, :count] @ c - samples
            if np.max(np.einsum('ij,ij->i', diff, diff)) <= tol * tol:
                accurate = True
                break
        if accurate or n == 1024:
            break
        n *= 2
    q = np.rint(c * unit).astype(np.int64)
    while len(q) > 1 and not q[-1].any():
        q = q[:-1]
    return q.tolist()


def _integer(x, low, high):
    return type(x) is int and low <= x <= high


def _vector(x, n, low, high):
    return type(x) is list and len(x) == n and all(_integer(v, low, high) for v in x)


def _metadata(x, budget, depth=0):
    budget[0] -= 1
    if budget[0] < 0 or depth > 32:
        raise ValueError('额外元数据过大或嵌套过深')
    if x is None or type(x) is bool or _integer(x, -(1 << 63), (1 << 64) - 1):
        return
    if type(x) is float and math.isfinite(x):
        return
    if type(x) is str and len(x) <= 65536:
        budget[1] -= len(x)
        if budget[1] >= 0:
            return
    if type(x) is list:
        for v in x:
            _metadata(v, budget, depth + 1)
        return
    if type(x) is dict:
        for k, v in x.items():
            if type(k) is not str or len(k) > 256:
                raise ValueError('元数据键无效')
            _metadata(k, budget, depth + 1)
            _metadata(v, budget, depth + 1)
        return
    raise ValueError('元数据不是受支持的有限 JSON 值')


def _validate(doc):
    if type(doc) is not dict or not _DOC_KEYS.issubset(doc) or doc['format'] != 'atelier-fourier/1' or doc['engine'] != '1.0':
        raise ValueError('工程格式或引擎版本无效')
    if not _vector(doc['size'], 2, 1, 65535) or not _vector(doc['paper'], 3, 0, 255):
        raise ValueError('画幅或纸色无效')
    strokes = doc['strokes']
    if type(strokes) is not list or len(strokes) > _MAX_STROKES:
        raise ValueError('笔画列表无效或过大')
    budget = [250000, 4 * 1024 * 1024]
    coeffs = 0
    for i, s in enumerate(strokes):
        if type(s) is not dict or not _STROKE_KEYS.issubset(s):
            raise ValueError(f'第 {i} 笔字段不完整')
        g = s['g']
        if (type(g) is not list or not 1 <= len(g) <= MAX_COEFFS
                or not all(_vector(v, 2, -16 * SCALE, 16 * SCALE) for v in g)
                or not _vector(s['w'], 3, 0, 8 * SCALE) or not _vector(s['a'], 3, 0, 255)
                or type(s['c']) is not list or len(s['c']) != 3 or not all(_vector(c, 3, 0, 255) for c in s['c'])
                or type(s['b']) is not str or s['b'] not in BRUSHES
                or not all(_integer(s[k], -(1 << 31), (1 << 31) - 1) for k in ('p', 'r'))
                or not _integer(s['dt'], 0, (1 << 31) - 1) or not _integer(s['s'], -(1 << 63), (1 << 64) - 1)):
            raise ValueError(f'第 {i} 笔的几何、样式或标记无效')
        coeffs += len(g)
        if coeffs > 750000:
            raise ValueError('工程几何数据过大')
        if len(s) != len(_STROKE_KEYS):
            _metadata({k: v for k, v in s.items() if k not in _STROKE_KEYS}, budget)
    _metadata({k: v for k, v in doc.items() if k not in _DOC_KEYS}, budget)


def new_document(size, **metadata):
    if _DOC_KEYS.intersection(metadata):
        raise ValueError('额外元数据不能覆盖核心字段')
    doc = dict(format='atelier-fourier/1', engine='1.0', size=list(size), paper=[255, 255, 255], strokes=[], **metadata)
    _validate(doc)
    return doc


def save(doc, path):
    """校验后原子替换；gzip 不含文件名、时间戳或平台路径。"""
    _validate(doc)
    raw = json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    _check_raw(raw)
    data = gzip.compress(raw, compresslevel=6, mtime=0)
    if len(data) > _MAX_GZ:
        raise ValueError('压缩工程过大')
    target = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.atelier-', delete=False) as f:
            tmp = f.name
            f.write(data)
        os.replace(tmp, target)
        tmp = None
    finally:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)


def _check_raw(raw):
    # 在创建 Python 对象前约束结构符数量，防止极短 JSON 项膨胀成巨量容器。
    if (len(raw) > _MAX_RAW or raw.count(b',') > 5000000 or raw.count(b'[') > 1600000
            or raw.count(b'{') > 200000):
        raise ValueError('工程数据过大')


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('工程含有重复字段')
    return obj


def _number(text):
    if len(text) > 21:
        raise ValueError('工程整数过大')
    return int(text)


def load(path):
    """只接受一个完整 gzip 成员及一个有效 UTF-8 工程。"""
    with open(path, 'rb') as f:
        packed = f.read(_MAX_GZ + 1)
    if len(packed) > _MAX_GZ:
        raise ValueError('压缩工程过大')
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        raw = dec.decompress(packed, _MAX_RAW + 1)
        if len(raw) > _MAX_RAW or not dec.eof or dec.unused_data:
            raise ValueError('工程过大、被截断或包含多余数据')
        _check_raw(raw)
        doc = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique, parse_int=_number)
        _validate(doc)
    except (zlib.error, RecursionError, UnicodeError) as exc:
        raise ValueError('工程压缩、编码或结构无效') from exc
    return doc
