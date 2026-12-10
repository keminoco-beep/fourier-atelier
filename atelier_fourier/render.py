"""局部扫掠渲染；覆盖在单笔内取并集，在笔画之间作一次透明合成。"""

import math
from functools import lru_cache

import numpy as np


_SCALE = 1_000_000
_TILE = 96


def paper(doc, long_side: int) -> np.ndarray:
    """按原画幅比例生成 RGB 纸面；输出长边以像素计。"""
    w, h = doc['size']
    if type(long_side) not in (int, np.int32, np.int64) or not 1 <= long_side <= 32768 or min(w, h) <= 0:
        raise ValueError('无效画幅或输出长边')
    ratio = int(long_side) / max(w, h)
    w, h = max(1, round(w * ratio)), max(1, round(h * ratio))
    if w * h > 100_000_000:
        raise ValueError('输出画幅超过一亿像素')
    return np.full((h, w, 3), doc.get('paper', [255, 255, 255]), dtype=np.uint8)


def _simplify(xy):
    # 保留尖角及回折，限制曲线与折线之间的像素误差。
    step = np.diff(xy, axis=0)
    cusps = np.flatnonzero(np.einsum('ij,ij->i', step[1:], step[:-1]) < 0) + 1
    keep = [0, *cusps.tolist(), len(xy) - 1]
    stack = list(zip(keep, keep[1:]))
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        x, y = (xy[i + 1:j] - xy[i]).T
        dx, dy = xy[j] - xy[i]
        d2 = dx * dx + dy * dy
        if d2 > 1e-16:
            t = np.clip((x * dx + y * dy) / d2, 0, 1)
            x, y = x - dx * t, y - dy * t
        err = x * x + y * y
        k = int(err.argmax())
        if err[k] > 0.12 ** 2:
            k += i + 1
            keep.append(k)
            stack.extend(((i, k), (k, j)))
    return xy[sorted(keep)]


@lru_cache(maxsize=512)
def _geometry(key, long_side):
    c = np.asarray(key, dtype=np.float64) * (long_side / _SCALE)
    if len(c) == 1:
        xy = c
    elif len(c) == 2:
        xy = np.array([c[0] + c[1], c[0] - c[1]])
    else:
        k = np.arange(1, len(c), dtype=np.float64)
        # 二阶导数上界控制傅里叶曲线初始采样的弦高误差。
        bound = np.hypot(*c[1:].T) @ (k * k)
        n = min(8192, 1 << (max(8, 2 * len(c), math.ceil(math.pi * math.sqrt(bound / 0.8))) - 1).bit_length())
        freq = np.zeros((n + 1, 2))
        freq[:len(c)] = c * n
        freq[0] *= 2
        xy = _simplify(np.fft.irfft(freq, n=2 * n, axis=0)[:n + 1])
    ds = np.hypot(*np.diff(xy, axis=0).T)
    xy = xy[np.r_[True, ds > 1e-9]]
    arc = np.r_[0., np.cumsum(ds[ds > 1e-9])]
    if len(xy) == 1:
        return np.repeat(xy, 2, axis=0), np.array([0., 0.])
    return xy, arc


def _three(v, t):
    return v[1] + np.minimum(1 - 2 * t, 0) * (v[1] - v[2]) + np.maximum(1 - 2 * t, 0) * (v[0] - v[1])


def _crop_centerline(xy, arc, fraction, split):
    total = arc[-1]
    if total == 0:
        return xy, arc, total
    u = arc / total
    if fraction < 1 or split:
        stops = u if fraction == 1 else np.r_[u[:u.searchsorted(fraction)], fraction]
        i = stops.searchsorted(0.5)
        if split and fraction > 0.5 and stops[i] != 0.5:
            stops = np.insert(stops, i, 0.5)
        xy = np.column_stack([np.interp(stops, u, col) for col in xy.T])
        u = stops
    return xy, u, total


def _paint(dst, d, side, radius, u, coverage, kind, seed, widths, colors, alphas, total):
    if not np.any(coverage > 0):
        return
    if kind != 'liner':
        edge = np.minimum(1., d / np.maximum(radius, 1e-4))
        if kind == 'glaze':
            coverage *= 0.53 * (1 - 0.72 * edge ** 2)
        elif kind == 'filbert':
            coverage *= 1 - 0.34 * edge ** 3
        if kind in ('bristle', 'flat'):
            # 跟随路径的纵向细槽。子像素槽逐渐收敛至平均覆盖，不引入像素噪点。
            phase = (seed & 65535) * (2 * math.pi / 65536)
            across = side / np.maximum(radius, 1e-4)
            flow = u * (total / max(1e-8, max(widths)))
            tracks = 3 + ((seed >> 16) % 4)
            detail = np.clip((radius / tracks - 0.28) * 1.4, 0, 1)
            v = across * (math.pi * tracks) + phase + 0.29 * np.sin(flow * 1.7 + phase)
            if kind == 'bristle':
                dry = (0.5 + 0.5 * np.cos(v + 0.23 * np.sin(v * 0.61 + phase))) ** 2
                coverage *= 0.60 + detail * (0.31 - 0.86 * dry)
            else:
                coverage *= 0.94 + 0.06 * detail * np.cos(v)
    if alphas[0] == alphas[1] == alphas[2]:
        coverage *= alphas[0] / 255
    else:
        coverage *= _three(alphas, u) / 255
    if np.array_equal(colors[0], colors[1]) and np.array_equal(colors[1], colors[2]):
        color = colors[0]
    else:
        color = _three(colors, u[..., None])
    dst[:] = np.rint(dst + coverage[..., None] * (color - dst)).clip(0, 255).astype(np.uint8)


def _tile(dst, left, top, ids, segments, style):
    x0, y0, dx, dy, length, du, u0, r0, dr, slope, cap0, cap1 = segments
    kind, seed, widths, colors, alphas, total = style
    h, w = dst.shape[:2]
    gx = (np.arange(w, dtype=np.float64) + left)[None, None, :]
    gy = (np.arange(h, dtype=np.float64) + top)[None, :, None]
    # 每批限制为约两万次距离计算，避免长笔或大画幅产生巨型广播数组。
    batch = max(1, 24576 // (h * w))
    best = None
    for first in range(0, len(ids), batch):
        j = ids[first:first + batch, None, None]
        ax, ay = gx - x0[j], gy - y0[j]
        proj = ax * dx[j] + ay * dy[j]
        side = ay * dx[j] - ax * dy[j]
        # 线性变半径圆盘包络：最深覆盖点不一定是垂足。
        if np.any(dr[j]):
            pos = proj + slope[j] * np.abs(side)
            pos = np.where(dr[j] >= length[j], length[j], np.where(dr[j] <= -length[j], 0., pos))
        else:
            pos = proj
        pos = np.minimum(np.maximum(pos, 0.), length[j])
        t = pos / np.maximum(length[j], 1e-12)
        r = r0[j] + dr[j] * t
        d = np.hypot(side, proj - pos)
        depth = r - d
        if kind == 'flat':
            depth = np.minimum(depth, np.where(cap0[j], proj + 0.18 * r, np.inf))
            depth = np.minimum(depth, np.where(cap1[j], length[j] - proj + 0.18 * r, np.inf))
        elif kind == 'filbert':
            outside = np.maximum(-proj, proj - length[j])
            depth = np.minimum(depth, r - np.hypot(side, np.maximum(outside, 0) * 1.24))
        # 先合并整个笔画，再合成。交叠段及回折不会重复加深。
        if len(j) == 1:
            vals = (depth[0], d[0], side[0], r[0], (u0[j] + du[j] * t)[0])
        else:
            idx = depth.argmax(axis=0)[None, :, :]
            vals = tuple(np.take_along_axis(a, idx, axis=0)[0] for a in
                         (depth, d, side, r, u0[j] + du[j] * t))
        if best is None:
            best = vals
        else:
            better = vals[0] > best[0]
            best = tuple(np.where(better, a, b) for a, b in zip(vals, best))
    depth, d, side, radius, u = best
    coverage = np.minimum(np.clip(depth + 0.5, 0., 1.), 2 * radius)
    if total == 0:
        coverage = np.minimum(coverage, np.pi * radius * radius)
    _paint(dst, d, side, radius, u, coverage, kind, seed, widths, colors, alphas, total)


def draw_patch(canvas: np.ndarray, stroke: dict, long_side: int, origin=(0, 0), fraction: float = 1.0) -> None:
    """仅修改局部 RGB 数组；origin 为该数组左上像素在完整画幅中的 (x,y)。"""
    if not math.isfinite(fraction):
        raise ValueError('笔画比例必须是有限数')
    if fraction <= 0 or not max(stroke['a']) or not max(stroke['w']):
        return
    fraction = min(1., fraction)
    xy, arc = _geometry(tuple(map(tuple, stroke['g'])), long_side)
    widths = np.asarray(stroke['w'], dtype=np.float64) * (long_side / _SCALE)
    xy, u, total = _crop_centerline(xy, arc, fraction, widths[1] * 2 != widths[0] + widths[2])
    radii = _three(widths, u) * 0.5
    centers = xy - origin
    x0, y0 = centers[:-1].T
    vx, vy = np.diff(centers, axis=0).T
    length = np.hypot(vx, vy)
    nz = length > 1e-12
    dx = np.divide(vx, length, out=np.ones_like(vx), where=nz)
    dy = np.divide(vy, length, out=np.zeros_like(vy), where=nz)
    dr = np.diff(radii)
    ratio = np.divide(dr, length, out=np.zeros_like(dr), where=nz).clip(-0.999999, 0.999999)
    slope = ratio / np.sqrt(1 - ratio * ratio)
    ids = np.arange(len(length))
    segs = (x0, y0, dx, dy, length, np.diff(u), u[:-1], radii[:-1], dr, slope, ids == 0, ids == len(ids) - 1)
    style = (stroke['b'], stroke['s'], widths, np.asarray(stroke['c'], dtype=np.float64), stroke['a'], total)
    h, w = canvas.shape[:2]
    margin = np.maximum(radii[1:], radii[:-1]) + 0.5
    lx = np.ceil(np.minimum(x0, x0 + vx) - margin).clip(0, w).astype(np.int64)
    ty = np.ceil(np.minimum(y0, y0 + vy) - margin).clip(0, h).astype(np.int64)
    rx = (np.floor(np.maximum(x0, x0 + vx) + margin) + 1).clip(0, w).astype(np.int64)
    by = (np.floor(np.maximum(y0, y0 + vy) + margin) + 1).clip(0, h).astype(np.int64)
    top0, bottom0, left0, right0 = int(ty.min()), int(by.max()), int(lx.min()), int(rx.max())
    if right0 <= left0 or bottom0 <= top0:
        return
    if right0 - left0 <= _TILE and bottom0 - top0 <= _TILE:
        _tile(canvas[top0:bottom0, left0:right0], left0, top0, ids, segs, style)
        return
    for top in range(top0, bottom0, _TILE):
        bottom = min(top + _TILE, bottom0)
        row = ids[(ty < bottom) & (by > top) & (rx > lx)]
        if not len(row):
            continue
        # 按当前行带再裁长斜线，窄笔的工作量不随外接矩形面积增长。
        ya = top - 0.5 - margin[row] - y0[row]
        yb = bottom - 0.5 + margin[row] - y0[row]
        vertical = vy[row] != 0
        ta = np.divide(ya, vy[row], out=np.zeros_like(ya), where=vertical).clip(0, 1)
        tb = np.divide(yb, vy[row], out=np.ones_like(yb), where=vertical).clip(0, 1)
        a, b = x0[row] + ta * vx[row], x0[row] + tb * vx[row]
        low = np.maximum(lx[row], np.ceil(np.minimum(a, b) - margin[row]).astype(np.int64))
        high = np.minimum(rx[row], (np.floor(np.maximum(a, b) + margin[row]) + 1).astype(np.int64))
        for left in range(int(low.min()), int(high.max()), _TILE):
            right = min(left + _TILE, int(high.max()))
            hit = row[(low < right) & (high > left)]
            if len(hit):
                _tile(canvas[top:bottom, left:right], left, top, hit, segs, style)


def draw(canvas: np.ndarray, stroke: dict, fraction: float = 1.0) -> None:
    """在全画幅坐标中绘制一笔的弧长前缀；预览须从该笔之前的底图重画。"""
    draw_patch(canvas, stroke, max(canvas.shape[:2]), fraction=fraction)


def render(doc, long_side: int) -> np.ndarray:
    out = paper(doc, long_side)
    for stroke in doc['strokes']:
        draw(out, stroke)
    return out
