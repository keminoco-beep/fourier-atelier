"""生成独立的静物输入《青釉与秋梨》；不导入绘画或回放引擎。"""

from pathlib import Path

import numpy as np
from PIL import Image


WIDTH, HEIGHT, SCALE = 512, 384, 2


def profile(h, knots, values):
    """保形三次插值，同时返回斜率以供曲面法线计算。"""
    knots, values = np.asarray(knots), np.asarray(values)
    delta = np.diff(values) / np.diff(knots)
    slopes = np.zeros(len(knots))
    slopes[0], slopes[-1] = delta[0], delta[-1]
    for i, (a, b) in enumerate(zip(delta[:-1], delta[1:]), 1):
        if a * b > 0:
            slopes[i] = 2 * a * b / (a + b)
    k = np.searchsorted(knots[1:-1], h).clip(0, len(knots) - 2)
    step = knots[k + 1] - knots[k]
    t = np.clip((h - knots[k]) / step, 0, 1)
    a, b = values[k], values[k + 1]
    m, n = slopes[k] * step, slopes[k + 1] * step
    u, v = 3 * (b - a) - 2 * m - n, 2 * (a - b) + m + n
    return a + t * (m + t * (u + t * v)), (m + t * (2 * u + 3 * v * t)) / step


def make_reference():
    rng = np.random.default_rng(317)
    shape = (HEIGHT * SCALE, WIDTH * SCALE)
    y, x = (np.arange(n, dtype=np.float32) / SCALE + 0.5 / SCALE for n in shape)
    x, y = np.meshgrid(x, y)

    def noise(spacing):
        n = rng.normal(0, 1, (max(3, int(HEIGHT / spacing)), max(3, int(WIDTH / spacing)))).astype('float32')
        return np.asarray(Image.fromarray(n).resize(shape[::-1], Image.Resampling.BICUBIC))

    broad, mottled, fine = noise(65), noise(11), noise(2.3)
    grain = rng.normal(0, 1, shape).astype('float32')

    def tint(rgb, amount):
        return np.array(rgb, dtype=np.float32) * amount[..., None]

    def mix(a, b, t):
        return a + (b - a) * np.clip(t, 0, 1)[..., None]

    def gaussian(cx, cy, rx, ry, skew=0):
        return np.exp(-((x - cx) / rx) ** 2 - ((y - cy - skew * (x - cx)) / ry) ** 2)

    window = gaussian(58, 66, 271, 223, -.24)
    wall = mix(np.array([49, 67, 68]), np.array([149, 160, 143]), window * .88 + .045 * broad)
    wall += (1.6 * mottled + .7 * fine + .8 * grain)[..., None]
    horizon = 207 + .037 * (x - 256)
    boards = .85 + .22 * gaussian(88, 248, 320, 185) + .035 * broad
    boards -= .13 * np.exp(-np.maximum(y - horizon, 0) / 21)
    wood = tint([163, 113, 78], boards)
    fiber = np.sin(y * 1.6 - .035 * x + .7 * np.sin(.018 * x) + .28 * mottled)
    wood += (1.15 * fiber + 1.45 * fine + 1.3 * mottled + grain)[..., None]
    for v in (262, 333):
        d = y - v - .038 * (x - 256) - 1.3 * np.sin(.012 * x)
        wood -= tint([13, 11, 9], np.exp(-(d / .65) ** 2) * (.7 + .15 * mottled))
    canvas = mix(wall, wood, np.clip((y - horizon + 1.4) / 2.8, 0, 1))

    def shadow(cx, cy, sx, sy, strength, skew=-.11):
        nonlocal canvas
        cover = gaussian(cx, cy, sx, sy, skew) * strength
        canvas = mix(canvas, canvas * [.44, .45, .49], cover)

    shadow(359, 274, 90, 13, .75)
    shadow(316, 278, 36, 3, .98)
    shadow(185, 282, 66, 11, .68)
    shadow(154, 284, 23, 3.5, .96)
    shadow(262, 310, 54, 9, .74)
    shadow(236, 317, 19, 2.6, .96)

    def tube(points, widths, color, ceramic=False):
        nonlocal canvas
        points = np.asarray(points, dtype=float)
        u = np.linspace(0, 1, 44)[:, None]
        pts = (1-u)**3*points[0] + 3*(1-u)**2*u*points[1] + 3*(1-u)*u**2*points[2] + u**3*points[3]
        x0 = max(0, int((pts[:, 0].min() - max(widths) - 2) * SCALE))
        x1 = min(shape[1], int((pts[:, 0].max() + max(widths) + 2) * SCALE))
        y0 = max(0, int((pts[:, 1].min() - max(widths) - 2) * SCALE))
        y1 = min(shape[0], int((pts[:, 1].max() + max(widths) + 2) * SCALE))
        sl = np.s_[y0:y1, x0:x1]
        xx, yy = x[sl], y[sl]
        best = np.full_like(xx, np.inf)
        nx, ny = np.zeros_like(xx), np.zeros_like(xx)
        for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            dx, dy = b - a
            q = np.clip(((xx-a[0])*dx + (yy-a[1])*dy) / (dx*dx + dy*dy), 0, 1)
            rr = np.interp((i+q)/(len(pts)-1), [0, .45, 1], widths)
            ox, oy = (xx-a[0]-q*dx)/rr, (yy-a[1]-q*dy)/rr
            d = ox**2 + oy**2
            closer = d < best
            nx, ny, best = np.where(closer, ox, nx), np.where(closer, oy, ny), np.minimum(best, d)
        nz = np.sqrt(np.maximum(0, 1-best))
        lit = np.maximum(0, -.60*nx - .72*ny + .34*nz)
        paint = tint(color, .57 + .49*lit + .07*nz)
        if ceramic:
            paint += tint([33, 35, 29], np.maximum(0, -.38*nx - .46*ny + .80*nz)**17)
        paint += (1.3 * fine[sl] + grain[sl])[..., None]
        canvas[sl] = np.where((best <= 1)[..., None], paint, canvas[sl])

    tube([(332, 120), (422, 81), (425, 179), (360, 207)], (9, 8.4, 12), [156, 173, 155], True)
    tilt_s = .205
    tilt_c = np.sqrt(1 - tilt_s ** 2)

    def vessel(cx, cy, angle, heights, radii, lean, kind):
        height, radius = heights[-1], max(radii)
        bound = int(height + radius + 5)
        sl = np.s_[max(0, int((cy-bound)*SCALE)):min(shape[0], int((cy+radius+5)*SCALE)),
                   max(0, int((cx-bound)*SCALE)):min(shape[1], int((cx+bound)*SCALE))]
        dx, dy = x[sl]-cx, y[sl]-cy
        ca, sa = np.cos(angle), np.sin(angle)
        xx, yy = ca*dx + sa*dy, -sa*dx + ca*dy
        # 正交射线遇到回转体的最前交点；查表仅用来加速半径查询。
        levels = np.linspace(0, height, int(height*8)+1)
        radius_at, deriv_at = profile(levels, heights, radii)
        def intersects(z):
            h = (z*tilt_s - yy) / tilt_c
            rr = np.interp(h, levels, radius_at)
            return (h >= 0) & (h <= height) & ((xx-lean*(h/height)**2)**2 + z**2 <= rr**2)
        front = np.full(xx.shape, -radius-1, dtype=np.float32)
        step = 2 * (radius+1) / 100
        for z in np.linspace(-radius-1, radius+1, 101):
            front = np.where(intersects(z), z, front)
        hit = front > -radius-1
        lo, hi = front, front + step
        for _ in range(7):
            mid = (lo+hi)/2
            inside = intersects(mid)
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        z = lo
        h = np.clip((z*tilt_s - yy)/tilt_c, 0, height)
        rr = np.interp(h, levels, radius_at)
        nx, nz = xx-lean*(h/height)**2, z
        ny = -rr*np.interp(h, levels, deriv_at) - nx*2*lean*h/height**2
        mag = np.sqrt(nx**2 + ny**2 + nz**2).clip(.001)
        nx, ny, nz = nx/mag, ny/mag, nz/mag
        # 从局部轴变换到屏幕的右、上以及朝向观察者的三个方向。
        up, eye = ny*tilt_c - nz*tilt_s, ny*tilt_s + nz*tilt_c
        right, up = ca*nx + sa*up, -sa*nx + ca*up
        light = np.maximum(0, -.63*right + .65*up + .425*eye)
        half = np.maximum(0, -.373*right + .385*up + .844*eye)
        var = .95*mottled[sl] + .56*fine[sl]
        warm = np.maximum(0, .64*right - .68*up + .25*eye)
        if kind == 'jug':
            rgb = tint([169, 185, 164], .60 + .41*light + .048*eye)
            rgb += tint([18, 9, 2], warm) + tint([40, 43, 41], half**18)
            rings = np.zeros_like(h)
            for center, width, alpha in [(8, 3.3, .76), (12, .8, .6), (137, 1.1, .82), (141, .7, .66), (188, 2.8, .84)]:
                rings += alpha*np.exp(-((h-center-.32*np.sin(3*nx)-.22*var)/width)**2)
            rgb = mix(rgb, tint([57, 91, 89], .68 + .45*light), rings)
            rgb += (1.7*var + np.sin(1.25*h + .6*var)*.8 + grain[sl])[..., None]
        else:
            blush = np.clip(.25 + .64*nx - .13*h/height + .13*mottled[sl], 0, .9)
            if kind == 'green':
                skin = mix(np.array([186, 179, 69]), np.array([200, 136, 75]), blush)
            else:
                skin = mix(np.array([193, 156, 75]), np.array([176, 99, 58]), blush)
            rgb = skin * (.57 + .45*light + .045*eye)[..., None]
            rgb += tint([20, 12, 3], warm) + tint([29, 28, 19], half**13)
            freckles = np.maximum(0, fine[sl] - 1.1) * 11 + (grain[sl] > 1.1)*9
            rgb += (2*var + grain[sl] - freckles)[..., None]
        canvas[sl] = np.where(hit[..., None], rgb, canvas[sl])

    vessel(315, 274, 0, [0, 3, 9, 22, 48, 82, 105, 124, 146, 161, 178, 187, 190],
           [31, 36, 36, 43, 52, 55, 53, 46, 29, 20, 19, 23, 22], -6, 'jug')
    lip_y = 274 - 190*tilt_c
    rim = ((x-309)/22)**2 + ((y-lip_y)/(22*tilt_s))**2
    cavity = tint([67, 76, 63], .78 + .22*np.clip((x-288)/44, 0, 1))
    cavity += tint([65, 53, 32], np.clip((lip_y-y)/4.5, 0, 1))
    lip = mix(tint([181, 191, 165], .96 - .12*np.clip((x-309)/22, -1, 1)), cavity, np.clip((.88-rim)*9, 0, 1))
    canvas = np.where((rim < 1)[..., None], lip, canvas)

    tube([(145, 168), (143, 162), (146, 153), (140, 148)], (2.9, 2.2, 1.7), [98, 79, 52])
    vessel(153, 283, -.035, [0, 3, 10, 22, 40, 57, 75, 96, 111, 118, 121],
           [9, 20, 31, 40, 42, 38, 28, 18, 13, 8, 1.4], -4, 'green')
    angle = .84
    tip = (217 + 79*tilt_c*np.sin(angle), 306 - 79*tilt_c*np.cos(angle))
    tx, ty = tip
    tube([(tx-2, ty+1), (tx+4, ty-2), (tx+9, ty-6), (tx+11, ty-11)], (2.3, 1.7, 1.35), [86, 66, 44])
    vessel(217, 306, angle, [0, 3, 12, 25, 38, 55, 66, 76, 79],
           [7, 17, 26, 29, 26, 16, 12, 8, 1], 0, 'russet')
    return Image.fromarray(np.clip(canvas, 0, 255).round().astype('uint8')).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


if __name__ == '__main__':
    make_reference().save(Path(__file__).with_name('still-life.png'))
