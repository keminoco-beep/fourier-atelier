"""在实际导出尺寸上测量，不修改成图。"""
import math
from collections import Counter

import numpy as np
from PIL import Image

from .planner import STAGES
from .vision import derivative, resized


_STRIP_ROWS = 64  # 8 的倍数，原生 SSIM 窗格不跨条带。
_LUMA = np.array([.2126, .7152, .0722], np.float32)


def _strips(ref):
    for top in range(0, ref.height, _STRIP_ROWS):
        bottom = min(top + _STRIP_ROWS, ref.height)
        start, stop = max(0, top - 1), min(ref.height, bottom + 1)
        rgb = np.asarray(ref.crop((0, start, ref.width, stop)))
        yield top, bottom, rgb, slice(top - start, bottom - start), slice(start, stop)


def _gradient(rgb, core):
    # 内部条带的首末行也用中心差分；只有真正的画布边界用单侧差分。
    lum = np.asarray(rgb, dtype=np.float32) @ _LUMA
    return np.hypot(derivative(lum, 1)[core], derivative(lum, 0)[core])


def _edge_threshold(ref):
    # 非负 float32 的位模式与数值同序。先按高 16 位定位 P85 两个秩，
    # 再仅细分命中的桶，精确线性插值，无需保存全图梯度或采样估计。
    counts = np.zeros(65536, np.int64)
    for _, _, rgb, core, _ in _strips(ref):
        bits = _gradient(rgb, core).view(np.uint32)
        counts += np.bincount((bits >> 16).ravel(), minlength=65536)
    position = .85 * (ref.width * ref.height - 1)
    ranks = [math.floor(position), math.ceil(position)]
    cumulative = counts.cumsum()
    buckets = cumulative.searchsorted(ranks, side='right')
    fine = {int(b): np.zeros(65536, np.int64) for b in buckets}
    for _, _, rgb, core, _ in _strips(ref):
        bits = _gradient(rgb, core).view(np.uint32)
        upper = bits >> 16
        for bucket, hist in fine.items():
            lower = bits[upper == bucket] & 0xffff
            hist += np.bincount(lower, minlength=65536)
    values = []
    for rank, bucket in zip(ranks, buckets):
        within = rank - (cumulative[bucket] - counts[bucket])
        low = fine[bucket].cumsum().searchsorted(within, side='right')
        values.append(np.uint32((int(bucket) << 16) | int(low)).view(np.float32))
    return max(6., float(np.quantile(values, position - ranks[0])))


def _ssim_blocks(ref_l, out_l):
    # 两个尺度均用 PIL 的 8 位 L、8×8 不重叠窗、总体方差和末行/末列复制。
    def windows(im):
        a = np.asarray(im, dtype=np.float64)
        h, w = a.shape
        if h % 8 or w % 8:
            a = np.pad(a, ((0, -h % 8), (0, -w % 8)), mode='edge')
        return a.reshape(a.shape[0] // 8, 8, a.shape[1] // 8, 8)

    x, y = windows(ref_l), windows(out_l)
    axes = (1, 3)
    mx, my = x.mean(axes, keepdims=True), y.mean(axes, keepdims=True)
    dx, dy = x - mx, y - my
    cov = (dx * dy).mean(axes, keepdims=True)
    var = (dx * dx + dy * dy).mean(axes, keepdims=True)
    scores = ((2 * mx * my + 6.5025) * (2 * cov + 58.5225)
              / ((mx * mx + my * my + 6.5025) * (var + 58.5225)))
    return float(scores.sum()), scores.size


def assess(original, painting, doc, size_bytes):
    h, w = painting.shape[:2]
    ref = original if original.size == (w, h) else original.resize((w, h), Image.Resampling.LANCZOS)
    threshold = _edge_threshold(ref)
    bx, by = (w + 19) // 20, (h + 19) // 20
    total = squared = inner = 0.
    top_sum = bottom_sum = left_sum = right_sum = 0.
    edge_n = flat_n = n_windows = 0
    edge_error = flat_error = edge_ref = edge_out = ssim_sum = 0.
    for top, bottom, rgb, core, halo in _strips(ref):
        ref_rgb, out_rgb = rgb[core], painting[top:bottom]
        delta = np.subtract(ref_rgb, out_rgb, dtype=np.float32)
        np.abs(delta, out=delta)
        total += delta.sum(dtype=np.float64)
        squared += np.square(delta).sum(dtype=np.float64)
        grad, other = _gradient(rgb, core), _gradient(painting[halo], core)
        edges, flat = grad >= threshold, grad < 2
        edge_n += np.count_nonzero(edges)
        flat_n += np.count_nonzero(flat)
        edge_error += delta[edges].sum(dtype=np.float64)
        flat_error += delta[flat].sum(dtype=np.float64)
        edge_ref += grad[edges].sum(dtype=np.float64)
        edge_out += other[edges].sum(dtype=np.float64)

        # 四边各含角点；外圈用全图减严格内区，使每个角点只算一次。
        top_rows = max(0, by - top)
        bottom_start = max(0, h - by - top)
        top_sum += delta[:top_rows].sum(dtype=np.float64)
        bottom_sum += delta[bottom_start:].sum(dtype=np.float64)
        left_sum += delta[:, :bx].sum(dtype=np.float64)
        right_sum += delta[:, w - bx:].sum(dtype=np.float64)
        inner += delta[top_rows:bottom_start, bx:w - bx].sum(dtype=np.float64)
        s, n = _ssim_blocks(Image.fromarray(ref_rgb).convert('L'), Image.fromarray(out_rgb).convert('L'))
        ssim_sum += s
        n_windows += n

    native_ssim = round(ssim_sum / n_windows, 5)
    side = min(640, max(w, h))
    grid_ssim = native_ssim
    if max(w, h) > side:
        x = resized(ref, side).convert('L')
        y = resized(Image.fromarray(painting), side).convert('L')
        s, n = _ssim_blocks(x, y)
        grid_ssim = round(s / n, 5)

    def mae(error, pixels):
        return round(float(error) / (3 * pixels), 3) if pixels else None

    pixels = w * h
    ring_pixels = pixels - max(0, w - 2 * bx) * max(0, h - 2 * by)
    mse = float(squared) / (3 * pixels)
    strokes, plan = doc['strokes'], doc['plan']
    stages = list(plan.get('stages', STAGES))
    counts = Counter(s['p'] for s in strokes)
    brushes = Counter(s['b'] for s in strokes)
    return {
        'metric_version': '2', 'input_px': list(original.size), 'output_px': [w, h],
        'analysis_px': plan['working_size'], 'underpaint_analysis_px': plan['working_size'],
        'detail_analysis_px': plan.get('detail_size'), 'plan_stages': stages,
        'stroke_count': len(strokes), 'fill_count': 0, 'score_bytes': size_bytes,
        'natural_duration_s': round(sum(s['dt'] for s in strokes) / 1000, 3),
        'rgb_mae': mae(total, pixels), 'rgb_rmse': round(math.sqrt(mse), 3),
        'psnr_db': round(10 * math.log10(255**2 / mse), 3) if mse else None, 'exact_match': mse == 0,
        'luma_ssim_block8': grid_ssim, 'ssim_evaluation_long_side': side,
        'native_luma_ssim_block8': native_ssim,
        'edge_rgb_mae': mae(edge_error, edge_n), 'flat_rgb_mae': mae(flat_error, flat_n),
        'edge_strength_ratio': round(float(edge_out / edge_ref), 4) if edge_n else None,
        'outer_5pct_rgb_mae': mae(total - inner, ring_pixels), 'border_band_px': {'x': bx, 'y': by},
        'side_5pct_rgb_mae': {'top': mae(top_sum, by * w), 'bottom': mae(bottom_sum, by * w),
                             'left': mae(left_sum, bx * h), 'right': mae(right_sum, bx * h)},
        'brush_counts': dict(sorted(brushes.items())), 'stage_counts': {name: counts[i] for i, name in enumerate(stages)},
    }


def report(m):
    psnr = '∞（完全一致）' if m['exact_match'] else str(m['psnr_db']) + ' dB'
    bands, sides = m['border_band_px'], m['side_5pct_rgb_mae']
    detail = m['detail_analysis_px'] if m['detail_analysis_px'] is not None else '未记录'
    return '\n'.join([
        '傅里叶画室 · 图生图测量单', '',
        f"原图 {m['input_px']}  |  铺底规划 {m['underpaint_analysis_px']}  |  细节规划 {detail}  |  成图 {m['output_px']}",
        f"{m['stroke_count']} 笔；0 个填色元素；压缩笔谱 {m['score_bytes']:,} 字节。",
        f"RGB MAE {m['rgb_mae']} / 255；PSNR {psnr}。",
        f"局部亮度 SSIM（8×8）：原生导出尺寸 {m['native_luma_ssim_block8']}；"
        f"兼容评估网格 {m['luma_ssim_block8']}（长边 {m['ssim_evaluation_long_side']} px，上限 640 px）。",
        f"边缘 RGB MAE {m['edge_rgb_mae']}；平坦区 RGB MAE {m['flat_rgb_mae']}（无对应区域时为 None）。",
        f"同屏外圈 5% RGB MAE {m['outer_5pct_rgb_mae']}（角点只计一次）；"
        f"上 {sides['top']}、下 {sides['bottom']}（各 {bands['y']} px），左 {sides['left']}、右 {sides['right']}（各 {bands['x']} px）。",
        '规划阶段：' + ' → '.join(m['plan_stages']), f"各阶段笔数：{m['stage_counts']}", f"各笔刷笔数：{m['brush_counts']}", '',
        'PSNR/SSIM 衡量相似度，不证明观众无法分辨；请结合原图、成图与录像观察取舍。',
        '白色是不着墨的纸。画稿不含参考图、区域填充、源图蒙版或结果修图。', '',
    ])
