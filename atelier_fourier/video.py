"""按工程笔画时间流式导出无损 RGB MP4。"""

import errno
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .render import draw, paper


DEFAULT_RESOLUTION, DEFAULT_SECONDS, DEFAULT_FPS = 640, 12, 24
MAX_RESOLUTION = 8192
MAX_FPS = 120
# x264 用有符号 int 记录帧序号；这不是按预计导出耗时设置的配额。
MAX_ENCODER_FRAMES = 2**31 - 1
# 按补边画幅每像素预留 24 字节：累计画布、预览、管道与单线程编码器工作帧。
FRAME_BUDGET_BYTES = 1024**3


def check_resolution(resolution):
    if type(resolution) is not int or not 1 <= resolution <= MAX_RESOLUTION:
        raise ValueError(f"长边分辨率须为 1 至 {MAX_RESOLUTION} 的整数")
    return resolution


def frame_count(resolution, seconds, fps):
    check_resolution(resolution)
    if type(fps) is not int or not 1 <= fps <= MAX_FPS:
        raise ValueError(f"帧率须为 1 至 {MAX_FPS} 的整数")
    if type(seconds) not in (int, float) or seconds <= 0 or (type(seconds) is float and not math.isfinite(seconds)):
        raise ValueError("时长须为大于 0 的有限数")
    if seconds * fps >= MAX_ENCODER_FRAMES + 0.5:
        raise ValueError("时长与帧率超出编码器的帧序号范围")
    return max(1, math.floor(seconds * fps + 0.5))


def _check_space(directory, width, height):
    # 无损压缩率由内容决定，不按所有原始帧的大小预占磁盘。
    reserve = 32 * 1024**2 + 2 * width * height * 3
    if shutil.disk_usage(directory).free < reserve:
        raise OSError(errno.ENOSPC, f"视频输出磁盘空间不足，至少需保留 {math.ceil(reserve / 1024**2)} MiB")


def preflight_video(size, path, *, resolution=DEFAULT_RESOLUTION, seconds=DEFAULT_SECONDS, fps=DEFAULT_FPS):
    """不分配画布、不创建文件；返回补边后的编码宽、高及实际帧数。"""
    count = frame_count(resolution, seconds, fps)
    w, h = size
    if type(w) is not int or type(h) is not int or min(w, h) <= 0:
        raise ValueError("画幅宽高须为正整数")
    scale = resolution / max(w, h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    width, height = w + w % 2, h + h % 2
    if width * height * 24 > FRAME_BUDGET_BYTES:
        raise ValueError("单帧工作内存预算不足；请降低分辨率（缩短时长不会减少单帧内存）")
    dest = Path(path)
    if dest.suffix.lower() != ".mp4" or dest.is_dir():
        raise ValueError("视频输出须为 .mp4 文件")
    directory = dest.parent
    while not directory.exists() and directory.parent != directory:
        directory = directory.parent
    if not directory.is_dir():
        raise ValueError("视频输出目录无效")
    _check_space(directory, width, height)
    return width, height, count


def ffmpeg_executable():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        executable = shutil.which("ffmpeg")
        if not executable:
            raise RuntimeError("未找到 FFmpeg；请安装 imageio-ffmpeg 或配置系统 ffmpeg") from None
        return executable


def export_video(doc, path, *, resolution=DEFAULT_RESOLUTION, seconds=DEFAULT_SECONDS, fps=DEFAULT_FPS):
    """首帧为纸面，末帧为完整画作；不足两帧时仅输出完整画作。"""
    dest = Path(path)
    width, height, count = preflight_video(doc["size"], dest, resolution=resolution, seconds=seconds, fps=fps)
    exe = ffmpeg_executable()
    strokes = doc["strokes"]
    ends = []
    elapsed = 0.0
    for stroke in strokes:
        dt = float(stroke["dt"])
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("笔画时长必须为非负有限数")
        elapsed += dt
        ends.append(elapsed)
    if not math.isfinite(elapsed):
        raise ValueError("累计笔画时长超限")
    if strokes and elapsed == 0:
        ends = range(1, len(strokes) + 1)
        elapsed = len(strokes)

    canvas = paper(doc, resolution)
    h, w = canvas.shape[:2]
    padding = (height, width) != (h, w)
    # 同一块连续缓冲既画未完成的笔，又容纳奇数边长的白色补边。
    buffer = np.full((height, width, 3), 255, np.uint8) if padding or (strokes and count > 2) else None
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".atelier-") as scratch:
        stage = Path(scratch) / "video.mp4"
        # 分片 MP4 限制封装器暂存的帧数据，不在结尾重写整条视频的样本表。
        cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-filter_threads", "1",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}", "-r", str(fps),
               "-probesize", "32", "-analyzeduration", "0", "-threads", "1", "-i", "pipe:0", "-an",
               "-c:v", "libx264rgb", "-crf", "0", "-preset", "ultrafast", "-threads", "1",
               "-x264-params", "rc-lookahead=0:sync-lookahead=0:bframes=0:ref=1", "-g", str(2 * fps),
               "-movflags", "+empty_moov+default_base_moof+frag_keyframe+skip_trailer",
               "-frag_size", str(8 * 1024**2), str(stage)]
        with tempfile.TemporaryFile(dir=scratch) as errors:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            try:
                index = 0
                next_check = time.monotonic() + 2
                for i in range(count):
                    if i and (i % 32 == 0 or time.monotonic() >= next_check):
                        _check_space(dest.parent, width, height)
                        next_check = time.monotonic() + 2
                    last = i == count - 1
                    target = elapsed if last else elapsed * (i / (count - 1))
                    fraction = 0.0
                    if i or last:
                        while index < len(strokes) and (last or ends[index] <= target):
                            draw(canvas, strokes[index])
                            index += 1
                        if index < len(strokes):
                            start = ends[index - 1] if index else 0.0
                            if target > start:
                                fraction = (target - start) / (ends[index] - start)
                    frame = canvas
                    if padding or fraction:
                        frame = buffer
                        frame[:h, :w] = canvas
                        if fraction:
                            draw(frame[:h, :w], strokes[index], fraction)
                    proc.stdin.write(memoryview(frame).cast("B"))
                proc.stdin.close()
                if proc.wait():
                    raise BrokenPipeError("FFmpeg 退出码非零")
            except BrokenPipeError as exc:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                errors.seek(0)
                detail = errors.read(4096).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FFmpeg 编码失败：{detail or exc}") from exc
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
        _check_space(dest.parent, width, height)
        os.replace(stage, dest)
    return dest
