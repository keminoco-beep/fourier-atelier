"""命令行入口：python -m atelier_fourier。"""

import argparse
from pathlib import Path
import sys

from .video import (DEFAULT_FPS, DEFAULT_RESOLUTION, DEFAULT_SECONDS, MAX_FPS, MAX_RESOLUTION,
                    check_resolution, export_video, ffmpeg_executable, frame_count, preflight_video)


QUALITIES = ("draft", "standard", "fine")


def _parser():
    parser = argparse.ArgumentParser(prog="python -m atelier_fourier", description="傅里叶绘画工作室")
    subs = parser.add_subparsers(dest="command", required=True)
    for name, desc in (("paint", "将参考图绘制成工程"), ("render", "从工程重绘 PNG"), ("video", "从工程导出 MP4")):
        cmd = subs.add_parser(name, help=desc, description=desc)
        cmd.add_argument("input", type=Path, metavar="INPUT")
        cmd.add_argument("-o", "--output", required=True, type=Path, metavar="DIR" if name == "paint" else "MP4" if name == "video" else "PNG", help="输出目录" if name == "paint" else "输出文件")
        cmd.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION, help=f"输出长边 1–{MAX_RESOLUTION} 像素（默认 %(default)s；视频另受单帧内存预算限制）")
        if name == "paint":
            cmd.add_argument("--quality", choices=QUALITIES, default="standard")
            cmd.add_argument("--seed", type=int, default=7)
            cmd.add_argument("--video", action="store_true", help="同时生成 painting.mp4")
        if name in ("paint", "video"):
            cmd.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="正数秒，可含小数（默认 %(default)s）")
            cmd.add_argument("--fps", type=int, default=DEFAULT_FPS, help=f"视频帧率 1–{MAX_FPS}（默认 %(default)s）")
    subs.add_parser("gui", help="打开本地绘画界面")
    return parser


def _run(args):
    if args.command == "gui":
        from .gui import main as open_gui

        open_gui()
        return

    check_resolution(args.resolution)
    if not args.input.is_file():
        raise ValueError(f"找不到输入文件：{args.input}")
    if args.command == "paint" and not args.video:
        frame_count(args.resolution, args.seconds, args.fps)
    if args.command == "paint":
        from PIL import Image

        if not 0 <= args.seed <= 2**32 - 1:
            raise ValueError("随机种子须为 0 至 4294967295 的整数")
        if args.output.exists() and not args.output.is_dir():
            raise ValueError("绘画输出必须是目录")
        output_names = ["painting.png", "painting.fpaint.gz", "metrics.json", "report.txt"]
        if args.video:
            output_names.append("painting.mp4")
        if args.input.resolve() in {(args.output / name).resolve() for name in output_names}:
            raise ValueError("输出会覆盖参考图，请指定其他输出目录")
        with Image.open(args.input) as image:
            w, h = image.size
            if w * h > 40_000_000:
                raise ValueError("参考图超过 4000 万像素；请先缩小图片")
        if args.video:
            preflight_video((w, h), args.output / "painting.mp4", resolution=args.resolution, seconds=args.seconds, fps=args.fps)
            ffmpeg_executable()
        from .pipeline import paint

        previous = None

        def progress(stage, ratio):
            nonlocal previous
            state = (stage, round(ratio * 100))
            if state != previous:
                print(f"{stage} {state[1]}%", file=sys.stderr, flush=True)
                previous = state

        paint(args.input, args.output, quality=args.quality, seed=args.seed, resolution=args.resolution, progress=progress)
        if args.video:
            from .model import load

            export_video(load(args.output / "painting.fpaint.gz"), args.output / "painting.mp4", resolution=args.resolution, seconds=args.seconds, fps=args.fps)
    else:
        suffix = ".png" if args.command == "render" else ".mp4"
        if args.output.suffix.lower() != suffix or args.output.is_dir():
            raise ValueError(f"输出须为 {suffix} 文件")
        if args.input.resolve() == args.output.resolve():
            raise ValueError("输入与输出不能指向同一文件")
        from .model import load

        doc = load(args.input)
        if args.command == "render":
            from PIL import Image
            from .render import render

            args.output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(render(doc, args.resolution)).save(args.output, format="PNG")
        else:
            export_video(doc, args.output, resolution=args.resolution, seconds=args.seconds, fps=args.fps)
    print(args.output.resolve())


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except KeyboardInterrupt:
        print("操作已中断", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
