"""本地 Tkinter 界面；计算在线程中运行，界面更新只在主线程进行。"""

import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import tempfile
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from .model import load
from .pipeline import paint
from .render import render
from .video import (DEFAULT_FPS, DEFAULT_RESOLUTION, DEFAULT_SECONDS, MAX_RESOLUTION,
                    check_resolution, export_video, frame_count)


class Studio:
    def __init__(self, root, workspace):
        self.root = root
        self.workspace = workspace
        self.source = self.project = None
        self.busy = False
        self.events = Queue()
        self.quality = tk.StringVar(value="standard")
        self.resolution = tk.StringVar(value=str(DEFAULT_RESOLUTION))
        self.seconds = tk.StringVar(value=str(DEFAULT_SECONDS))
        self.fps = tk.StringVar(value=str(DEFAULT_FPS))
        self.status = tk.StringVar(value="导入参考图开始绘制，或直接打开已有工程。")
        self.controls = []
        root.title("傅里叶绘画工作室")
        root.minsize(740, 420)
        body = ttk.Frame(root, padding=12)
        body.pack(fill="both", expand=True)
        actions = ttk.Frame(body)
        actions.pack(fill="x")
        for label, action, needs in (("导入参考图", self.open_source, None), ("开始绘制", self.paint_image, "source"),
                                     ("打开工程", self.open_project, None), ("另存工程", self.save_project, "project"),
                                     ("重绘 PNG", self.save_png, "project"), ("导出 MP4", self.save_video, "project")):
            btn = ttk.Button(actions, text=label, command=action)
            btn.pack(side="left", padx=(0, 5))
            self.controls.append((btn, needs, "normal"))
        settings = ttk.Frame(body, padding=(0, 10))
        settings.pack(fill="x")
        ttk.Label(settings, text="绘制质量").pack(side="left")
        quality = ttk.Combobox(settings, textvariable=self.quality, values=("draft", "standard", "fine"), state="readonly", width=9)
        quality.pack(side="left", padx=5)
        self.controls.append((quality, None, "readonly"))
        for label, var in ((f"长边像素（1–{MAX_RESOLUTION}）", self.resolution), ("视频秒数", self.seconds), ("帧率", self.fps)):
            ttk.Label(settings, text=label).pack(side="left", padx=(12, 3))
            entry = ttk.Entry(settings, textvariable=var, width=7)
            entry.pack(side="left")
            self.controls.append((entry, None, "normal"))
        compare = ttk.Frame(body)
        compare.pack(fill="both", expand=True)
        self.views = []
        for col, title in enumerate(("参考图", "绘制结果")):
            compare.columnconfigure(col, weight=1, uniform="views")
            group = ttk.LabelFrame(compare, text=title, padding=4)
            group.grid(row=0, column=col, sticky="nsew", padx=3)
            view = ttk.Label(group, text="暂无预览", anchor="center")
            view.pack(fill="both", expand=True)
            self.views.append(view)
        compare.rowconfigure(0, weight=1)
        self.bar = ttk.Progressbar(body, maximum=100)
        self.bar.pack(fill="x", pady=(8, 3))
        ttk.Label(body, textvariable=self.status, wraplength=700).pack(anchor="w")
        self.refresh()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(75, self.poll)

    def refresh(self):
        for widget, needs, normal in self.controls:
            enabled = not self.busy and (not needs or getattr(self, needs) is not None)
            widget.configure(state=normal if enabled else "disabled")

    def close(self):
        if self.busy:
            messagebox.showinfo("任务进行中", "请等待当前任务完成后关闭，以免丢失输出。", parent=self.root)
        else:
            self.root.destroy()

    def preview(self, index, image=None):
        view = self.views[index]
        if image is None:
            view.configure(image="", text="暂无预览")
            view.photo = None
        else:
            image.thumbnail((340, 320), Image.Resampling.LANCZOS)
            view.photo = ImageTk.PhotoImage(image)
            view.configure(image=view.photo, text="")

    def run(self, label, worker, done=None):
        self.busy = True
        self.refresh()
        self.status.set(label)
        self.bar.configure(mode="indeterminate", value=0)
        self.bar.start(12)

        def work():
            try:
                result = worker()
            except Exception as exc:
                self.events.put(("error", str(exc)))
            else:
                self.events.put(("done", (result, done)))

        Thread(target=work, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "progress":
                    stage, ratio = data
                    self.bar.stop()
                    self.bar.configure(mode="determinate", value=ratio * 100)
                    self.status.set(f"{stage} · {ratio:.0%}")
                else:
                    self.bar.stop()
                    self.bar.configure(mode="determinate", value=0 if kind == "error" else 100)
                    self.busy = False
                    if kind == "error":
                        self.status.set("任务失败，原有工作区保留。")
                        messagebox.showerror("操作失败", data, parent=self.root)
                    else:
                        result, done = data
                        self.status.set(done(result) if done else f"已导出：{result}")
                    self.refresh()
        except Empty:
            pass
        finally:
            self.root.after(75, self.poll)

    def options(self, video=False):
        try:
            resolution = check_resolution(int(self.resolution.get()))
            if not video:
                return {"resolution": resolution}
            seconds, fps = float(self.seconds.get()), int(self.fps.get())
            frame_count(resolution, seconds, fps)
            return {"resolution": resolution, "seconds": seconds, "fps": fps}
        except ValueError as exc:
            messagebox.showerror("参数无效", f"请检查长边像素、时长和帧率。\n{exc}", parent=self.root)
            return None

    def open_source(self):
        path = filedialog.askopenfilename(title="选择参考图", filetypes=[("图片", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"), ("所有文件", "*.*")])
        if not path:
            return

        def worker():
            with Image.open(path) as img:
                if img.width * img.height > 40_000_000:
                    raise ValueError("参考图超过 4000 万像素；请先缩小图片")
                img = ImageOps.exif_transpose(img)
                img.thumbnail((340, 320), Image.Resampling.LANCZOS)
                return img.convert("RGB")

        def done(image):
            self.source, self.project = Path(path), None
            self.preview(0, image)
            self.preview(1)
            return f"参考图：{path}"

        self.run("正在读取参考图…", worker, done)

    def paint_image(self):
        options = self.options()
        if options is None:
            return
        parent = filedialog.askdirectory(title="选择保存位置（会新建独立作品目录，不覆盖已有画作）", mustexist=True)
        if not parent:
            return
        source, quality = self.source, self.quality.get()

        def worker():
            out = Path(tempfile.mkdtemp(prefix="atelier-", dir=parent))
            paint(source, out, quality=quality, **options, progress=lambda s, p: self.events.put(("progress", (s, p))))
            with Image.open(out / "painting.png") as img:
                img.thumbnail((340, 320), Image.Resampling.LANCZOS)
                return out / "painting.fpaint.gz", img.convert("RGB")

        def done(result):
            self.project, image = result
            self.preview(1, image)
            return f"笔谱、成图和两份报告已保存：{self.project.parent}"

        self.run("正在绘制…", worker, done)

    def open_project(self):
        path = filedialog.askopenfilename(title="打开绘画工程", filetypes=[("绘画工程", "*.fpaint.gz"), ("所有文件", "*.*")])
        if not path:
            return

        def done(image):
            self.project, self.source = Path(path), None
            self.preview(0)
            self.preview(1, image)
            return f"工程：{path}"

        self.run("正在加载工程及预览…", lambda: Image.fromarray(render(load(Path(path)), 340)), done)

    def save_project(self):
        path = filedialog.asksaveasfilename(title="另存工程", defaultextension=".fpaint.gz", filetypes=[("绘画工程", "*.fpaint.gz")])
        if path and self.project.resolve() != Path(path).resolve():
            if not path.lower().endswith(".fpaint.gz"):
                messagebox.showerror("文件名无效", "工程文件名须以 .fpaint.gz 结尾。", parent=self.root)
                return
            project = self.project

            def worker():
                dest = Path(path)
                with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".atelier-") as tmp:
                    stage = Path(tmp) / "project.gz"
                    shutil.copyfile(project, stage)
                    os.replace(stage, dest)
                return path

            self.run("正在保存工程…", worker)

    def save_png(self):
        options = self.options()
        if options is None:
            return
        path = filedialog.asksaveasfilename(title="重绘为 PNG", defaultextension=".png", filetypes=[("PNG 图片", "*.png")])
        if not path:
            return
        if Path(path).suffix.lower() != ".png":
            messagebox.showerror("文件名无效", "图片文件名须以 .png 结尾。", parent=self.root)
            return
        project = self.project

        def worker():
            img = Image.fromarray(render(load(project), options["resolution"]))
            img.save(path, format="PNG")
            return img

        def done(image):
            self.preview(1, image)
            return f"已导出：{path}"

        self.run("正在按指定分辨率重绘…", worker, done)

    def save_video(self):
        options = self.options(video=True)
        if options is None:
            return
        path = filedialog.asksaveasfilename(title="导出视频", defaultextension=".mp4", filetypes=[("MP4 视频", "*.mp4")])
        if path:
            project = self.project
            self.run("正在编码视频…", lambda: export_video(load(project), path, **options))


def main():
    root = tk.Tk()
    with tempfile.TemporaryDirectory(prefix="atelier-") as workspace:
        Studio(root, workspace)
        root.mainloop()
