"""ComfyUI 节点：在 ComfyUI 的 Python 环境中先安装 atelier_fourier 工程。"""

from pathlib import Path
import tempfile

try:
    from atelier_fourier import paint
    from atelier_fourier.video import (DEFAULT_FPS, DEFAULT_RESOLUTION, DEFAULT_SECONDS, MAX_ENCODER_FRAMES,
                                       MAX_FPS, MAX_RESOLUTION, check_resolution, export_video, frame_count)
except ModuleNotFoundError as exc:
    if exc.name == "atelier_fourier":
        raise RuntimeError("请在运行 ComfyUI 的 Python 环境执行 pip install -e <工程目录>") from exc
    raise


class AtelierFourierPaint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "quality": (["draft", "standard", "fine"], {"default": "standard"}),
            "seed": ("INT", {"default": 7, "min": 0, "max": 4294967295}),
            "resolution": ("INT", {"default": DEFAULT_RESOLUTION, "min": 1, "max": MAX_RESOLUTION}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("painting", "project_path")
    FUNCTION = "paint_image"
    CATEGORY = "image/atelier"
    OUTPUT_NODE = True

    def paint_image(self, image, quality="standard", seed=7, resolution=DEFAULT_RESOLUTION):
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
            raise ValueError("仅支持 batch=1 的 RGB IMAGE（形状 [1,H,W,3]）")
        if min(image.shape[1:3]) < 1 or image.shape[1] * image.shape[2] > 40_000_000:
            raise ValueError("参考图像素数须在 1 至 4000 万之间")
        check_resolution(resolution)
        if quality not in ("draft", "standard", "fine") or type(seed) is not int or not 0 <= seed <= 4294967295:
            raise ValueError("质量或随机种子无效")

        import folder_paths
        import numpy as np
        from PIL import Image
        import torch

        pixels = image[0].detach().to(device="cpu", dtype=torch.float32).numpy()
        source = Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))
        root = Path(folder_paths.get_output_directory())
        root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="atelier_fourier_", dir=root))
        paint(source, out, quality=quality, seed=seed, resolution=resolution)
        with Image.open(out / "painting.png") as img:
            painted = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(painted).unsqueeze(0), str((out / "painting.fpaint.gz").resolve())


class AtelierFourierVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "project_path": ("STRING", {"forceInput": True}),
            "resolution": ("INT", {"default": DEFAULT_RESOLUTION, "min": 1, "max": MAX_RESOLUTION}),
            "seconds": ("FLOAT", {"default": float(DEFAULT_SECONDS), "min": 0.0, "max": MAX_ENCODER_FRAMES, "step": 0.01}),
            "fps": ("INT", {"default": DEFAULT_FPS, "min": 1, "max": MAX_FPS}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "save_video"
    CATEGORY = "image/atelier"
    OUTPUT_NODE = True

    def save_video(self, project_path, resolution=DEFAULT_RESOLUTION, seconds=DEFAULT_SECONDS, fps=DEFAULT_FPS):
        import folder_paths
        from atelier_fourier.model import load

        frame_count(resolution, seconds, fps)
        doc = load(project_path)
        root = Path(folder_paths.get_output_directory())
        root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="atelier_fourier_", dir=root))
        try:
            dest = export_video(doc, out / "painting.mp4", resolution=resolution, seconds=seconds, fps=fps)
        except BaseException:
            out.rmdir()
            raise
        return (str(dest.resolve()),)


NODE_CLASS_MAPPINGS = {"AtelierFourierPaint": AtelierFourierPaint, "AtelierFourierVideo": AtelierFourierVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"AtelierFourierPaint": "傅里叶绘画工作室", "AtelierFourierVideo": "傅里叶绘画 · 导出 MP4"}
