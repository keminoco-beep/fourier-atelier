# NOTICE

## 本项目代码与文档

`atelier_fourier/`、`comfy_node/`、`examples/`、`tests/`、以及本仓库所有文档，
版权归项目所有者，**Proprietary / All Rights Reserved**，详见 [`LICENSE`](LICENSE)。

## 运行时依赖（不随本仓库分发）

| 组件 | 许可 | 用途 |
|---|---|---|
| NumPy | BSD-3-Clause | 数值计算 / FFT |
| Pillow | HPND (PIL Software License) | 图像读写与缩放 |
| imageio-ffmpeg | BSD-2-Clause | 视频编码（仅导出 MP4 时需要） |
| Tk / tkinter | Python 许可 | 桌面界面（随 CPython 提供） |

## 示例资产

| 资产 | 来源 | 说明 |
|---|---|---|
| `examples/still-life.png` | 本项目原创合成 | 由 `examples/make_reference.py` 生成，与作画引擎完全独立 |
| `examples/result/*` | 本项目真实输出 | 对上述输入的实测结果，由本流水线生成 |

示例输出中的 `painting.mp4` 由 imageio-ffmpeg 提供的 FFmpeg 编码。
