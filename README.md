# Fourier Atelier / 傅里叶画室

把一张参考图**只用手绘笔触**重新画一遍：每一笔是一条二维傅里叶余弦级数曲线，带宽度、压力、颜色与落笔顺序。
不调用任何文生图模型，不上传图片，可完全离线运行。

> **版本 1.1.0**（引擎 `atelier-fourier/1`）｜Python ≥ 3.10｜Windows / macOS / Linux
> 授权：**Proprietary / All Rights Reserved**（见 [`LICENSE`](LICENSE)）

![示例：青釉与秋梨](examples/result/painting.png)

*`examples/result/` 是对 `examples/still-life.png` 的真实输出（1.1.0 重跑）：3531 笔，RGB MAE 2.027，PSNR 39.551 dB，亮度 SSIM 0.95831 —— 画面里没有一个像素是从原图贴回来的。*

---

## 它做什么

给你一张插画、照片或线稿，`paint` 会规划出一份**有序笔谱**，然后用这份笔谱重绘 PNG、导出作画视频。

| 阶段 | 做什么 |
|---|---|
| 分析 | 透明像素合成到白纸、处理 EXIF；用缩略图求连通颜色区域、颜色梯度、结构张量切向 |
| 铺底 / 搭形 / 转面 / 刻画 / 收笔 | 五轮迭代，每轮集中画相邻且色调接近的区域，区域内优先补当前误差最大的位置 |
| 细节层 | `standard` / `fine` 在目标尺度重放底画，再用独立的细节网格顺形补色、勾线、画微部 |
| 验收 | 从独立笔谱重新绘制并与原图逐项比对，输出 `metrics.json` / `report.txt` |

**笔刷行为**：大色面优先平刷（flat），圆舌塑形（filbert），鬃毛留纤维纹（bristle），柔罩叠色（glaze），尖线笔只给狭窄边界（liner）。
每一笔先在当前画布上试画，比较覆盖区域的局部平方误差，**不改善的笔会被撤回**——所有修正在规划期完成，导出阶段只认笔谱。

**它做不到**：照片级保真、文字生图、跨引擎版本回放、不同 NumPy/Pillow 版本间的逐字节复现。

---

## 安装

```bash
cd atelier          # 本仓库根目录
python -m pip install .
```

依赖只有三个：`numpy`、`Pillow`、`imageio-ffmpeg`（仅在导出视频时需要）。
`tested-environment.txt` 记录了产出参考结果的确切版本（CPython 3.14.0 / numpy 2.5.1 / Pillow 13.0.0 / imageio-ffmpeg 0.8.1）；
需要精确复现时请使用相同版本。

不安装也能用：直接在工程目录执行 `python -m atelier_fourier` 即可。

**桌面界面**（需要 Python 自带的 Tk）：

```bash
python -m atelier_fourier gui
# Windows 也可以直接双击启动
start_atelier.pyw
```

---

## 快速开始

```bash
# 画一张（standard，512 长边，同时导出作画视频）
python -m atelier_fourier paint examples/still-life.png -o my-painting \
    --quality standard --resolution 512 --seed 7 --video

# 从笔谱重新渲染成更大的 PNG
python -m atelier_fourier render my-painting/painting.fpaint.gz -o large.png --resolution 1600

# 另外导出一段流程视频
python -m atelier_fourier video my-painting/painting.fpaint.gz -o process.mp4 \
    --resolution 640 --seconds 24 --fps 24

# 跑测试
python -m unittest discover -s tests -v
```

Python 接口：

```python
from atelier_fourier import paint
metrics = paint('input.png', 'my-painting', quality='standard', seed=7, resolution=640)
```

**ComfyUI**：用 ComfyUI 自己的 Python 执行 `python -m pip install <本仓库路径>`，
把 `comfy_node/` 整个复制到 `ComfyUI/custom_nodes/atelier_fourier_node`，重启后在节点列表搜索“傅里叶”。
输出端口给出重绘 IMAGE 与笔谱路径，可直接接“导出 MP4”节点。

---

## 输出内容

| 文件 | 说明 |
|---|---|
| `painting.fpaint.gz` | **主作品**：gzip 压缩的 JSON，自含几何、颜色与顺序，可单独复制，不需要原图 |
| `painting.png` | 完成态 |
| `metrics.json` / `report.txt` | 机器可读 / 人可读的测量单 |
| `painting.mp4` | `--video` 时额外生成，无损 RGB |

重复写入同一输出目录会替换同名结果，建议每幅作品使用新目录。

---

## 参数与边界

| 参数 | 取值 | 说明 |
|---|---|---|
| `--quality` | `draft` / `standard` / `fine` | 决定笔数预算与笔刷宽度下限；`draft` 跳过细节层 |
| `--resolution` | 正整数（paint / render 上限 8192） | 输出长边；`standard`/`fine` 同时作为细节分析目标，且不会超采样原图 |
| `--seed` | 0 – 4294967295 | 同种子 + 同版本 + 同环境 → 可复验的过程 |
| `--seconds` / `--fps` | 正数 / 1 – 120 | 视频时长与帧率 |

**视频导出**不再按“宽 × 高 × 帧数”的总量拒绝，也没有 600 秒 / 14,400 帧上限；
改为按**单帧**大小估算工作内存（补边每像素预留 24 字节，预算 1 GiB）。
奇数边长在右/下补 1 个白像素，不缩放画面。运行前与编码过程中都会检查剩余磁盘，
逐帧写入临时分片 MP4，**只有成功才替换目标文件**。超长视频仍然需要相应的时间和磁盘。

细节网格按画幅比例限制在约 150 万 / 800 万像素，因此全高清竖图可以在 `fine` 下用原尺寸，
而 8192 的大正方图并不等于做了 6700 万像素级规划。

---

## 笔谱格式

`format=atelier-fourier/1`，`engine=1.0`。`size` 是原图像素宽高，`paper` 是纸色，
`strokes` 数组的**顺序即落笔顺序**。

笔的中心线为二维实傅里叶余弦级数 `z(t) = Σ g[k] · cos(kπt)`，`t ∈ [0,1]`；
沿起、中、收分别保存全宽、RGB 与颜料覆盖量。宽度同时受边界余量和压力曲线影响，
笔腹带色、笔尾会带走上一段颜色。半透明叠色是数字近似，不是流体或物理颜料仿真。

格式独立于旧 FBS 工程，**不能读取旧 `.fbs`**。做行为变更应分配新的引擎版本、
保留本版回放器与样例笔谱，不要静默改写已有作品。

---

## 相似度与“拟人的过程”是两个目标

`metrics.json` 中的 RGB MAE、RMSE、PSNR 按最终输出尺寸计算，并分列平坦区与边缘区；
亮度 SSIM 是不重叠 8×8 小窗，**不等同于**常见库的高斯 SSIM。

没有一项像素指标能证明“人眼无法区分”。建议另外检查高光、细轮廓、低对比纹理，
以及过程是否像先读整幅再动笔 —— 那才是这套东西想做的事。

---

## 仓库结构

```
atelier/
├── atelier_fourier/     绘图引擎
│   ├── vision.py        参考图读取、缩放、梯度与结构张量
│   ├── planner.py       五轮笔触规划、笔刷选择、试笔判据
│   ├── detail.py        目标尺度重放与细节网格
│   ├── render.py        胶囊光栅化与纸色
│   ├── model.py         笔谱序列化 / 校验 / 回放
│   ├── metrics.py       分区测量与 SSIM
│   ├── video.py         流式无损 MP4 导出
│   ├── pipeline.py      端到端编排
│   ├── gui.py           Tkinter 界面
│   └── __main__.py      CLI
├── comfy_node/          ComfyUI 自定义节点
├── examples/            合成输入、生成脚本、真实输出
│   ├── result/          1.1.0 的真实输出（每次发版重跑）
│   └── frozen-v1/       1.0.0 的冻结产物，test_v1 用它守住回放契约
├── tests/               34 项单元/回归测试
├── 使用说明.txt          面向用户的中文说明
└── pyproject.toml
```

---

## 已知限制（诚实清单）

- 复杂人物与场景的还原远达不到扩散模型的水准；当前适合插画、线稿、静物、图标。
- 重绘旧笔谱只能放大旧笔迹；要恢复丢失的细节必须对原图重新 `paint`。
- 大工程的笔谱含有较多小型 Python 对象，规划期内存占用会显著上升。
- `draft` 不含细节层，缩小观看尚可，放大后笔触会明显变粗。
- 不做 alpha 保留，输出恒为白纸。

---

## 联系

赞助、合作或定制开发：**keminoco@outlook.com**
