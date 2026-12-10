"""Public offline image-to-score API. No file names or wall-clock times in the artifacts."""
import json
import os
import tempfile
from pathlib import Path
from PIL import Image
from .model import save, load
from .planner import plan, PROFILES
from .vision import read_reference, resized
from .detail import refine
from .render import render
from .metrics import assess, report


def paint(source, out_dir, *, quality='standard', seed=7, resolution=640, progress=None):
    """Write score, final PNG and deterministic measurements. Returns the measurement dictionary."""
    if quality not in PROFILES: raise ValueError('quality 仅支持 draft / standard / fine')
    if not isinstance(seed,int) or not 0<=seed<2**32: raise ValueError('seed 必须是 0 到 4294967295 的整数')
    if type(resolution) is not int or not 1<=resolution<=8192: raise ValueError('成图长边须为 1–8192 像素')
    progress=progress or (lambda label,fraction: None)
    progress('读取参考图',0.); im=read_reference(source); side=min(max(im.size),resolution,PROFILES[quality][0])
    work=resized(im,side); doc=plan(work,im.size,quality,seed,lambda s,f: progress(s,.02+.36*f))
    doc=refine(doc,im,resolution,quality,seed,lambda s,f: progress(s,.38+.46*f))
    dest=Path(out_dir); dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.atelier-',dir=dest) as scratch:
        root=Path(scratch); score=root/'painting.fpaint.gz'; save(doc,score)
        # Large scores contain many small Python objects. Release the planning graph
        # before loading the portable copy; memory should not double during verification.
        del doc
        progress('从独立笔谱重绘',.86); doc=load(score); rgb=render(doc,resolution)
        Image.fromarray(rgb).save(root/'painting.png',compress_level=6)
        progress('对照参考图测量',.95); measurements=assess(im,rgb,doc,score.stat().st_size)
        (root/'metrics.json').write_bytes((json.dumps(measurements,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
        (root/'report.txt').write_bytes(report(measurements).encode('utf-8'))
        for name in ('painting.fpaint.gz','painting.png','metrics.json','report.txt'): os.replace(root/name,dest/name)
    progress('完成',1.); return measurements
