"""Print a contact sheet from the actual score, never approximate a stage via image blending.
Usage: python examples/show_process.py examples/still-life.png examples/result
"""
import argparse
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from atelier_fourier.model import load
from atelier_fourier.render import draw, paper
from atelier_fourier.vision import read_reference


def font(size):
    for f in ('DejaVuSans.ttf','arial.ttf'):
        try: return ImageFont.truetype(f,size)
        except OSError: pass
    return ImageFont.load_default()


def sheet(source, result):
    result=Path(result); doc=load(result/'painting.fpaint.gz'); c=paper(doc,320); frames=[]; index=0
    stages=len(doc.get('plan',{}).get('stages',[])) or 5
    for phase in range(stages):
        while index<len(doc['strokes']) and doc['strokes'][index]['p']==phase:
            draw(c,doc['strokes'][index]); index+=1
        frames.append((Image.fromarray(c.copy()),index))
    # Endpoints at the same requested resolution, real process frames separately labelled.
    from_image=read_reference(source); final=Image.open(result/'painting.png').convert('RGB'); width=1032; bg='#f5f2eb'; ink='#272724'; muted='#676762'; sheet=Image.new('RGB',(width,716),bg); d=ImageDraw.Draw(sheet)
    def mount(im,rect):
        x,y,w,h=rect; im=im.copy(); im.thumbnail((w,h),Image.Resampling.LANCZOS); ox=x+(w-im.width)//2; oy=y+(h-im.height)//2; sheet.paste(im,(ox,oy)); d.rectangle((ox-1,oy-1,ox+im.width,oy+im.height),outline='#c6c2b9')
    d.text((28,18),'FOURIER ATELIER   /   STUDY 01',font=font(30),fill=ink)
    d.text((29,61),'Original reference and reconstruction, followed by cumulative painting passes.',font=font(16),fill=muted)
    for i,(im,label) in enumerate(((from_image,'01   REFERENCE'),(final,'02   BRUSHSTROKES ONLY'))):
        x=28+i*501; mount(im,(x,103,475,342)); d.text((x,454),label,font=font(16),fill=ink)
    d.line((28,497,1004,497),fill='#c6c2b9'); d.text((28,507),'FROM BLANK PAPER',font=font(16),fill=ink)
    for i,((im,n),label) in enumerate(zip(frames,('Block in','Masses','Form','Edges','Accents','Contours','Ink','Hairlines'))):
        cell=990//max(5,stages); x=29+i*cell; mount(im,(x,543,cell-12,117)); d.text((x,667),f'{i+1}. {label}',font=font(15),fill=ink); d.text((x,689),f'{n:,} marks',font=font(13),fill=muted)
    dest=result/'process.jpg'; sheet.save(dest,quality=92,subsampling=0); return dest

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('source'); ap.add_argument('result'); a=ap.parse_args(); print(sheet(a.source,a.result))
