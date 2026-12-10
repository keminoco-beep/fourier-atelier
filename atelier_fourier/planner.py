"""Closed-loop paint planning. Only accepted marks enter the score."""
import math
import numpy as np
from PIL import Image
from .vision import field, regions
from .model import fit
from .render import draw, paper

STAGES = ('大关系 · 铺底', '色块 · 搭形', '体积 · 转面', '边缘 · 刻画', '重音 · 收笔')
PROFILES = {'draft': (256, .78), 'standard': (448, 1.), 'fine': (720, 1.12)}
# width / long side, smoothing / width, cell / width, number of coverage passes, rejection threshold
PASSES = ((.096,.18,.83,3,13),(.050,.12,.82,3,11),(.023,.11,.93,2,10),(.010,.10,1.04,2,11),(.0044,.09,1.24,2,14))


def sites(error, cell, rng, limit, threshold):
    """One salient candidate per jittered cell. Empty cells never cost a stroke."""
    h,w=error.shape; k=max(2,int(round(cell))); oy=int(rng.integers(k)); ox=int(rng.integers(k))
    gh=(oy+h+k-1)//k; gw=(ox+w+k-1)//k
    a=np.full((gh*k,gw*k),-1,np.float32)
    a[oy:oy+h,ox:ox+w]=error*rng.uniform(.74,1.,(h,w))
    blocks=a.reshape(gh,k,gw,k).transpose(0,2,1,3).reshape(gh,gw,k*k)
    winners=blocks.argmax(2); peak=blocks.max(2); by,bx=np.where(peak>threshold)
    val=peak[by,bx]; ix=np.argsort(-val,kind='stable')[:limit]; by,bx=by[ix],bx[ix]; d=winners[by,bx]
    return bx*k+d%k-ox,by*k+d//k-oy,peak[by,bx]


def trace(x,y,D,p,signals,rng,reg):
    target,tx,ty,energy,coh=signals; h,w=tx.shape
    start=target[y,x]; energy0=energy[y,x]
    # Calm planes inherit a regional wrist angle rather than random noise or a scan direction.
    fallback=-.56+.30*math.sin(reg*2.39)+.09*math.sin((x+.7*y)/max(D*5,15))
    phi=fallback+float(rng.uniform(-.16,.16)); fx,fy=math.cos(phi),math.sin(phi)
    def vector(ix,iy,px,py):
        vx,vy=tx[iy,ix],ty[iy,ix]; sign=1 if vx*px+vy*py>=0 else -1
        mix=min(1.,float(energy[iy,ix])/(1.6+.15*p))*float(coh[iy,ix])**.65
        ux=(1-mix)*px+mix*vx*sign; uy=(1-mix)*py+mix*vy*sign
        den=max(1e-8,math.hypot(ux,uy)); return ux/den,uy/den
    def room(xx,yy,vx,vy):
        # Check both shoulders. A dark line on white must not get a flat brush's full width.
        ix=max(0,min(w-1,round(xx))); iy=max(0,min(h-1,round(yy))); col=target[iy,ix]; full=D
        for side in (-1,1):
            for k in (.19,.34,.55):
                d=max(.68,D*k); jx=max(0,min(w-1,round(xx-vy*d*side))); jy=max(0,min(h-1,round(yy+vx*d*side)))
                diff=int(np.max(np.abs(target[jy,jx]-col)))
                if diff>(42,35,30,25,22)[p]:
                    full=min(full,max(.72,2*d*max(.25,min(.82,24/diff)))); break
        return full
    fx,fy=vector(x,y,fx,fy); center=room(x,y,fx,fy)
    # Short precise strokes in narrow features; generous arm strokes on open planes.
    stride=max(.8,min(D*.64,max(center*.96,D*.29)))
    length=max(1.5,min(D*4.8,max(D*.65,center*4.7)))*float(rng.uniform(.78,1.18))
    def half(direction,portion):
        pts=[]; px,py=fx*direction,fy*direction; xx=float(x); yy=float(y); left=length*portion
        while left>.1:
            ix=max(0,min(w-1,round(xx))); iy=max(0,min(h-1,round(yy)))
            nx,ny=vector(ix,iy,px,py); nx=.58*nx+.42*px; ny=.58*ny+.42*py; norm=max(.001,math.hypot(nx,ny)); nx/=norm; ny/=norm
            s=min(left,stride); ex=xx+s*nx; ey=yy+s*ny
            if not (-.48<=ex<=w-.52 and -.48<=ey<=h-.52):
                # At a canvas boundary allow the tip to finish just outside the paper.
                if not pts and -.5<=xx<=w-.5 and -.5<=yy<=h-.5:
                    pts.append((max(-.5,min(w-.5,ex)),max(-.5,min(h-.5,ey))))
                break
            jx=max(0,min(w-1,round(ex))); jy=max(0,min(h-1,round(ey)))
            if np.max(np.abs(target[jy,jx]-start))>(65,53,48,43,39)[p] or np.max(np.abs(target[jy,jx]-target[iy,ix]))>(49,39,34,29,24)[p]: break
            pts.append((ex,ey)); xx,yy=ex,ey; px,py=nx,ny; left-=s
        return pts
    split=float(rng.uniform(.40,.57)); points=half(-1,split)[::-1]+[(x,y)]+half(1,1-split)
    if len(points)==1: points=[(x-.18*fx,y-.18*fy),(x+.18*fx,y+.18*fy)]
    pts=np.asarray(points,dtype=float); arc=np.r_[0.,np.cumsum(np.hypot(*np.diff(pts,axis=0).T))]; length=float(arc[-1]); mid=length*.5
    loc=np.stack([np.interp([0,mid,length],arc,pts[:,d]) for d in (0,1)],axis=1)
    widths=[]; colors=[]
    for i,(xx,yy) in enumerate(loc):
        jx=max(0,min(w-1,round(xx))); jy=max(0,min(h-1,round(yy))); vx,vy=vector(jx,jy,fx,fy)
        clearance=room(xx,yy,vx,vy); widths.append(clearance if i!=1 else min(clearance,center*1.25)); colors.append(target[jy,jx].astype(float))
    if p==0: brush='flat'
    elif center<D*.53 or (p>=3 and energy0>3.0): brush='liner'
    elif p<=2 and energy0>3.5 and coh[y,x]<.70: brush='bristle'
    elif p>=2 and energy0<2.2 and p<4: brush='glaze'
    else: brush='filbert' if p>=1 else 'flat'
    return pts,np.array(widths),np.asarray(colors),brush,length


def trial(canvas,stroke,target):
    # A conservative bound computed from the Fourier series itself, not the input points.
    L=max(canvas.shape[:2]); coef=np.asarray(stroke['g'],float)*(L/1_000_000)
    span=np.abs(coef[1:]).sum(0)+max(stroke['w'])*L/1_000_000+4
    x0,y0=np.maximum(0,np.floor(coef[0]-span).astype(int)); x1,y1=np.minimum(canvas.shape[1::-1],np.ceil(coef[0]+span+1).astype(int))
    if x1<=x0 or y1<=y0: return False
    roi=canvas[y0:y1,x0:x1]; before=roi.copy(); wanted=target[y0:y1,x0:x1]; draw(canvas,stroke)
    changed=np.any(before!=roi,axis=2)
    if not changed.any(): return False
    # No postprocess: reject marks that increase the local squared reconstruction error.
    b=before[changed].astype(np.int32)-wanted[changed]; a=roi[changed].astype(np.int32)-wanted[changed]
    gain=np.sum(b*b,dtype=np.int64)-np.sum(a*a,dtype=np.int64)
    if gain<=0: roi[:]=before; return False
    return True


def plan(im, original_size,quality,seed,progress):
    rng=np.random.Generator(np.random.PCG64(seed)); w,h=im.size; L=max(w,h); factor=PROFILES[quality][1]
    ids,rank=regions(im); doc={'format':'atelier-fourier/1','engine':'1.0','size':list(original_size),'paper':[255,255,255], 'strokes':[], 'plan':{'quality':quality,'seed':seed,'working_size':[w,h],'stages':list(STAGES)}}
    canvas=paper(doc,L); master=np.asarray(im,dtype=np.int16)
    if canvas.shape[:2]!=(h,w): raise ValueError('分析画布与重绘画布尺寸不一致')
    for p,(rel,blur,spacing,repeats,threshold) in enumerate(PASSES):
        D=max((1.75 if p==4 else 2.1),rel*L); signals=field(im,max(.12,D*blur)); target=signals[0]
        cell=max(2.5,D*spacing); budget=int(max(12,(w*h)/(cell*cell)*(.88,.81,.57,.36,.18)[p]*factor))
        for rep in range(repeats):
            progress(STAGES[p],(p+rep/repeats)/len(PASSES))
            residual=np.max(np.abs(target-canvas),axis=2).astype(np.float32)
            xs,ys,vals=sites(residual,cell,rng,budget,threshold/factor)
            if len(xs)==0: break
            groups=ids[ys,xs]; # Scores within each connected region, always finish a passage locally.
            visit=np.lexsort((-vals,rank[groups])); last_r=-1
            for j in visit:
                x,y=int(xs[j]),int(ys[j]); reg=int(groups[j]); err=int(np.max(np.abs(target[y,x]-canvas[y,x])))
                if err<threshold/factor: continue
                pts,widths,colors,brush,arc=trace(x,y,D*float(rng.uniform(.83,1.16)),p,signals,rng,reg)
                # Loaded colour persists down the path, gradually picking up the next tone.
                load=colors[0].copy(); middle=.12*load+.88*colors[1]; tip=.12*middle+.88*colors[2]; colors=np.array([load,middle,tip])
                # Small load of underlying pigment only for a translucent scumble, not a bitmap lookup during replay.
                if brush=='glaze': colors=colors*.96+canvas[y,x]*.04
                taper={'flat':(.79,.70),'filbert':(.60,.45),'bristle':(.68,.50),'glaze':(.72,.54),'liner':(.37,.24)}[brush]
                widths*=np.array([taper[0]*rng.uniform(.9,1.08),1.,taper[1]*rng.uniform(.87,1.13)])
                a={'flat':(233,251,234),'filbert':(224,250,216),'bristle':(220,245,209),'glaze':(146,206,130),'liner':(231,255,220)}[brush]
                # Slow on tight edges; allow a pause when the artist moves to another region.
                dt=int(65+min(680,arc/L*(1700+680*p))+(100 if reg!=last_r else 0))
                stroke={'g':fit(pts,L),'w':np.maximum(1,np.rint(widths/L*1_000_000)).astype(int).tolist(),'c':np.clip(np.rint(colors),0,255).astype(int).tolist(),'a':list(a),'b':brush,'p':p,'r':reg,'dt':dt,'s':int(rng.integers(1<<29))}
                if trial(canvas,stroke,master): doc['strokes'].append(stroke); last_r=reg
    progress('笔谱已完成',1.); return doc
