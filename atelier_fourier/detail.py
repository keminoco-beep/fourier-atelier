"""Resolution-aware contour refinement. All marks use the unchanged v1 brush renderer.

A bounded structure-tensor neighbourhood steers continuous liner strokes along local
colour isophotes. A two-sided colour corridor sets the pen width and a spatially
stratified residual budget prevents a busy centre from starving the frame perimeter.
"""
import math
import numpy as np
from PIL import Image
from .planner import sites, trial
from .render import render
from .vision import field, resized

DETAIL_STAGES = ('形边 · 贴形补色', '锐边 · 顺势勾线', '微部 · 高光与发丝')
# Working sets, not fixed canvas dimensions: a panorama retains more horizontal samples.
DETAIL_PIXELS = {'draft': 0, 'standard': 1_500_000, 'fine': 8_000_000}


def detail_side(size, resolution, quality):
    w,h=size; longest=max(size); goal=min(resolution,longest)
    if quality=='draft': return min(goal,256)
    return max(1,min(goal,int(longest*math.sqrt(DETAIL_PIXELS[quality]/(w*h)))))


def tangent_map(im):
    # Compute the colour tensor in overlapping tiles; halo includes derivatives and box filter.
    w,h=im.size; tx=np.empty((h,w),np.float32); ty=np.empty_like(tx); strength=np.empty_like(tx)
    for y in range(0,h,384):
        for x in range(0,w,384):
            ex=min(w,x+384); ey=min(h,y+384); bx=max(0,x-5); by=max(0,y-5)
            _,u,v,g,coherence=field(im.crop((bx,by,min(w,ex+5),min(h,ey+5))),.55)
            sl=np.s_[y-by:ey-by,x-bx:ex-bx]; dst=np.s_[y:ey,x:ex]
            tx[dst]=u[sl]; ty[dst]=v[sl]; strength[dst]=g[sl]
            # On a colour plane an artist's wrist has a direction; no axis-aligned raster strokes.
            weak=(g[sl]<1.5)|(coherence[sl]<.12); tx[dst][weak]=.8660254; ty[dst][weak]=-.5
    return tx,ty,strength


def candidates(target,canvas,strength, pitch, min_error, allowance, rng):
    """Guarantee local representation, then distribute the rest by measured need."""
    h,w=strength.shape; patches=[]; weights=[]; totals=0; frame=max(2,round(min(w,h)*.05))
    for y in range(0,h,128):
        for x in range(0,w,128):
            sl=np.s_[y:y+128,x:x+128]; err=np.abs(target[sl]-canvas[sl]).max(2).astype(np.float32)
            score=err*(1.+.52*np.minimum(strength[sl]/32.,1.))
            yy,xx=np.ogrid[y:y+score.shape[0],x:x+score.shape[1]]
            border=(xx<frame)|(yy<frame)|(xx>=w-frame)|(yy>=h-frame)
            score*=np.where(border,1.32,1.).astype(np.float32)
            xs,ys,values=sites(score,pitch,rng,128*128,min_error)
            if not xs.size: continue
            patches.append((xs+x,ys+y,values)); weights.append(float(np.sqrt(values).sum())); totals+=len(xs)
    if not patches: return np.array([],int),np.array([],int)
    weights=np.asarray(weights); counts=np.asarray([len(a) for a,_,_ in patches]); limit=min(totals,allowance)
    if limit<=0: return np.array([],int),np.array([],int)
    quota=np.minimum(counts,np.floor(.78*limit*weights/weights.sum()+.22*limit/len(counts)).astype(int))
    left=limit-int(quota.sum())
    while left>0:
        active=np.flatnonzero(counts>quota)
        if not len(active): break
        step=np.minimum(counts[active]-quota[active],max(1,left//len(active))); used=np.cumsum(step)
        if used[-1]>left: step=np.maximum(0,np.minimum(step,left-np.r_[0,used[:-1]]))
        quota[active]+=step; left-=int(sum(step))
    return tuple(np.concatenate([p[i][:q] for p,q in zip(patches,quota) if q]) for i in range(2))


def gestures(x,y,reference,canvas,tx,ty,diameter):
    """Construct many independent wrist gestures together; test them individually on live paint."""
    h,w=tx.shape; x=x.astype(np.float32); y=y.astype(np.float32); ix=x.astype(int); iy=y.astype(int); n=len(x)
    def at(a,b): return np.rint(a).astype(int).clip(0,w-1),np.rint(b).astype(int).clip(0,h-1)
    src=reference[iy,ix]; vx=tx[iy,ix]; vy=ty[iy,ix]
    err=src-canvas[iy,ix]; tol=np.clip(np.max(np.abs(err),axis=1)*.30+10,16,42)
    # First dissimilar shoulder at either side: do not make a broad coloured halo around an edge.
    radius=np.full(n,diameter*.50,np.float32)
    for distance in (.9,1.65,2.9,4.6,7.2):
        if distance>diameter*.6+.1: break
        for sign in (-1,1):
            a,b=at(x-sign*vy*distance,y+sign*vx*distance)
            d=np.abs(reference[b,a]-src).max(1)
            radius=np.where(d>tol,np.minimum(radius,np.maximum(.51,distance-.35)),radius)
    full=np.maximum(1.02,2*radius); length=np.minimum(17.,3.8*full+1.5)
    def branch(sign):
        xx=x.copy(); yy=y.copy(); dx=vx*sign; dy=vy*sign; active=np.ones(n,bool); extent=np.zeros(n,np.float32)
        for _ in range(7):
            u,v=at(xx,yy); ax=tx[v,u]; ay=ty[v,u]; flip=np.where(dx*ax+dy*ay<0,-1.,1.)
            ax=.56*dx+.44*ax*flip; ay=.56*dy+.44*ay*flip; norm=np.maximum(.001,np.hypot(ax,ay)); ax/=norm; ay/=norm
            step=np.minimum(2.4,np.maximum(.85,full*.55)); nx=xx+ax*step; ny=yy+ay*step
            # Sample clamped edge colour, but allow the actual tip to run off the page.
            # This leaves the full pressure portion on the border instead of a tapered white seam.
            a,b=at(nx,ny); delta=np.abs(reference[b,a]-src).max(1)
            progress_color=np.sum((reference[b,a]-canvas[b,a]).astype(float)*err,axis=1)
            active &= (delta<tol*1.8)&(progress_color >= -80)&(extent<length)&(nx>=-diameter)&(ny>=-diameter)&(nx<=w-1+diameter)&(ny<=h-1+diameter)
            xx=np.where(active,nx,xx); yy=np.where(active,ny,yy); extent+=active*step; dx=ax; dy=ay
        return xx,yy
    x0,y0=branch(-1); x2,y2=branch(1)
    # If both directions immediately hit a different hue, use a short, oriented accent.
    tiny=np.hypot(x2-x0,y2-y0)<.6
    x0=np.where(tiny,x-.27*vx,x0); y0=np.where(tiny,y-.27*vy,y0); x2=np.where(tiny,x+.27*vx,x2); y2=np.where(tiny,y+.27*vy,y2)
    # The central knot is sampled from the traced ribbon; a three-term cosine stays open and bendable.
    mx=(x0+x2)*.5; my=(y0+y2)*.5; dx=x2-x0; dy=y2-y0
    # Use only the lateral deflection, not the speed imbalance when one end stopped early.
    denom=np.maximum(.001,dx*dx+dy*dy); t=np.clip(((x-x0)*dx+(y-y0)*dy)/denom,0,1)
    xm=mx+np.clip(x-(x0+t*dx),-1.7,1.7); ym=my+np.clip(y-(y0+t*dy),-1.7,1.7)
    L=max(w,h); q=1e6/L
    def pair(a,b): return np.stack([a,b],axis=1)
    ends=pair(mx,my); mid=pair(xm,ym)
    geom=np.rint(np.stack([(ends+mid)*.5,pair(-dx*.5,-dy*.5),(ends-mid)*.5],axis=1)*q).astype(int)
    colors=[]
    for xx,yy in ((x0,y0),(xm,ym),(x2,y2)):
        a,b=at(xx,yy); colors.append(reference[b,a]);
    widths=np.maximum(1,np.rint(full[:,None]*np.array([.70,1.,.72])*q)).astype(int)
    return geom,widths,np.stack(colors,axis=1),np.hypot(dx,dy)


def refine(doc, original, resolution, quality, seed, progress):
    if quality=='draft': return doc
    goal=detail_side(original.size,resolution,quality); im=resized(original,goal); w,h=im.size
    data=doc['plan']; data.update({'planner':'1.1','detail_size':[w,h],'stages':data['stages']+list(DETAIL_STAGES)})
    if not doc['strokes'] and im.getextrema()==((255,255),(255,255),(255,255)): return doc
    rng=np.random.Generator(np.random.PCG64(seed^0x45ED6)); reference=np.asarray(im,dtype=np.int16)
    progress('在细节尺度重放底画',0.); canvas=render(doc,goal); tx,ty,strength=tangent_map(im)
    # Separate medium, fine and hairline budgets; increasing the export scale cannot make
    # the smallest pen diameter grow proportionally like it did in v1.
    base=max(data['working_size']); ratio=max(1.,goal/base)
    settings=[(min(12.,max(4.,3.4*ratio)),6.7,13,.020),(3.65,4.0,10,.031),(1.7,2.9,9,.028)]
    effort=.64 if quality=='standard' else 1.; hard_room=max(0,96_000-len(doc['strokes'])); area=w*h
    shares=(.25,.41,.34); coeffs=sum(len(s['g']) for s in doc['strokes']); total_add=0
    for k,(diameter,pitch,threshold,rate) in enumerate(settings):
        caption=DETAIL_STAGES[k]; progress(caption,k/3); quota=min(int(hard_room*shares[k]),max(40,int(area*rate*effort)))
        xs,ys=candidates(reference,canvas,strength,pitch,threshold,quota,rng); nr=len(xs); accepted=0
        for start in range(0,nr,512):
            stop=min(start+512,nr); x=xs[start:stop]; y=ys[start:stop]
            keep=(np.abs(reference[y,x]-canvas[y,x]).max(1)>=threshold*.72); x=x[keep]; y=y[keep]
            if not len(x): continue
            geo,widths,cols,length=gestures(x,y,reference,canvas,tx,ty,diameter)
            for j in range(len(x)):
                xx=int(x[j]); yy=int(y[j]); color=reference[yy,xx];
                if np.max(np.abs(color-canvas[yy,xx]))<threshold*.70: continue
                g=geo[j].tolist()
                if g[-1]==[0,0]: g.pop()
                s={'g':g,'w':widths[j].tolist(),'c':cols[j].tolist(),'a':[245,255,246], 'b':'liner','p':5+k,'r':(yy//128)*((w+127)//128)+xx//128,'dt':int(42+length[j]*3),'s':0}
                if coeffs+len(g)>740_000: break
                if trial(canvas,s,reference): doc['strokes'].append(s); coeffs+=len(g); accepted+=1
            if start%4096==0: progress(caption,(k+(stop/max(1,nr))*.98)/3)
        total_add+=accepted
    data['detail_strokes']=total_add; progress('细节笔谱已完成',1.);return doc
