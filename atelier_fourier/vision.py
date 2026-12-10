"""Analysis only. No masks, source pixels or region silhouettes reach the renderer."""
import math
import numpy as np
from PIL import Image, ImageFilter, ImageOps


def read_reference(source):
    def unpack(im):
        if im.width * im.height > 40_000_000 or max(im.size) > 65535:
            raise ValueError('参考图超过 4000 万像素或单边超过 65535 像素，请先缩小。')
        im = ImageOps.exif_transpose(im).convert('RGBA')
        white = Image.new('RGBA', im.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, im).convert('RGB')
    if isinstance(source, Image.Image):
        return unpack(source)
    with Image.open(source) as im:
        return unpack(im)


def resized(im, side):
    w, h = im.size
    return im.resize((max(1, round(w * side / max(w,h))), max(1, round(h * side / max(w,h)))), Image.Resampling.LANCZOS)


def derivative(arr, axis):
    if arr.shape[axis] == 1:
        return np.zeros_like(arr)
    return np.gradient(arr, axis=axis)


def field(im, blur):
    """A colour structure tensor: equal-luminance boundaries still steer the brush."""
    smooth = np.asarray(im.filter(ImageFilter.GaussianBlur(blur))).astype(np.float32)
    gx = derivative(smooth, 1); gy = derivative(smooth, 0)
    xx = (gx*gx).mean(2); yy = (gy*gy).mean(2); xy = (gx*gy).mean(2)
    # Local integration using a box average with replicated boundary conditions.
    r = min(5, max(1, round(blur)))
    def avg(x):
        tmp = np.pad(x, r, mode='edge'); sat = np.pad(tmp, ((1,0),(1,0))).cumsum(0, dtype=np.float64).cumsum(1)
        k = 2*r+1
        return (sat[k:,k:]-sat[:-k,k:]-sat[k:,:-k]+sat[:-k,:-k])/(k*k)
    xx, yy, xy = avg(xx), avg(yy), avg(xy)
    angle = .5*np.arctan2(2*xy, xx-yy) + math.pi*.5
    energy = np.sqrt(xx+yy+1e-8)
    coherence = np.hypot(xx-yy, 2*xy)/(xx+yy+1e-5)
    return smooth.astype(np.int16), np.cos(angle), np.sin(angle), energy, coherence


def regions(im):
    """Grow compact connected colour masses on a thumbnail; IDs guide the hand only."""
    w,h = im.size; thumb = resized(im, min(42,max(w,h)))
    small = np.asarray(thumb).astype(float); sh,sw = small.shape[:2]
    labs = np.full((sh,sw),-1,int); info=[]
    # Start from less ambiguous interiors, not the top-left corner.
    grad = (np.abs(derivative(small,0)) + np.abs(derivative(small,1))).mean(2)
    cy,cx=np.mgrid[:sh,:sw]; central=(cy-sh*.48)**2+(cx-sw*.48)**2
    for idx in np.argsort((grad + central*.015).ravel(),kind='stable'):
        y,x=divmod(int(idx),sw)
        if labs[y,x]>=0: continue
        n=len(info); seed=small[y,x]; queue=[(x,y)]; labs[y,x]=n; pos=0
        while pos<len(queue):
            qx,qy=queue[pos]; pos+=1
            for nx,ny in ((qx+1,qy),(qx,qy+1),(qx-1,qy),(qx,qy-1)):
                if not (0<=nx<sw and 0<=ny<sh) or labs[ny,nx]>=0: continue
                if (nx-x)**2+(ny-y)**2>9**2: continue
                if np.max(np.abs(small[ny,nx]-seed))>44 or np.max(np.abs(small[ny,nx]-small[qy,qx]))>35: continue
                labs[ny,nx]=n; queue.append((nx,ny))
        pts=np.asarray(queue); mx,my=pts.mean(0); col=small[pts[:,1],pts[:,0]].mean(0)
        info.append((mx*w/sw,my*h/sh,len(queue),col))
    ids=labs[np.minimum(sh-1,((np.arange(h)+.5)*sh/h).astype(int))[:,None],np.minimum(sw-1,((np.arange(w)+.5)*sw/w).astype(int))]
    # Large masses first. Once a region is visited, favour neighbours and similar paint.
    cent=np.asarray([v[:2] for v in info])/max(w,h); area=np.sqrt([v[2] for v in info]); area/=area.max()
    cols=np.asarray([v[3] for v in info]); done=np.zeros(len(info),bool); order=[]
    hand=np.array([w*.48,h*.48])/max(w,h); pigment=np.median(cols,axis=0)
    for _ in info:
        cost=np.linalg.norm(cent-hand,axis=1)+np.linalg.norm(cols-pigment,axis=1)*.0009-.30*area
        cost[done]=np.inf; i=int(cost.argmin()); order.append(i); done[i]=True; hand=cent[i]; pigment=cols[i]
    rank=np.empty(len(order),int); rank[order]=np.arange(len(order)); return ids,rank
