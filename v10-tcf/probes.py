"""Image-only measurements. No metadata, reference or external classifier."""
import numpy as np
from PIL import Image
import io

def rgb(im):
    rgba=im.convert('RGBA')
    bg=Image.new('RGB',im.size,'white')
    bg.paste(rgba,mask=rgba.getchannel('A'))
    return bg

def scale(im,side):
    return im.resize(tuple(max(1,round(s*side/max(im.size))) for s in im.size),Image.Resampling.LANCZOS)

def stress(im):
    buf=io.BytesIO()
    scale(im,640).save(buf,'JPEG',quality=85)
    buf.seek(0)
    return Image.open(buf).convert('RGB')

def observe(im):
    # Use fixed sampling scale so that raw width, file format and aspect are not votes.
    im=scale(im,640)
    y=np.asarray(im.convert('L'),dtype=np.int16)
    a=np.asarray(im)
    chroma=a.max(2)-a.min(2)
    h,w=y.shape
    if min(h,w)<12: return dict(valid=False)
    h,w=h//8*8,w//8*8
    block=y[:h,:w].reshape(h//8,8,w//8,8)
    delta=block.max(axis=(1,3))-block.min(axis=(1,3))
    quiet=delta<=12
    crisp=float((delta<=1).sum()/max(1,quiet.sum()))
    def straight(z):
        # Long aligned, high-contrast strokes. Count occupied positions only once.
        mask=np.abs(np.diff(z,axis=0))>=35
        n=24
        if mask.shape[1]<n:return 0
        runs=np.cumsum(np.pad(mask,((0,0),(1,0))),axis=1,dtype=np.int32)
        hits=(runs[:,n:]-runs[:,:-n]>=n-1).any(1)
        return int(np.sum(hits & ~np.r_[False,hits[:-1]]))
    rows,cols=straight(y),straight(y.T)
    interior=(y<230)
    mono=float((chroma[interior]<=3).mean()) if interior.any() else 0.
    return dict(valid=bool(y.max()-y.min()>=50 and interior.mean()>.002),flat_fraction=round(float(quiet.mean()),5),
                exact_in_flat=round(crisp,5),neutral_ink=round(mono,5),horizontal=rows,vertical=cols,
                flat_blocks=int(quiet.sum()),texture_blocks=round(float((delta>=48).mean()),5))

def measure(im):
    return dict(native=observe(im),jpeg=observe(stress(im)))
