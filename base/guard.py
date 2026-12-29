"""CPU-only guard for the +532 nm R19-short + R18 field. Needs NumPy and SciPy.
Examples:
    python guard.py raw_S64r.npy short_532.npy guarded.npy --raw
    python guard.py illuminated_S64r.npy short_532.npy guarded.npy
The full S64r array contains +100 and +532 nm in that order. A precomputed short_532.npy
already includes the source phasor and Gaussian illumination. No truth is used here.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.fft import fft2,ifft2,fftfreq

def r18(field, L=3072, mode='high', workers=5):
    if field.shape!=(2,3,2390,2390) or not np.iscomplexobj(field) or L<2390:
        raise ValueError('Expected a two-plane complex (2,3,2390,2390) field')
    if mode not in ('via100','interior','high'):raise ValueError(mode)
    u=(np.arange(2390)-1194.5)*.0418
    r=np.hypot(u[:,None],u[None,:])
    g=(.5+.5*np.cos(np.pi*np.clip((r-40)/5,0,1))).astype('f')
    f=fftfreq(L,.0418)
    q=f[:,None]**2+f[None,:]**2
    transfer=np.exp(2j*np.pi*.432*np.sqrt((1/1.0618**2-q)+0j)).astype('c8')
    hp=(.5-.5*np.cos(np.pi*np.clip((np.sqrt(q)*1.0618-1)/.1,0,1))).astype('f')
    def filt(a,h):
        return ifft2(fft2(a,s=(L,L),workers=workers)*h,workers=workers)[:2390,:2390]
    out=np.empty_like(field[1])
    for i in range(3):
        base=field[1,i]; prop=filt(field[0,i],transfer)
        if mode=='via100':out[i]=prop
        elif mode=='interior':out[i]=base+g*(prop-base)
        else:out[i]=base+g*filt(prop-base,hp)
    return out

N=2390
def apply_gain(raw):
    axis=(np.arange(N)-1194.5)*.0418
    gain=np.exp(-(axis[:,None]**2+axis[None,:]**2)/86**2).astype('f4')*np.complex64(np.exp(-2.8252379368543514j))
    return raw*gain

def protect(ref, pred, workers=4):
    """Guard the total change of Ex. Do not alter Ey or Ez after R18."""
    L=3072
    if ref.shape!=(3,N,N) or pred.shape!=ref.shape: raise ValueError('Expected two +532 nm planes')
    out=pred.copy()
    d=pred[0]-ref[0]
    u=(np.arange(N)-1194.5)*.0418
    r=np.hypot(u[:,None],u[None,:])
    window=(.5+.5*np.cos(np.pi*np.clip((r-47.)/2.2,0,1))).astype('f4')
    f=fftfreq(L,.0418)*1.0618
    q=np.hypot(f[:,None],f[None,:])
    low=(.5+.5*np.cos(np.pi*np.clip((q-.73)/.03,0,1))).astype('f4')
    m=q<.70
    def energy(v):return np.sum(abs(v)**2,dtype=np.float64)
    total=energy(d)
    log=[]
    for i in range(9):
        s=fft2(d,s=(L,L),workers=workers)
        if i in (0,1,2,4,8):
            log.append(dict(step=i,low_fraction_original_delta=energy(s[m])/(L**2*total) if total>0 else 0.))
        if i==8: break
        d-=window*ifft2(s*low,workers=workers)[:N,:N]
    out[0]=ref[0]+d
    return out, log

def apply(field,short,workers=4):
    field=np.asarray(field,dtype='c8')
    short=np.asarray(short,dtype='c8')
    if field.shape!=(2,3,N,N) or short.shape!=(3,N,N):raise ValueError('Unexpected array shape')
    if not np.isfinite(field).all() or not np.isfinite(short).all():raise ValueError('Non-finite field input')
    joint=np.stack([field[0],short])
    proposal=r18(joint,L=3072,mode='high',workers=workers)
    return protect(field[1],proposal,workers)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('field',type=Path)
    p.add_argument('short',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--raw',action='store_true',help='Apply fixed illumination to raw S64r input')
    a=p.parse_args()
    if a.output.exists():p.error('Output exists')
    x=np.load(a.field)
    if a.raw:x=apply_gain(x)
    y,log=apply(x,np.load(a.short))
    with a.output.open('xb') as f:np.save(f,y,allow_pickle=False)
    print(json.dumps(log,indent=2))

