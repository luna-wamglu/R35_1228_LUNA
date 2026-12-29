"""One equivalent source per cell. Finite scattered field plus normal background."""
from pathlib import Path
import torch as t
import json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
def matrix(n=128,device="cuda"):
    pitch=0.418
    f=t.fft.fftfreq(n,d=pitch,dtype=t.float64,device=device)
    ky,kx=t.meshgrid(f,f,indexing='ij')
    kz=t.sqrt((1/1.0618**2-kx**2-ky**2).to(t.complex128))
    assert kz.abs().min()>1e-6
    # Kernel lookup for differences between pixel centers and pillar centers.
    d=(t.arange(210,device=device,dtype=t.float64)-104.5)*0.0418
    F=t.exp((2j*t.pi)*d[:,None]*f[None,:])/n
    offset=t.arange(110,device=device)[None,:]+10*(10-t.arange(11,device=device)[:,None])
    def kernel(T):
        field=F@T@F.T
        return field[offset[:,None,:,None],offset[None,:,None,:]].reshape(121,12100)
    M=t.zeros(243,2,3,12100,device=device,dtype=t.complex128)
    for k,z in enumerate((.100,.532)):
        transfer=t.exp((2j*t.pi*z)*kz)
        M[:121,k,0]=M[121:242,k,1]=kernel(transfer)
        M[:121,k,2]=kernel(-kx/kz*transfer)
        M[121:242,k,2]=kernel(-ky/kz*transfer)
        M[242,k,0]=np.exp(2j*np.pi*z/1.0618)
    return M.flatten(1)

def load(role,device='cuda'):
    path=ROOT/'data'/role
    meta=json.loads((path/'ready.json').read_text())
    count=meta['count']
    def get(name):
        return t.as_tensor(np.load(path/(name+'.npy'),mmap_mode='c')[:count],device=device)
    x=get('width').float()
    return x,get('fields'),meta

def measures(pred,true):
    diff=(pred-true).abs().square()
    E=true.abs().square()
    def rel(dims):
        return (diff.sum(dims)/E.sum(dims).clamp_min(1e-15)).sqrt().tolist()
    return dict(joint=rel((0,1,2,3,4)),xy=float((diff[:,:,:2].sum()/E[:,:,:2].sum()).sqrt()),
                planes=rel((0,2,3,4)),components=rel((0,1,3,4)),
                by_plane_component=rel((0,3,4)))
if __name__=='__main__':
    x,y,meta=load('train')
    ind=np.random.default_rng(53003).permutation(len(y))[:32]
    y=y[ind].to(t.complex128)
    print('TRAIN ONLY, truth-assisted least squares, no network',ind.tolist())
    res={}
    for n in (64,128,256):
        M=matrix(n)
        assert t.isfinite(M).all()
        q,r=t.linalg.qr(M.T.contiguous(),mode='reduced')
        exact=(q@(q.mH@y.flatten(1).T)).T.reshape_as(y)
        res[n]=dict(metrics=measures(exact,y),condition=t.linalg.cond(r).item())
        print(n,res[n],flush=True)
    (ROOT/'results/representation.json').write_text(json.dumps(dict(train_indices=ind.tolist(),data=meta,grids=res),indent=2))
