"""R19 lightweight evaluation from width map and a complex illuminated S64r field."""
from pathlib import Path
import math
import numpy as np
import torch as t
from torch import nn
import torch.nn.functional as f
D=Path(__file__).resolve().parent
N,M,L=239,2390,2560
def sq(x): return x.real.square()+x.imag.square()
def fft(x): return t.fft.fft2(x,s=(L,L))
def back(x): return t.fft.ifft2(x)[...,:M,:M]
def ramp(x,a,b): return 0.5-0.5*t.cos(math.pi*((x-a)/(b-a)).clamp(0,1))
class Interaction(nn.Module):
    """One cell per site, four recurrences. Output 2x2 complex residual per cell."""
    def __init__(self,n,c=24):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(n,c,1),nn.Tanh())
        self.short=nn.Conv2d(c,c//2,3,padding=1)
        self.longrange=nn.Conv2d(c,c//2,7,padding=3)
        self.mix=nn.Conv2d(c,c,1)
        self.out=nn.Conv2d(c,8,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.physical=nn.Parameter(t.tensor(1.0))
    def forward(self,x):
        z=self.enc(x)
        for _ in range(4):
            a=t.cat((self.short(z),self.longrange(z)),dim=1)
            z=z+.5*t.tanh(self.mix(t.tanh(a)))
        raw=f.pixel_shuffle(self.out(z),2)[0]
        return .04*t.complex(raw[0],raw[1])

def edge_adjust(x,m):
    # Continue the estimated slope across a stitch, holding the sum of the pair fixed.
    y=x.clone()
    for u,v in ((y,m),(y.T,m.T)):
        r=u[10::10]; l=u[9:-1:10]
        normal=.5*(l-u[8:-2:10]+u[11::10]-r)
        target=.7*normal+.075*(u[12::10]-r+l-u[7:-3:10])
        d=.5*((r-l)-target)*(v[10::10]&v[9:-1:10])
        r.sub_(d); l.add_(d)
    return y
class Board:
    def __init__(self,w,y):
        device="cpu"
        assert w.shape==(N,N) and (w>0).sum()==44637 and y.shape==(2,3,M,M)
        w=t.tensor(w,dtype=t.float32,device=device)
        y=t.tensor(y,dtype=t.complex64,device=device)
        m=w>0
        self.mask=m.repeat_interleave(10,0).repeat_interleave(10,1)
        assert not y[...,~self.mask].any()
        self.base=y[1]
        a=(t.arange(M,device=device)-(M-1)/2)*.0418
        r=t.hypot(a[:,None],a[None,:])
        u=t.fft.fftfreq(L,.0418,device=device)
        k=t.hypot(u[:,None],u[None,:])*1.0618
        window=(1-ramp(r,48.8,49.45))*self.mask
        self.taper=(1-ramp(r,46.5,49.15))*self.mask
        # Use propagation only for spatial frequencies dominated by stitch artifacts.
        h=t.exp((2j*math.pi*.432/1.0618)*t.sqrt((1-k*k).to(t.complex64)))
        st=fft(y[1,0]*window)
        sp=fft(y[0,0]*window)*h
        d=back((sp-st)*ramp(k,1.20,1.60))*(1-ramp(r,47.,48.8))*self.mask
        self.prior=edge_adjust(self.base[0]+d,self.mask)-self.base[0]
        # Explicit low-frequency guard. Place each 5x5 mean at its center pixel.
        self.guard=ramp(k,.745,.800)*(1-ramp(k,1.29,1.55))
        idx=t.arange(-256,256,device=device)%L
        phase=t.exp(-2j*math.pi*2*.0418*(u[idx,None]+u[None,idx]))
        self.phase=(25*self.guard[idx[:,None],idx[None,:]]*phase).contiguous()
        self.idx=idx
        def pool(x):
            z=x.reshape(-1,N,2,5,N,2,5).mean((3,6)).permute(0,2,4,1,3).reshape(-1,N,N)
            return t.cat([z.real,z.imag])
        v=(w-187.5)/97.5
        shape=t.stack([m,m*v,m*v*v,t.sin(3*v)*m,t.cos(3*v)*m,t.sin(6*v)*m,t.cos(6*v)*m,m*r[5::10,5::10]/50])
        scale=t.tensor([1.,6.,2.5],device=device)
        high=back(t.stack([st,sp-st])*self.guard)*self.taper
        ex=t.stack([high[0]*4,high[1]*12])
        self.x=t.cat([shape,pool(y*scale[None,:,None,None]),pool(ex)])[None].contiguous(memory_format=t.channels_last)
        self.v1=self.mask[10::10]&self.mask[9:-1:10]
        self.v2=self.mask[:,10::10]&self.mask[:,9:-1:10]
    def ds(self,x):
        return (sq(x[10::10]-x[9:-1:10])*self.v1).sum()+(sq(x[:,10::10]-x[:,9:-1:10])*self.v2).sum()
    def run(self,net):
        coarse=net(self.x)
        sp=t.fft.fftshift(t.fft.fft2(coarse,s=(512,512)))*self.phase
        # Interpolate by 5x via spectral zero padding. The phase ramp puts coarse
        # samples at fine pixel indices 2,7,12,... rather than at 0,5,10,...
        fine=t.fft.ifftshift(f.pad(sp,((L-512)//2,)*4))
        smooth=back(fine)*self.taper
        return self.base[0]+net.physical*self.prior+smooth

@t.inference_mode()
def predict(widths,illum,model=D/'model.pt',physics_only=False):
    """Input arrays [239,239] nm and [2,3,2390,2390] complex64 incl. illumination.
    Return the corrected [3,2390,2390] plane at +532 nm. No truth is read.
    """
    assert np.iscomplexobj(illum) and np.isfinite(illum).all()
    ck=t.load(model,map_location='cpu',weights_only=True)
    net=Interaction(ck['cfg']['input_channels']).to(memory_format=t.channels_last)
    net.load_state_dict(ck['state'])
    net.eval().requires_grad_(False)
    board=Board(widths,illum)
    out=board.base.clone()
    out[0]=board.base[0]+board.prior if physics_only else board.run(net)
    assert t.isfinite(out).all() and not out[:,~board.mask].any()
    return out.numpy()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('widths',type=Path)
    p.add_argument('fields',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--model',type=Path,default=D/'model.pt',help='residual checkpoint for this run')
    p.add_argument('--raw',action='store_true',help='apply known Gaussian illumination to unweighted R15 pred.npy')
    p.add_argument('--physics-only',action='store_true')
    a=p.parse_args()
    t.set_num_threads(4)
    if a.output.exists():
        p.error('Output already exists')
    fields=np.load(a.fields)
    if a.raw:
        x=(np.arange(M)-1194.5)*.0418
        fields*=np.exp(-(x[:,None]**2+x[None,:]**2)/(86**2)).astype('f4')*np.complex64(np.exp(-2.8252379368543514j))
    result=predict(np.load(a.widths),fields,model=a.model,physics_only=a.physics_only)
    with a.output.open('xb') as fp:
        np.save(fp,result,allow_pickle=False)

