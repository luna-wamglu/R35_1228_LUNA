"""Local Ex532 inference from widths. No FDTD truth input required."""
from pathlib import Path
import time,argparse,os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import torch as t
import numpy as np
from shared import DenseEx
from full_operator import Whole
from globalnet import GlobalNet,Resample,build_features
import guard,predict,infer
from focus_head import apply_head
D=Path(__file__).resolve().parent
P=D/'weights'
FLIPS=((),(-1,),(-2,),(-2,-1))
def load_global(path,dev):
    z=t.load(P/path,map_location='cpu',weights_only=True)
    net=GlobalNet(z['kind'],z['side'])
    net.load_state_dict(z['state'])
    return net.to(dev).eval().requires_grad_(False)
def refine(net,op,x):
    raw=t.stack([net(x.flip(d)).flip(d) for d in FLIPS]).mean(0)
    return op.reconstruct(raw)
class RandomEx:
    def __init__(self,device='cpu'):
        self.device=device
        self.net=DenseEx(infer.load_model(P/'student.pt',device))
        self.heads=[load_global(n,device) for n in ['random28.pt','random29.pt']]
        self.op=Resample(61,device)
    @t.inference_mode()
    def __call__(self,w,single=False):
        if w.shape!=(61,61) or not np.all((w>=90)&(w<=285)):raise ValueError('Expected 61 x 61 widths from 90 to 285 nm')
        widths=t.tensor(w[None],dtype=t.float32,device=self.device)
        flips=[()] if single else FLIPS
        p=t.stack([self.net(widths.flip(d)).flip(d) for d in flips]).mean(0)
        x=build_features(widths,p)
        return (p+.5*(refine(self.heads[0],self.op,x)+refine(self.heads[1],self.op,x)))[0].cpu().numpy()
class OpticalEx:
    def __init__(self,device='cpu',fast=False):
        self.device=device
        self.fast=fast
        self.net=infer.load(device)
        if fast:self.net=Whole(self.net)
        else:
            self.head=load_global('tweezer29.pt',device)
            self.op=Resample(239,device)
        self.coef=t.tensor(np.load(P/'joint.npy'),device=device)
    @t.inference_mode()
    def frontend(self,w):
        if self.fast:return self.net.optical(w)
        x=infer.layout(self.net,w,batch=64)
        for k in FLIPS[1:]:
            a=infer.layout(self.net,np.flip(w,k).copy(),batch=64)
            a=np.flip(a,k).copy()
            if -1 in k:a[:,1:]*=-1
            if -2 in k:a[:,1]*=-1
            x+=a
        return x*.25
    @t.inference_mode()
    def postprocess(self,w,x):
        import correction as c
        s=predict.predict(w,x,P/'short.pt')
        y=guard.apply(x,s)[0]
        y[0]=c.update(w,x,y)
        wt=t.tensor(w,dtype=t.float32,device=self.device)
        z=t.tensor(y[:1],device=self.device)
        out=apply_head(wt,z,self.coef)
        if not self.fast:
            h=build_features(wt[None],z,t.tensor(x[None,0,0],device=self.device))
            out=out+refine(self.head,self.op,h)[0]
        return out.cpu().numpy()
    @t.inference_mode()
    def __call__(self,w):
        import correction as c
        if w.shape!=(239,239) or not np.all((w==0)|((w>=90)&(w<=285))):raise ValueError('Expected 239 x 239 widths, 0 for empty')
        if not np.array_equal((w>0).repeat(10,0).repeat(10,1),c.ev.ap):raise ValueError('Aperture differs from 100 um benchmark')
        return self.postprocess(w,self.frontend(w))
def setup():
    t.set_num_threads(6)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('type',choices=('random','tweezer'))
    p.add_argument('widths',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--fast',action='store_true',help='Share full optical backbone features across windows')
    p.add_argument('--single',action='store_true',help='Run the random-layout backbone once instead of four times')
    a=p.parse_args()
    if a.type=='random' and a.fast or a.type=='tweezer' and a.single:p.error('Use --fast only on tweezers, --single only on random')
    if a.output.exists():p.error('Will not overwrite output')
    setup()
    w=np.load(a.widths,allow_pickle=False)
    tic=time.perf_counter()
    if a.type=='random':z=RandomEx(a.device)(w,a.single)
    else:z=OpticalEx(a.device,a.fast)(w)
    assert z.dtype==np.complex64 and np.isfinite(z).all()
    print(a.type,z.shape,z.dtype,'seconds with model construction',time.perf_counter()-tic,flush=True)
    with a.output.open('xb') as f:np.save(f,z)
if __name__=='__main__':main()
