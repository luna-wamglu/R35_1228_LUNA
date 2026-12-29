"""High-deflection full-array inference. Input: 27x27 or 61x61 square post widths [y,x] in nm.
Output: +532 nm [Ex,Ey], complex64, divided by the incident phasor and Gaussian envelope.
"""
from pathlib import Path
import json,sys,hashlib,argparse
import numpy as np
import torch as t
import torch.nn.functional as F
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'base'))
from shared import DenseEx
from infer import load_model
S64=D/'base/model/r15_ey_20261224/runs/S64r/model.pt'
FLIPS=((),(-1,),(-2,),(-1,-2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def setup():
    t.set_num_threads(6)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
class Tangential(DenseEx):
    def __init__(self,model,side):
        super().__init__(model,side)
        # Linear convolution valid crop starts at 44. No circular wrap within this crop.
        self.L=72 if side==27 else 108
        assert side in (27,61) and self.L>=side+44
        if side==27:self.kernel=self.compile_kernel()
    def forward(self,x):
        h,mat=self.state_on_grid(x)
        b=len(x)
        n=self.n
        a=n.source[0](h).float()
        u=t.complex(a[:,:8],a[:,8:]).reshape(2*b,4,*a.shape[2:])
        z=self.propagate(u).view(b,2,self.side*10,self.side*10)
        local=n.received(h[:,:,21:-21,21:-21])[:,:,1:-1,1:-1]
        gate=.5+t.tanh(n.response(mat[:,:,22:-22,22:-22]))
        head=n.local[0]
        y=F.pixel_shuffle(F.conv2d(local*gate,head.weight[600:1000],head.bias[600:1000]),10).float()
        ex=z[:,0]+t.complex(y[:,0],y[:,1])+t.complex(n.bg[0,0,0],n.bg[0,0,1])*n.plane[1]
        ey=z[:,1]+t.complex(y[:,2],y[:,3])
        return t.stack((ex,ey),1)
    def orient(self,w,ax):
        z=self(w.flip(ax)).flip(ax)
        if len(ax)==1:z=t.stack([z[:,0],-z[:,1]],1)
        return z
    def mirror(self,w):
        return t.stack([self.orient(w,ax) for ax in FLIPS]).mean(0)
def create(side,device,weight=S64):
    return Tangential(load_model(weight,device),side).eval().requires_grad_(False)
@t.inference_mode()
def predict(w,device='cpu',folder=D/'models'):
    if w.shape not in ((27,27),(61,61)) or not np.all((w>=90)&(w<=285)):
        raise ValueError('Expected a full 27x27 or 61x61 grid with 90-285 nm widths')
    choice=json.loads((folder/'chosen.json').read_text())
    a=t.as_tensor(w.astype('f'),device=device)[None]
    fields=[]
    for item in choice['members']:
        ck=folder/item['file']
        assert sha(ck)==item['sha256']
        fields.append(create(len(w),device,ck).mirror(a)[0]*item['weight'])
    assert abs(sum(z['weight'] for z in choice['members'])-1)<1.e-7
    return sum(fields).cpu().numpy()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('widths',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args()
    setup()
    y=predict(np.load(args.widths,allow_pickle=False),args.device)
    with args.output.open('xb') as f:np.save(f,y)
    print(y.shape,y.dtype,flush=True)
