from pathlib import Path
import torch as t, numpy as np,sys,hashlib
from torch import nn
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from round6_net import Scatter
BASE=ROOT/'results/round6/regular_53003/step19200.pt'
def base_state():
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()=='98827c166815ffeb9045644087f99aeebfd148f69c8453e64e1ecaef0a391c01'
    return t.load(BASE,map_location='cpu',weights_only=True)['state']

class Context(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.proj=nn.Conv2d(c,48,1)
        self.blocks=nn.ModuleList(nn.Conv2d(48,48,3,padding=i,dilation=i) for i in (3,6,10))
        self.read=nn.Conv2d(48,c,1)
        nn.init.zeros_(self.read.weight);nn.init.zeros_(self.read.bias)
    def forward(self,h):
        z=t.tanh(self.proj(h))
        for b in self.blocks:z=z+t.tanh(b(z))
        return h+self.read(z)
class R7(nn.Module):
    def __init__(self,side):
        super().__init__()
        assert side in (41,61)
        self.side=side;c=192
        self.embed=nn.Sequential(nn.Conv2d(8,c,1),nn.Tanh())
        self.blocks=nn.ModuleList(Scatter(c,False) for _ in range(8))
        self.source=nn.Sequential(nn.Conv2d(c,16,1),nn.PixelShuffle(2))
        self.bg=nn.Parameter(t.zeros(1,1,2))
        self.received=nn.Conv2d(c,384,3,padding=1)
        self.response=nn.Conv2d(c,384,1)
        self.local=nn.Sequential(nn.Conv2d(384,1200,1),nn.PixelShuffle(10))
        self.context=Context(c)
        prop=t.from_numpy(np.load(D/f'prop{side}.npy')).flatten(1)
        basis=t.from_numpy(np.load(D/f'basis{side}.npy')).cfloat()
        self.register_buffer('prop',prop,persistent=False)
        self.register_buffer('basis',basis,persistent=False)
        self.register_buffer('plane',t.exp(2j*t.pi*t.tensor([.1,.532])/1.0618),persistent=False)
        self.to(memory_format=t.channels_last)
    def init_r6(self):
        missing,extra=self.load_state_dict(base_state(),strict=False)
        assert not extra and all(k.startswith('context.') for k in missing)
        return self
    def forward(self,x):
        B=len(x);n=self.side
        assert x.shape[1:]==(n,n)
        occ=(x>0).float()
        w=(x-187.5)/97.5
        f=[occ,w,w.square(),w**3,t.sin(3*w),t.cos(3*w),t.sin(6*w),t.cos(6*w)]
        h=material=self.embed((t.stack(f,-1)*occ.unsqueeze(-1)).permute(0,3,1,2))
        for block in self.blocks:h=block(h,material)
        h=self.context(h)
        # Dense field in center from all 4*n^2 equivalent source sites.
        raw=self.source(h).float().reshape(B,2,2,-1)
        coef=t.complex(raw[:,0],raw[:,1])
        u=self.basis;m=u.shape[-1]
        s=(coef@self.prop).view(B,2,2,3,m,m)
        z=t.stack([s[:,0,:,0],s[:,1,:,0],s[:,0,:,1]+s[:,1,:,2]],2)
        z=u@z@u.T
        bg=t.complex(self.bg[0,0,0],self.bg[0,0,1])
        z[:,:,0]=z[:,:,0]+(self.plane*bg)[None,:,None,None]
        # 7x7 footprint for the last local 3x3 convolution
        a=n//2
        small=h[:,:,a-3:a+4,a-3:a+4]
        received=self.received(small)[:,:,1:6,1:6]
        gate=.5+t.tanh(self.response(material[:,:,a-2:a+3,a-2:a+3]))
        local=self.local(received*gate).float().reshape(B,2,3,2,50,50)
        return z+t.complex(local[:,:,:,0],local[:,:,:,1])
def load_model(checkpoint,device='cpu'):
    ck=t.load(checkpoint,map_location='cpu',weights_only=True)
    model=R7(ck['side'])
    model.load_state_dict(ck['state'])
    return model.to(device).eval().requires_grad_(False)
