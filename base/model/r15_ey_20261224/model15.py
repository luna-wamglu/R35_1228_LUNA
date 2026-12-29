"""R15 uses the pinned R10-C backbone and optional zero-start complex Ey head."""
import sys,hashlib
from pathlib import Path
import torch as t
from torch import nn
D=Path(__file__).resolve().parent
W=D.parent
T=W/'r10_dense_20261222'
R7DIR=W/'r7_multiscale/r7'
sys.path.insert(0,str(R7DIR))
from net import R7
BASE=T/'runs/C/model.pt'
BASE_HASH='220b4c1455d74f9592798f66fbf981d96777f49ea4c4d752ebdc78aac5f41da6'

class EyModel(R7):
    def __init__(self,side):
        super().__init__(side)
        self.ey=nn.Sequential(nn.Conv2d(192,128,3),nn.Tanh(),
                              nn.Conv2d(128,400,1),nn.PixelShuffle(10))
        nn.init.zeros_(self.ey[2].weight)
        nn.init.zeros_(self.ey[2].bias)
        self.to(memory_format=t.channels_last)

    # Identical through the original R7 local field readout.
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
        field=z+t.complex(local[:,:,:,0],local[:,:,:,1])
        d=self.ey(small).float().reshape(B,2,2,50,50)*.08
        return t.stack([field[:,:,0],field[:,:,1]+t.complex(d[:,:,0],d[:,:,1]),field[:,:,2]],dim=2)

def load_model(checkpoint,device='cpu'):
    ck=t.load(checkpoint,map_location='cpu',weights_only=True)
    cls=EyModel if 'ey.0.weight' in ck['state'] else R7
    model=cls(ck['side'])
    model.load_state_dict(ck['state'],strict=True)
    return model.to(device).eval().requires_grad_(False)

def initial(head=False,side=41,device='cuda'):
    assert hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_HASH
    model=(EyModel if head else R7)(side)
    params=t.load(BASE,map_location='cpu',weights_only=True)['state']
    missing,extra=model.load_state_dict(params,strict=False)
    assert not extra and set(missing)=={k for k in model.state_dict() if k.startswith('ey.')}
    return model.to(device).train()
