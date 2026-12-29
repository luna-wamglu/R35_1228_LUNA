import torch as t
from torch import nn
from optics import matrix

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.branch=nn.Sequential(nn.Conv2d(64,64,3,dilation=d,padding=d),nn.Tanh(),nn.Conv2d(64,64,1))
    def forward(self,x):
        return x+self.branch(x)

class FieldNet(nn.Module):
    """A: transverse equivalent sources, B: direct field, C: sum of both."""
    def __init__(self,kind,device):
        super().__init__()
        assert kind in 'ABC'
        self.kind=kind
        self.trunk=nn.Sequential(nn.Conv2d(8,64,1),nn.Tanh(),*[Block(d) for d in (1,1,2,1)])
        if kind in 'AC':
            self.source=nn.Conv2d(64,4,1)
            nn.init.normal_(self.source.weight,std=.005)
            nn.init.zeros_(self.source.bias)
            self.bg=nn.Parameter(t.zeros(1,1,2))
            self.register_buffer('prop',matrix(128,device).to(t.complex64),persistent=False)
        if kind in 'BC':
            self.readout=nn.Sequential(nn.Conv2d(64,128,1),nn.SiLU(),
                                        nn.Conv2d(128,1200,1),nn.PixelShuffle(10))
            nn.init.normal_(self.readout[2].weight,std=.005)
            nn.init.zeros_(self.readout[2].bias)
    def forward(self,width):
        occupied=(width>0).float()
        w=(width-187.5)/97.5
        features=t.stack([occupied,w,w.square(),w**3,t.sin(3*w),t.cos(3*w),t.sin(6*w),t.cos(6*w)],1)
        h=self.trunk(features*occupied[:,None])
        b=len(w)
        result=0
        if self.kind in 'AC':
            coeff=self.source(h).reshape(b,2,242).transpose(1,2)
            s=t.view_as_complex(t.cat([coeff,self.bg.expand(b,1,2)],dim=1).contiguous())
            result=(s@self.prop).reshape(b,2,3,110,110)
        if self.kind in 'BC':
            xy=self.readout(h).reshape(b,2,3,2,110,110)
            result=result+t.complex(xy[:,:,:,0],xy[:,:,:,1])
        return result
