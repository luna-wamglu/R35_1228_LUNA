"""Width-controlled spatial transport with a linear or bounded incoming signal."""
import torch as t
from torch import nn
from round3_model import sampling


class Scatter(nn.Module):
    def __init__(self,c,bounded):
        super().__init__()
        self.bounded=bounded
        self.spatial=nn.Conv2d(c,c,3,padding=1)
        self.gate=nn.Conv2d(c,c,1)
        self.mix=nn.Conv2d(c,c,1)

    def forward(self,state,material):
        v=self.spatial(state)
        if self.bounded:
            v=t.tanh(v)
        return state+self.mix(v*(0.5+t.tanh(self.gate(material))))


class Net(nn.Module):
    def __init__(self,key,device):
        super().__init__()
        assert key in ('scatter','bounded')
        c=192
        self.embed=nn.Sequential(nn.Conv2d(8,c,1),nn.Tanh())
        self.blocks=nn.ModuleList(Scatter(c,key=='bounded') for i in range(8))
        self.source=nn.Sequential(nn.Conv2d(c,16,1),nn.PixelShuffle(2))
        self.bg=nn.Parameter(t.zeros(1,1,2))
        self.received=nn.Conv2d(c,384,3,padding=1)
        self.response=nn.Conv2d(c,384,1)
        self.local=nn.Sequential(nn.Conv2d(384,1200,1),nn.PixelShuffle(10))
        for l in (self.source[0],self.local[0]):
            nn.init.normal_(l.weight,std=.005)
            nn.init.zeros_(l.bias)
        self.register_buffer('prop',sampling(2,device),persistent=False)
        self.to(memory_format=t.channels_last)

    def forward(self,x):
        occ=(x>0).float()
        w=(x-187.5)/97.5
        f=[occ,w,w.square(),w**3,t.sin(3*w),t.cos(3*w),t.sin(6*w),t.cos(6*w)]
        h=material=self.embed((t.stack(f,-1)*occ.unsqueeze(-1)).permute(0,3,1,2))
        for block in self.blocks:
            h=block(h,material)
        B=len(x)
        raw=self.source(h).reshape(B,2,968).transpose(1,2)
        coef=t.view_as_complex(t.cat((raw,self.bg.expand(B,1,2)),1).contiguous())
        phys=(coef@self.prop).reshape(B,2,3,110,110)
        local=self.local(self.received(h)*(0.5+t.tanh(self.response(material))))
        local=local.reshape(B,2,3,2,110,110)
        return phys+t.complex(local[:,:,:,0],local[:,:,:,1])
