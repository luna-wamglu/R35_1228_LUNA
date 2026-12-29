"""Symmetric angular-spectrum sampling at one or four equivalent sources per cell."""
import math
import torch as t
from torch import nn
from model import FieldNet

@t.no_grad()
def sampling(factor,device):
    assert factor in (1,2)
    n=128*factor; pitch=.418/factor; ns=11*factor; stride=10//factor
    # Equal half weights on the +-Nyquist endpoints, identical physical padded side.
    f=t.arange(-n//2,n//2+1,device=device,dtype=t.float64)/(n*pitch)
    ky,kx=t.meshgrid(f,f,indexing='ij')
    kz=(1/1.0618**2-kx**2-ky**2).cdouble().sqrt()
    assert kz.abs().min()>1e-6
    size=110+(ns-1)*stride
    d=(t.arange(size,device=device,dtype=t.float64)-(size-1)/2)*.0418
    F=t.exp(2j*math.pi*d[:,None]*f[None,:])/n
    F[:,0]*=.5;F[:,-1]*=.5
    ij=t.arange(110,device=device)[None,:]+stride*(ns-1-t.arange(ns,device=device)[:,None])
    def impulse(T):
        z=(F@T@F.T).cfloat()
        return z[ij[:,None,:,None],ij[None,:,None,:]].reshape(ns**2,12100)
    count=ns**2
    M=t.zeros(2*count+1,2,3,12100,device=device,dtype=t.complex64)
    for k,z in enumerate((.1,.532)):
        a=t.exp(2j*math.pi*z*kz)
        M[:count,k,0]=M[count:2*count,k,1]=impulse(a)
        M[:count,k,2]=impulse(-kx/kz*a)
        M[count:2*count,k,2]=impulse(-ky/kz*a)
        M[-1,k,0]=complex(math.cos(2*math.pi*z/1.0618),math.sin(2*math.pi*z/1.0618))
    return M.flatten(1)

class SubField(FieldNet):
    def __init__(self,factor,kind,device):
        super().__init__('C',device)
        self.factor=factor
        self.prop=sampling(factor,device)
        if factor==2:
            conv=nn.Conv2d(64,4*factor**2,1)
            nn.init.normal_(conv.weight,std=.005)
            nn.init.zeros_(conv.bias)
            self.source=nn.Sequential(conv,nn.PixelShuffle(factor))
        if kind=='context':
            # Preserve the original local readout and add a zero-initialized spatial skip.
            self.context=nn.Conv2d(64,128,3,padding=1,bias=False)
            nn.init.zeros_(self.context.weight)
    def forward(self,x):
        occ=(x>0).float()
        w=(x-187.5)/97.5
        features=t.stack([occ,w,w.square(),w**3,t.sin(3*w),t.cos(3*w),t.sin(6*w),t.cos(6*w)],1)
        h=self.trunk(features*occ[:,None])
        B=len(x)
        raw=self.source(h).reshape(B,2,-1).transpose(1,2)
        coeff=t.view_as_complex(t.cat((raw,self.bg.expand(B,1,2)),dim=1).contiguous())
        phys=(coeff@self.prop).reshape(B,2,3,110,110)
        z=self.readout[0](h)
        if hasattr(self,'context'):z=z+self.context(h)
        local=self.readout[3](self.readout[2](self.readout[1](z))).reshape(B,2,3,2,110,110)
        return phys+t.complex(local[:,:,:,0],local[:,:,:,1])
