"""Shared-grid equivalent-source operator for both planes and all polarizations.
The shifted triangular accumulation and projection are exact for a given shared state.
The shared state itself is a controlled approximation to independent padded windows.
"""
from shared import *
import numpy as np
class Whole(DenseEx):
    def __init__(self,network,side=239):
        nn.Module.__init__(self)
        self.n=network
        self.side=side
        self.L=288 if side==239 else 108
        for z in range(2):
            for j in range(3):
                self.register_buffer(f'K{z}{j}',self.compile(z,j),persistent=False)
    @t.no_grad()
    def compile(self,z,j):
        n=self.n
        u=n.basis
        m=u.shape[-1]
        proj=(u@n.prop.view(82**2,2,3,m,m)[:,z,j]@u.T).contiguous().view(82,82,50,50)
        kernel=t.zeros(100,90,90,dtype=t.complex64,device=u.device)
        for i in range(5):
            for k in range(5):
                a=2*(4-i);b=2*(4-k)
                sub=proj[:,:,i*10:i*10+10,k*10:k*10+10].reshape(82,82,100).permute(2,0,1)
                kernel[:,a:a+82,b:b+82]+=sub*((3-abs(i-2))*(3-abs(k-2))/81)
        poly=kernel.view(100,45,2,45,2).permute(2,4,0,1,3).reshape(4,100,45,45)
        return t.fft.fft2(poly.flip(-2,-1),s=(self.L,self.L)).contiguous()
    def project(self,fft,k):
        return sum(fft[:,i:i+1]*k[i] for i in range(4))
    def unpack(self,z):
        y=t.fft.ifft2(z)[:,:,44:44+self.side,44:44+self.side]
        return t.complex(F.pixel_shuffle(y.real,10),F.pixel_shuffle(y.imag,10))[:,0]
    def forward(self,x):
        n=self.n
        h,mat=self.state_on_grid(x)
        src=n.source[0](h).float()
        s=t.fft.fft2(t.complex(src[:,:8],src[:,8:]),s=(self.L,self.L))
        a,b=s[:,:4],s[:,4:]
        local=n.received(h[:,:,21:-21,21:-21])[:,:,1:-1,1:-1]
        gate=.5+t.tanh(n.response(mat[:,:,22:-22,22:-22]))
        term=n.local(local*gate).float().reshape(len(x),2,3,2,10*self.side,10*self.side)
        y=t.complex(term[:,:,:,0],term[:,:,:,1])
        for z in (0,1):
            g,k,l=[getattr(self,f'K{z}{j}') for j in range(3)]
            y[:,z,0]+=self.unpack(self.project(a,g))+t.complex(n.bg[0,0,0],n.bg[0,0,1])*n.plane[z]
            y[:,z,1]+=self.unpack(self.project(b,g))
            y[:,z,2]+=self.unpack(self.project(a,k)+self.project(b,l))
        return y
    @t.inference_mode()
    def mirror(self,width):
        # Single full layout. Undo coordinate and vector transformations.
        x=width[None]
        y=self(x)[0]
        for axes in ((-1,),(-2,),(-1,-2)):
            p=self(x.flip(axes))[0].flip(axes)
            if -1 in axes:p[:,1:]*=-1
            if -2 in axes:p[:,1]*=-1
            y+=p
        y*=.25
        return y
    @t.inference_mode()
    def optical(self,w):
        y=self.mirror(t.tensor(w,dtype=t.float32,device=self.n.bg.device)).cpu().numpy()
        axis=(np.arange(2390)-1194.5)*.0418
        gain=np.exp(-(axis[:,None]**2+axis[None,:]**2)/86**2).astype('f4')*np.complex64(np.exp(-2.8252379368543514j))
        return y*(gain*((w>0).repeat(10,0).repeat(10,1)))
