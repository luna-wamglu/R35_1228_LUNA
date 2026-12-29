"""Full-grid equivalent-source operator: accumulate the 25 shifted propagators into
a single 4-input / 100-output circular convolution. Only valid outputs retained.
"""
import torch as t
from torch import nn
from torch.nn import functional as F
import math
class DenseEx(nn.Module):
    def __init__(self,network,side=61):
        super().__init__()
        self.n=network
        self.side=side
        self.L=108 if side==61 else 288
        self.register_buffer('kernel',self.compile_kernel(),persistent=False)
    @t.no_grad()
    def compile_kernel(self):
        n=self.n
        u=n.basis
        m=u.shape[-1]
        proj=(u@n.prop.view(82**2,2,3,m,m)[:,1,0]@u.T).contiguous().view(82,82,50,50)
        K=t.zeros(100,90,90,dtype=t.complex64,device=u.device)
        for i in range(5):
            for j in range(5):
                a=2*(4-i);b=2*(4-j)
                q=proj[:,:,i*10:i*10+10,j*10:j*10+10].reshape(82,82,100).permute(2,0,1)
                K[:,a:a+82,b:b+82]+=q*((3-abs(i-2))*(3-abs(j-2))/81)
        k=K.view(100,45,2,45,2).permute(2,4,0,1,3).reshape(4,100,45,45)
        return t.fft.fft2(k.flip(-2,-1),s=(self.L,self.L)).contiguous()
    def state_on_grid(self,x):
        x=F.pad(x,(22,)*4)
        occ=(x>0).float()
        w=(x-187.5)/97.5
        f=[occ,w,w.square(),w**3,t.sin(3*w),t.cos(3*w),t.sin(6*w),t.cos(6*w)]
        h=mat=self.n.embed((t.stack(f,-1)*occ.unsqueeze(-1)).permute(0,3,1,2))
        for block in self.n.blocks:h=block(h,mat)
        return self.n.context(h),mat
    def sources(self,h):
        # Keep only the x-polarized transverse equivalent source. PixelShuffle maps
        # its 4 real and 4 imaginary sublattice channels to the subcell grid.
        g=self.n.source[0](h).float()
        return t.complex(g[:,0:4],g[:,8:12])
    def propagate(self,src):
        a=t.fft.fft2(src,s=(self.L,self.L))
        z=sum(a[:,i:i+1]*self.kernel[i] for i in range(4))
        z=t.fft.ifft2(z)[:,:,44:44+self.side,44:44+self.side]
        return t.complex(F.pixel_shuffle(z.real,10),F.pixel_shuffle(z.imag,10))[:,0]
    @t.no_grad()
    def verify(self,src):
        # Explicitly contract 25 shifts for one output cell with *the same* global source map.
        n=self.n
        u=n.basis;m=u.shape[-1]
        v=t.complex(F.pixel_shuffle(src.real,2),F.pixel_shuffle(src.imag,2))[:,0]
        a=self.side//2
        ans=0
        for i in range(5):
            for j in range(5):
                b=2*(a+4-i);c=2*(a+4-j)
                s=v[:,b:b+82,c:c+82].flatten(1)
                y=(s@n.prop.view(82**2,2,3,-1)[:,1,0]).view(-1,m,m)
                ans=ans+(u[10*i:10*i+10]@y@u[10*j:10*j+10].T)*((3-abs(i-2))*(3-abs(j-2))/81)
        check=self.propagate(src)[:,10*a:10*a+10,10*a:10*a+10]
        return ((check-ans).norm()/ans.norm()).item()
    def forward(self,x):
        n=self.n
        h,mat=self.state_on_grid(x)
        src=self.sources(h)
        p=self.propagate(src)
        local=n.received(h[:,:,21:-21,21:-21])[:,:,1:-1,1:-1]
        gate=.5+t.tanh(n.response(mat[:,:,22:-22,22:-22]))
        a=n.local[0]
        y=F.pixel_shuffle(F.conv2d(local*gate,a.weight[600:800],a.bias[600:800]),10).float()
        return p+t.complex(n.bg[0,0,0],n.bg[0,0,1])*n.plane[1]+t.complex(y[:,0],y[:,1])
