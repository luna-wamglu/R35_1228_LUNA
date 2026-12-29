"""Spatially resolved correctors for a frozen two-dimensional complex Ex field.
No validation / reference files needed for inference. Torch float32 and complex64.
"""
import math
import torch as t
from torch import nn
import torch.nn.functional as F
PI=math.pi
def ramp(x,a,b):
    return .5-.5*t.cos(PI*((x-a)/(b-a)).clamp(0.,1.))
def cs(z):return z.real.square()+z.imag.square()
def split(z):return t.cat([z.real,z.imag],dim=1)
def grid(L,step=.209):
    f=t.fft.fftfreq(L,d=step)*1.0618
    y,x=t.meshgrid(f,f,indexing='ij')
    q=t.hypot(x,y)
    return q,x,y
def transfer(q,d):
    return t.exp((2j*PI*d/1.0618)*t.sqrt((1-q.square()).to(t.complex64)))
def padcrop(x,n):
    return x[...,:n,:n]
def coarse(x):
    b,m,_=x.shape
    return x.reshape(b,m//5,5,m//5,5).mean((2,4))
def build_features(w,base,near=None):
    """[B,n,n] widths, [B,10n,10n] complex near/far predictions."""
    mask=w>0
    u=(w.float()-187.5)/97.5
    h=t.stack([mask,mask*u,mask*(u**2-.34),mask*t.sin(3*u),mask*t.cos(3*u),
               mask*t.sin(6*u),mask*t.cos(6*u),mask*t.sin(10*u),mask*t.cos(10*u)],1)
    h=h.repeat_interleave(2,-1).repeat_interleave(2,-2)
    z=coarse(base)[:,None]
    planes=[h,z.real,z.imag,z.abs()]
    if near is not None:
        a=coarse(near)[:,None]
        planes.extend([a.real,a.imag,a.abs()])
    return t.cat(planes,1).contiguous()
class FourierBlock(nn.Module):
    """Fourier convolution with learnable radial functions plus azimuthal cos(2 theta).
    Pointwise projection before and after these depthwise spectral filters mixes channels.
    """
    def __init__(self,c,L):
        super().__init__()
        self.L=L
        q,x,y=grid(L)
        centers=t.tensor([0.,.36,.58,.715,.815,.9,.965,1.,1.035,1.10,1.22,1.38,1.60,2.])
        # Nonuniform hat functions; interpolation rather than one weight for each FFT pixel.
        u=t.searchsorted(centers,q,right=True).clamp(1,len(centers)-1)
        s=((q-centers[u-1])/(centers[u]-centers[u-1])).clamp(0,1)
        b=F.one_hot(u-1,len(centers))*(1-s[...,None])+F.one_hot(u,len(centers))*s[...,None]
        b=b*(1-ramp(q,1.55,2.))[...,None]
        t2=(x.square()-y.square())/(q.square()+.00001)
        self.register_buffer('basis',t.cat((b,b*t2[...,None]),-1).reshape(L*L,-1).T.contiguous(),persistent=False)
        self.weight=nn.Parameter(t.randn(c,self.basis.shape[0])*.6)
        self.before=nn.Conv2d(c,c,1)
        self.after=nn.Conv2d(c,c,1)
        self.point=nn.Conv2d(c,c,1)
    def forward(self,z):
        n=z.shape[-1]
        filt=(self.weight@self.basis).reshape(1,-1,self.L,self.L)
        spec=t.fft.fft2(self.before(z),s=(self.L,self.L))
        a=padcrop(t.fft.ifft2(spec*filt).real,n)
        return z+F.gelu(self.point(z)+self.after(a))
class Scattering(nn.Module):
    """Three updates to a learned scalar equivalent source, with dyadic xx Green coupling.
    This is a surrogate recurrence, not a new Maxwell solve.
    """
    def __init__(self,c,L,rounds=3):
        super().__init__()
        self.rounds=rounds
        self.L=L
        q,x,y=grid(L)
        kz=t.sqrt((1.-q*q+.018j).to(t.complex64))
        a=transfer(q,.15)*(1.-x.square())/kz
        # Distinguish the far tail of the interactions from their near part.
        d=t.fft.fftfreq(L)*L*.209
        rad=t.hypot(d[None,:],d[:,None])
        k=t.fft.ifft2(a)
        kernels=[]
        for win in (ramp(rad,.16,.45),ramp(rad,5.75,8.25)):
            sp=t.fft.fft2(k*win)
            kernels.append(sp/sp.abs().square().mean().sqrt().clamp_min(.06))
        self.register_buffer('G',t.stack(kernels)[None],persistent=False)
        self.src=nn.Conv2d(c,4,1)
        self.chi=nn.Conv2d(c,4,1)
        self.merge=nn.Conv2d(8,c,1)
        self.register_buffer('H',transfer(q,.432),persistent=False)
    def forward(self,z,mask):
        n=z.shape[-1]
        a,b=self.src(z).chunk(2,1)
        init=t.complex(a,b)*mask
        c,d=self.chi(z).tanh().chunk(2,1)
        chi=.18*t.complex(c,d)*mask
        source=init
        for _ in range(self.rounds):
            scattered=padcrop(t.fft.ifft2(t.fft.fft2(source,s=(self.L,self.L))*self.G),n)
            source=init+chi*scattered
        outgoing=padcrop(t.fft.ifft2(t.fft.fft2(source,s=(self.L,self.L))*self.H),n)
        return z+F.gelu(self.merge(t.cat([split(scattered),split(outgoing)],1)))
class GlobalNet(nn.Module):
    def __init__(self,kind,side=61,c=24):
        super().__init__()
        self.kind=kind
        self.side=side
        self.L=144 if side==61 else 512
        self.gain=.10 if side==61 else .032
        self.start=nn.Sequential(nn.Conv2d(12 if side==61 else 15,c,3,padding=1),nn.GELU(),
                                 nn.Conv2d(c,c,3,padding=1),nn.GELU())
        if kind=='r28':
            self.globalblock=nn.Sequential(FourierBlock(c,self.L),FourierBlock(c,self.L))
        elif kind=='r29':
            self.scatter=Scattering(c,256 if side==61 else 960)
        elif kind=='r31':
            # Three scales: 2x2 within-cell, single-cell and surrounding context.
            self.local=nn.Conv2d(c,c,3,padding=1)
            self.reduce=nn.Conv2d(c,c,3,padding=1)
            self.dil=nn.Sequential(nn.Conv2d(c,c,3,dilation=3,padding=3),nn.GELU(),
                                   nn.Conv2d(c,c,3,dilation=6,padding=6))
            self.glob=FourierBlock(c,self.L//2)
            self.join=nn.Conv2d(c*3,c,1)
        else:raise ValueError(kind)
        self.tail=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.GELU(),nn.Conv2d(c,2,1))
        nn.init.zeros_(self.tail[-1].weight)
        nn.init.zeros_(self.tail[-1].bias)
    def forward(self,x):
        mask=x[:,:1]
        z=self.start(x)*mask
        if self.kind=='r28': z=self.globalblock(z)
        elif self.kind=='r29':z=self.scatter(z,mask)
        elif self.kind=='r31':
            a=F.gelu(self.reduce(F.avg_pool2d(z,2)))
            # Dilation and Fourier paths share the cell-level features.
            b=t.cat((self.dil(a),self.glob(a)),1)
            v=F.interpolate(b,scale_factor=2,mode='bilinear',align_corners=False)
            z=z+F.gelu(self.join(t.cat([self.local(z),v],1)))
        v=self.tail(z)*self.gain*mask
        return t.complex(v[:,0],v[:,1])
class Resample:
    """Physical low-pass reconstruction on the 41.8 nm fine-pixel grid."""
    def __init__(self,side,device):
        self.L=L=144 if side==61 else 512
        self.n=10*side
        self.optical=side==239
        q,x,y=grid(L)
        win=1-ramp(q,1.32,1.65)
        if self.optical:win=win*ramp(q,.73,.78)
        self.filter=win.to(device)
        shift=t.exp(-2j*PI*2*.0418*(x+y)/1.0618)
        self.phase=shift.to(device)
        self.band=((q>=.70)&(q<1.1)).to(device)
        if self.optical:
            axis=(t.arange(self.n,device=device)-(self.n-1)/2)*.0418
            self.ap=1-ramp(t.hypot(axis[:,None],axis[None,:]),46.8,49.15)
    def reconstruct(self,delta):
        L=self.L
        s=t.fft.fft2(delta,s=(L,L))*self.filter*self.phase*25
        p=t.fft.ifftshift(F.pad(t.fft.fftshift(s,dim=(-2,-1)),(2*L,)*4),dim=(-2,-1))
        img=padcrop(t.fft.ifft2(p),self.n)
        return img*self.ap if self.optical else img
    def adjoint(self,target):
        L=self.L
        freq=t.fft.fft2(target*self.ap if self.optical else target,s=(5*L,5*L))
        idx=t.arange(-L//2,L//2,device=target.device)%(5*L)
        cut=t.fft.ifftshift(freq[:,idx[:,None],idx[None,:]],dim=(-2,-1))
        return padcrop(t.fft.ifft2(cut*self.phase.conj()/25),self.n//5)
    def loss(self,delta,goal):
        L=self.L
        f=t.fft.fft2(delta,s=(L,L))*self.filter
        g=t.fft.fft2(goal,s=(L,L))
        wt=1.+1.5*self.band
        if self.optical:wt=wt*self.filter
        return (cs(f-g)*wt).mean()/(cs(g)*wt).mean().clamp_min(1e-6)
