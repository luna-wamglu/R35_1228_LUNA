"""Inference kernels extracted from the actual trained R21 and R24 models."""
import numpy as np
from pathlib import Path
from scipy import fft as ft
from scipy.sparse import csr_matrix
D=Path(__file__).resolve().parent/'weights'
class Geometry:
    a=(np.arange(239)-119)*.418
    ap=(((np.abs(a[:,None])+.1425)**2+(np.abs(a[None,:])+.1425)**2)<=2500.).repeat(10,0).repeat(10,1)
ev=Geometry
from scipy.fft import fft2,ifft2,fftfreq
PIXELS,L=2390,2560
dx=.0418
q1=fftfreq(L,dx)*1.0618
qy,qx=np.meshgrid(q1,q1,indexing='ij')
qr=np.hypot(qy,qx)
active=np.where((qr>=.66)&(qr<1.35))
q=qr[active]
h=np.exp(2j*np.pi*.432/1.0618*np.sqrt((1.-q*q)+0j)).astype('c8')
s=qx[active]/q
v=qy[active]/q
cellphase=(100/L*np.exp(-2j*np.pi*4.5*(qx[active]+qy[active])*dx/1.0618)).astype('c8')
def ramp(a,l,r):
    return (.5-.5*np.cos(np.pi*np.clip((a-l)/(r-l),0,1))).astype('f')
axis=(np.arange(PIXELS)-1194.5)*dx
r=np.hypot(axis[:,None],axis[None,:])
tap=(1-ramp(r,47,49.25))*ev.ap
low=1-ramp(qr,.715,.75)
def fft(x):return fft2(x,s=(L,L),workers=4,norm='ortho')
def back(x):return ifft2(x,workers=4,norm='ortho')[:PIXELS,:PIXELS]
def unpack(u):
    spec=np.zeros((L,L),'c8')
    spec[active]=u
    return back(spec)*tap
def guard_delta(x):
    for _ in range(5):x-=tap*back(fft(x)*low)
    return x
def fine(x):return fft(x)[active]
def cell(x):
    return fft2(x,s=(L//10,L//10),workers=2)[active[0]%(L//10),active[1]%(L//10)]*cellphase
def create(w,x,y):
    # Spectra are aligned at the same physical position, including the cell-center offset.
    c=[fine(x[0,0]),fine(x[1,0]),fine(y[0])]
    ex,d0,d1=c[0],c[1],c[2]
    c=[d1,ex,ex*h-d1,d0-d1]
    for z in (0,1):
        c.extend([fine(x[z,1])*s*v,fine(x[z,2])*s])
    # Explicit incidence profile; no unknown target phases are fitted at inference.
    m=w>0
    r2=(axis.reshape(239,10).mean(1)**2).astype('f')
    g=m*np.exp(-(r2[None,:]+r2[:,None])/86**2)*np.complex64(np.exp(-2.8252379368543514j))
    t=(w.astype('f')-187.5)/97.5
    for a in [g,t*g,np.sin(3*t)*g,np.cos(3*t)*g,np.sin(6*t)*g,np.cos(6*t)*g]:
        c.append(cell(a))
    e=x[0,0].reshape(239,10,239,10).mean((1,3))
    e2=x[1,0].reshape(239,10,239,10).mean((1,3))
    for a in [e,e2,e*t,e2*t,e*np.abs(e)**2,e*np.abs(e2)**2]:
        c.append(cell(a))
    return np.stack(c,1).astype('c8')

knots=np.array([.66,.75,.845,.92,.965,.99,1.01,1.04,1.085,1.16,1.25,1.35])
name_list=['flat','R21','R22']
def matrix(x,scale):
    x=x/scale
    data=np.concatenate([x,x*(s[:,None]**2-.5)*1.45],axis=1)
    j=knots.searchsorted(q,side='right')-1
    w=(q-knots[j])/(knots[j+1]-knots[j])
    col=j[:,None]*data.shape[1]+np.arange(data.shape[1])[None,:]
    col=np.concatenate([col,col+data.shape[1]],axis=1)
    values=np.concatenate([data*(1-w[:,None]),data*w[:,None]],axis=1)
    ptr=np.arange(0,values.size+1,values.shape[1])
    return csr_matrix((values.ravel(),col.ravel(),ptr),shape=(len(q),len(knots)*data.shape[1]))
def outputs(mat,coef,name):
    if name=='R22':
        a=mat@coef[:mat.shape[1]]
        b=h*a+.45*(mat@coef[mat.shape[1]:])
    else:
        a=np.zeros(len(q),'c8')
        b=mat@coef
    return a.astype('c8'),b.astype('c8')

def calc(X,name,folder=D):
    with np.load(folder/(name+'.npz')) as z:
        assert np.array_equal(z['knots'],knots) and z['train']=='R9A'
        mat=matrix(X,z['scale'])
        da,db=outputs(mat,z['coef'],name)
    # Suppress low frequencies preferentially for focusing, and fade at outer rim.
    win=ramp(q,.715,.755)*(1-ramp(q,1.22,1.345))
    xa=unpack(da*win) if name=='R22' else np.zeros((PIXELS,PIXELS),'c8')
    xb=guard_delta(unpack(db*win))
    return xa,xb

N=239
M=10*N
L=2560
WAVE=1.0618
PITCH=.418
ALPHA=.35
WIDTHS=[41,61]
TAGS=['TC275','K3G142','FIELD','MIX','GRAD']

def ramp24(x,a,b):return (.5-.5*np.cos(np.pi*np.clip((x-a)/(b-a),0,1))).astype('f4')

def kernel_bank(side):
    # All interior square shells are identical. Only the last shell changes support.
    assert side in WIDTHS
    y,x=np.mgrid[-30:31,-30:31]
    h=np.maximum(abs(y),abs(x))
    r=np.hypot(x,y).clip(min=1.)
    ks=[]
    for a,b in [(1,4),(5,9),(10,15),(16,side//2)]:
        box=(h>=a)&(h<=b)
        for k in [1.,1.45]:
            for phase in [np.sin,np.cos]:
                for angle in [1,(x*x-y*y)/r**2,2*x*y/r**2]:
                    raw=box*phase(2*np.pi*k*r*PITCH/WAVE)*angle/r
                    ks.append(raw/np.linalg.norm(raw))
    return np.stack(ks).astype('f4')
def design(width,illum,side):
    """One feature vector per occupied cell. No FDTD label is accessed."""
    valid=width>0
    assert width.shape==(239,239) and valid.sum()==44637
    u=(width.astype('f4')-187.5)/97.5
    z=np.stack([valid,u,np.sin(3*u),np.cos(3*u),np.sin(6*u),np.cos(6*u)])*valid
    # Geometry convolution: input 239 and filter 61; zero padded to 300 for no wrap.
    tr=ft.rfft2(z,s=(300,300),workers=4)
    features=[]
    for kernel in kernel_bank(side):
        f=ft.rfft2(kernel,s=(300,300),workers=3)
        v=ft.irfft2(tr*f,workers=4)[:,30:30+N,30:30+N]
        features.append(v[:,valid])
    # Identical local columns in both fits. S64r fields at the receiving cell only.
    raw=z[1:]
    pad=np.pad(raw,((0,0),(1,1),(1,1)))
    for i,j in np.ndindex(3,3):features.append(pad[:,i:i+N,j:j+N][:,valid])
    pooled=illum.reshape(6,N,2,5,N,2,5).mean((3,6)).transpose(0,2,4,1,3).reshape(-1,N,N)
    p=pooled[:,valid]
    features.extend([p.real,p.imag])
    return np.ascontiguousarray(np.vstack(features).T)
class Samples:
    """2x2 complex residual per cell. Restrict the update to the high spatial bands."""
    def __init__(self,valid):
        self.valid=valid
        u=(np.arange(M)-(M-1)/2)*PITCH/10
        r=np.hypot(u[:,None],u[None,:])
        self.taper=1-ramp24(r,46.0,49.0)
        q=ft.fftfreq(L,.0418)*WAVE
        ix=np.arange(-256,256)%L
        self.ix=np.ix_(ix,ix)
        k=np.hypot(q[ix,None],q[None,ix])
        self.h=ramp24(k,.795,.855)*(1-ramp24(k,1.32,1.6))
        self.shift=np.exp(-2j*np.pi*2*.0418*(q[ix,None]+q[None,ix])/WAVE).astype('c8')
    def encode(self,err):
        # Adjoint of spectral interpolation, divided by 25 fine pixels/coarse value.
        f=ft.fft2(err*self.taper,s=(L,L),workers=5)[self.ix]
        coef=ft.ifftshift(f*self.h*self.shift.conj()/25)
        c=ft.ifft2(coef,workers=4)[:2*N,:2*N]
        y=c.reshape(N,2,N,2).transpose(0,2,1,3)[self.valid].reshape(-1,4)
        return np.column_stack([y.real,y.imag])
    def decode(self,c):
        a=np.zeros((N,N,2,2),'c8')
        a[self.valid]=(c[:,:4]+1j*c[:,4:]).reshape(-1,2,2)
        coarse=a.transpose(0,2,1,3).reshape(2*N,2*N)
        q=ft.fftshift(ft.fft2(coarse,s=(512,512),workers=4))
        f=np.zeros((L,L),'c8')
        f[self.ix]=q*self.shift*self.h*25.
        return ft.ifft2(f,workers=5)[:M,:M]*self.taper

def forward(features,model):
    return (((features-model['center'])/model['scale'])@model['coef']).astype('f4')
def correction(width,illum,side,model_path=None):
    with np.load(model_path or D/f'R24_{side}.npz') as m:
        assert int(m['side'])==side
        coeff=forward(design(width,illum,side),m)
    z=Samples(width>0).decode(coeff)
    assert np.isfinite(z).all()
    return z

def update(w,x,y):
    _,first=calc(create(w,x,y),'R21')
    return y[0]+first+correction(w,x,61,D/'R21_R24_61.npz')
