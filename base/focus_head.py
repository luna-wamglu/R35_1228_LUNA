"""Joint Ex / focus / 49-trap training through a fixed physical basis.
Fit on R9-A only. Inputs at deployment are the predicted field and layout."""
import math,torch as t
def basis(w,y):
    u=t.arange(2390,device=y.device,dtype=t.float32)
    axis=(u-1194.5)*.0418/50.
    r2=axis[:,None]**2+axis[None,:]**2
    valid=(w>0).repeat_interleave(10,0).repeat_interleave(10,1)
    x=y[0]
    yield x
    yield x*(r2-.42)
    yield x*(axis[None,:]**2-axis[:,None]**2)
    yield x*(x.abs().square()-.95)
    yield x*((w.float()-187.5)/97.5).repeat_interleave(10,0).repeat_interleave(10,1)
    L=2560
    f=t.fft.fftfreq(L,.0418,device=y.device)*1.0618
    q2=f[None,:].square()+f[:,None].square()
    angular=(f[None,:].square()-f[:,None].square())/(q2+.03)
    ft=t.fft.fft2(x,s=(L,L))
    # Smooth spectral basis spanning focusing and mid-frequency regions.
    for ctr,scale in ((.20,.15),(.45,.14),(.605,.07),(.82,.12),(.985,.075)):
        b=t.exp(-.5*((q2.sqrt()-ctr)/scale)**2)
        for k in (1,angular):
            yield t.fft.ifft2(ft*b*k)[:2390,:2390]*valid
def apply_head(w,y,coef):
    """Torch tensors. Return corrected +532 nm Ex."""
    result=y[0].clone()
    for a,psi in zip(coef,basis(w,y),strict=True):
        result.add_(psi*a)
    return result
