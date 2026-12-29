"""Only read train and validation examples. Freeze the selected high-angle model before the two test evaluations."""
from angle import *
import time,math,csv,itertools
CASES=json.loads((D/'manifest.json').read_text())
TRAIN=[q for q in CASES if q['split']=='train']
VALID=[q for q in CASES if q['split']=='validation']
assert [q['name'] for q in TRAIN]==['A47','B52','C58','D63','E54','F61'] and [q['name'] for q in VALID]==['V56']
# (base LR, number of frozen scattering blocks, weight high angles, weight interior, weight Ey, weight focal I)
CONFIG={
'plain':(1.8e-5,0,0.,0.,.20,0.),
'angle':(1.6e-5,2,1.25,.7,.40,0.),
'joint':(1.5e-5,1,.80,.80,.5,.32),
'focus':(1.2e-5,4,.60,.95,.75,1.05)}
NSTEP=1200
def dump(path,record):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def table(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def read(rec):
    assert rec in TRAIN+VALID
    path=D/'data'/(rec['name']+'.npz')
    with np.load(path) as src:
        a=src['width_nm']
        assert src['status']==2 and src['stop']<=1.e-7 and abs(float(src['dx_nm'])-418/28)<1.e-5
        assert src['split']==rec['split'] and abs(float(src['wavelength_nm'])-1061.8)<.0001
        assert hashlib.sha256(a.astype('<i2').tobytes()).hexdigest()==rec['sha256']
        assert np.array_equal(a,np.load(path.with_suffix('.npy')))
        assert np.array_equal(src['heights_nm'],[100,532])
        e=src['E'][1,:2]
        assert e.shape==(2,270,270) and np.isfinite(e).all()
        return a,e
def masks(rec):
    y,x=np.mgrid[-13:14,-13:14]*.418
    ang=np.rad2deg(np.arctan2(np.hypot(rec['x_um']-x,rec['y_um']-y),rec['z_um']))
    inner=np.maximum(abs(y),abs(x))<4.0
    assert inner.sum()==19**2 and (ang>=50).sum()==rec['over50']
    return np.stack([ang>=50,inner]).astype('f').repeat(10,1).repeat(10,2)
def projection(rec,dev):
    """Vector Huygens propagation to 15 specified focal points per design, coordinates in microns."""
    u=(t.arange(270,device=dev,dtype=t.float64)-134.5)*.0418
    z=rec['z_um']-.532
    k=2*math.pi/1.0618
    az=math.radians(rec['azimuth']);c=math.cos(az);s=math.sin(az)
    a,b=t.meshgrid(t.tensor([-1.2,-.6,0.,.6,1.2],device=dev,dtype=t.float64),
                    t.tensor([-.45,0.,.45],device=dev,dtype=t.float64),indexing='ij')
    x=rec['x_um']+(a*c-b*s).reshape(-1,1,1)-u[None,None,:]
    y=rec['y_um']+(a*s+b*c).reshape(-1,1,1)-u[None,:,None]
    r=t.sqrt(x*x+y*y+z*z)
    g=t.exp(-(u[None,:].square()+u[:,None].square())/86**2)
    h=t.exp(1j*k*r)*(1j*k-1/r)/(2*math.pi*r*r)*.0418**2*g
    # Common unit phasor cancels in intensity.
    return t.stack([-h*z,h*x,h*y],0).cfloat().flatten(2)
def intensity(proj,xy):
    x,y=xy.flatten(2).unbind(1)
    def mul(k,a):return t.bmm(k,a[:,:,None]).squeeze(-1)
    a=mul(proj[:,0],x);b=mul(proj[:,0],y)
    c=mul(proj[:,1],x)+mul(proj[:,2],y)
    return a.abs().square()+b.abs().square()+c.abs().square()
def cs(z):return z.real.square()+z.imag.square()
def pct(p,r,m=1.):
    return 100*float(((cs(p-r)*m).sum()/(cs(r)*m).sum()).sqrt())
def multiscale(p,r,mask,proj,I):
    e=p[:,0];f=r[:,0]
    ex=pct(e,f)
    high=pct(e,f,mask[:,0])
    inner=pct(e,f,mask[:,1])
    focal=100*float((intensity(proj,p)-I).norm()/I.norm())
    ey=pct(p[:,1],r[:,1])
    score=.50*ex+.20*high+.15*inner+.15*focal
    return dict(Ex=ex,high50=high,inner19=inner,Ey=ey,I15=focal,score=score)
def load_batch(records,dev):
    w,ref=zip(*[read(r) for r in records])
    w=t.as_tensor(np.stack(w).astype('f'),device=dev)
    r=t.as_tensor(np.stack(ref),device=dev)
    mask=t.as_tensor(np.stack([masks(q) for q in records]),device=dev)
    pr=t.stack([projection(q,dev) for q in records])
    return w,r,mask,pr,intensity(pr,r)
def train(name,dev):
    assert name in CONFIG
    setup()
    t.manual_seed(20261229)
    t.backends.cudnn.allow_tf32=True
    lr,k,hg,ig,ey,fo=CONFIG[name]
    out=D/'models'/name
    out.mkdir(exist_ok=True,parents=True)
    assert not (out/'best.json').exists()
    batch=load_batch(TRAIN,dev)
    W,R,M,P,I=batch
    val=load_batch(VALID,dev)
    model=create(27,dev).train().requires_grad_(True)
    model.n.embed.requires_grad_(False)
    model.n.bg.requires_grad_(False)
    for b in model.n.blocks[:k]:b.requires_grad_(False)
    opt=t.optim.AdamW([z for z in model.parameters() if z.requires_grad],lr=lr,weight_decay=.0003,fused=dev=='cuda')
    wt=1+hg*M[:,0]+ig*M[:,1]
    best=1.e9;hist=[];start=time.monotonic()
    for step in range(NSTEP+1):
        if step%40==0:
            model.eval()
            t.backends.cudnn.allow_tf32=False
            with t.inference_mode():
                v=model.mirror(val[0])
                met=multiscale(v,*val[1:])
                row=dict(step=step,train_first2=pct(model.mirror(W[:2])[:,0],R[:2,0]),**met,seconds=time.monotonic()-start)
            t.backends.cudnn.allow_tf32=True
            assert math.isfinite(met['score'])
            hist.append(row)
            if row['score']<best:
                best=row['score']
                t.save(dict(side=41,state=model.n.state_dict()),out/'model.pt')
                chosen=row
            print(name,step,*(round(row[k],4) for k in ('train_first2','Ex','high50','inner19','Ey','I15','score','seconds')),flush=True)
            table(out/'history.csv',hist)
            model.train()
        if step==NSTEP:break
        ids=t.randperm(len(TRAIN),device=dev)[:2]
        ax=FLIPS[step%4]
        pred=model.orient(W[ids],ax)
        e=cs(pred-R[ids])
        loss=((e[:,0]+ey*e[:,1])*wt[ids]).sum()/(cs(R[ids,0])*wt[ids]).sum()
        if fo>0.:
            d=intensity(P[ids],pred)-I[ids]
            loss=loss+fo*(d.square().sum(1)/I[ids].square().sum(1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(),.3,error_if_nonfinite=True)
        opt.param_groups[0]['lr']=lr*min(1.,(step+1)/60)*(.08+.46*(1+math.cos(math.pi*step/NSTEP)))
        opt.step()
    dump(out/'best.json',dict(name=name,hyperparameters=CONFIG[name],best=chosen,last=NSTEP,sha256=sha(out/'model.pt'),
      train=[q['name'] for q in TRAIN],validation=[q['name'] for q in VALID],base_hash=sha(S64)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('name',choices=CONFIG.keys());parser.add_argument('--device',default='cuda')
    args=parser.parse_args();train(args.name,args.device)
