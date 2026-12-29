"""Create full high-angle focusing layouts. No labels are used."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
D=Path(__file__).resolve().parent
N=27
cases=[
('A47','train',47,0,7.6,.72),
('B52','train',52,9,8.2,2.19),
('C58','train',58,0,10.,-1.05),
('D63','train',63,13,10.8,1.61),
('E54','train',54,26,8.6,-2.48),
('F61','train',61,47,9.5,.33),
('V56','validation',56,5,9.2,-.59),
('T59','test',59,0,8.9,2.85)]
def digest(w):return hashlib.sha256(w.astype('<i2').tobytes()).hexdigest()
def create():
    data=D/'data';data.mkdir(exist_ok=True)
    table=np.genfromtxt(D/'phase_1062.csv',delimiter=',',names=True)
    assert np.array_equal(table['width_nm'],np.arange(90,286))
    y,x=np.mgrid[-13:14,-13:14]*.418
    rows=[];seen=set()
    for name,split,theta,az,z,offset in cases:
        f=z*np.tan(np.deg2rad(theta))
        X,Y=f*np.cos(np.deg2rad(az)),f*np.sin(np.deg2rad(az))
        r=np.hypot(x-X,y-Y)
        phase=-2*np.pi/1.0618*(np.hypot(z,r)-np.hypot(z,f))+offset
        local=np.degrees(np.arctan2(r,z))
        idx=np.cos(phase[...,None]-table['phase_rad']).argmax(-1)
        w=table['width_nm'][idx].astype('<i2')
        assert w.shape==(N,N) and digest(w) not in seen
        for a in [w,w[::-1],w[:,::-1],w[::-1,::-1]]:seen.add(digest(a))
        path=data/(name+'.npy')
        if path.exists():assert np.array_equal(np.load(path),w)
        else:np.save(path,w)
        rows.append(dict(name=name,split=split,n=N,theta=theta,azimuth=az,z_um=z,offset_rad=offset,x_um=float(X),y_um=float(Y),
            local_min_deg=float(local.min()),local_max_deg=float(local.max()),over50=int((local>=50).sum()),sha256=digest(w)))
    (D/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (D/'designs.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
if __name__=='__main__':create()
