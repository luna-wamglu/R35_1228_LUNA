"""Recheck saved fields against the callable model and recompute pooled regional L2 independently."""
from angle import *
import csv
@t.inference_mode()
def main(dev):
    setup()
    chosen=json.loads((D/'models/chosen.json').read_text())
    assert sha(D/'models/validation.csv')==chosen['selection_sha256']
    rows=[]
    for key,path in [('V56','data/V56.npy'),('T59','data/T59.npy'),('OA50','history/widths_nm.npy')]:
        w=np.load(D/path)
        q=predict(w,dev)
        x=np.load(D/'results'/(key+'.npz'))
        p=x['R33'];r=x['ref'];ref=json.loads((D/'results'/(key+'.json')).read_text())['R33']
        assert np.array_equal(w,x['width'])
        delta=np.max(abs(p-q));assert delta<3e-5
        high=(x['angle']>=60).repeat(10,0).repeat(10,1)
        def rel(a,b):
            a=a.astype('complex128');b=b.astype('complex128')
            return float(np.linalg.norm(a-b)/np.linalg.norm(b)*100)
        stats=dict(name=key,device=dev,Ex=rel(q[0],r[0]),high60=rel(q[0][high],r[0][high]),abs_diff_max=float(delta))
        assert max(abs(stats[k]-ref[k]) for k in ['Ex','high60']) <.0002
        rows.append(stats); print(stats,flush=True)
    if '--write' in sys.argv:
        with (D/'results'/('verify_'+dev+'.csv')).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main('cuda' if '--cuda' in sys.argv else 'cpu')
