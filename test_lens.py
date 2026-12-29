"""Apply the frozen high-angle model. Store new holdout and previously seen OA50 as distinct groups."""
from angle import *
from focus_eval import measure
import csv
from train import table,dump
out=D/'results'
def ss(a):return np.sum(abs(a)**2,dtype='d')
def pct(a,b):return float(100*np.sqrt(ss(a-b)/ss(b)))
def cell(a,n):return (abs(a.reshape(n,10,n,10))**2).sum((1,3),dtype='d')
def load_f(rec):
    fp=D/'history/fdtd.npz' if rec['name']=='OA50' else D/'data'/(rec['name']+'.npz')
    with np.load(fp,allow_pickle=False) as f:
        w=f['width_nm'];xy=f['E'][1,:2]
        assert str(f['geometry_sha256'])==rec['sha256']==hashlib.sha256(w.astype('<i2').tobytes()).hexdigest()
        assert f['status']==2 and f['stop']<=1.e-7 and abs(float(f['dx_nm'])-418/28)<1.e-5
        assert np.array_equal(f['heights_nm'],[100,532]) and float(f['wavelength_nm'])==1061.8
        phase=float(f['source_phase_rad']);amp=float(f['source_abs'])
        log=dict(name=rec['name'],split=rec['split'],cells=len(w)**2,stop=float(f['stop']),fs=float(f['end_fs']),
                 grid='x'.join(map(str,f['grid'])),dx_nm=float(f['dx_nm']),sha256=sha(fp))
        return w,xy,phase,amp,log
def evaluate(rec,w,f,phase,amp,values):
    n=len(w);tag=rec['name']
    y,x=np.mgrid[:n,:n]*.418-.418*(n//2)
    theta=np.degrees(np.arctan2(np.hypot(x-rec['x_um'],y-rec['y_um']),rec['z_um']))
    inner=np.maximum(abs(x),abs(y))<(.418*(n//2-3.5))
    den=cell(f[0],n)
    base=dict(angle=theta,ref=f,width=w)
    stats,refI=measure(f,rec,phase,amp)
    assert not stats['peak_at_boundary']
    a=(np.arange(len(refI))-stats['axis_half_pixels'])*stats['dx_um']
    roi=np.ix_(abs(a-rec['y_um'])<=4,abs(a-rec['x_um'])<=5)
    base.update(roi_x=a[roi[1].ravel()],roi_y=a[roi[0].ravel()],roi_ref=refI[roi])
    ans=dict(reference=stats)
    for k,e in values.items():
        assert np.isfinite(e).all() and e.shape==f.shape
        r,im=measure(e,rec,phase,amp)
        assert not r['peak_at_boundary']
        er=cell(e[0]-f[0],n)
        def region(mask):
            if not mask.any():return None
            return float(100*np.sqrt(er[mask].sum()/den[mask].sum()))
        r.update(Ex=pct(e[0],f[0]),Ey=pct(e[1],f[1]),high50=region(theta>=50),high60=region(theta>=60),
            inner=region(inner),edge=region(~inner),amplitude=pct(abs(e[0]),abs(f[0])),
            phase_rms_deg=float(np.degrees(np.sqrt(ss(abs(f[0])*np.angle(e[0]*f[0].conj()))/ss(f[0])))),
            over30_pct=float(100*np.mean(er>.09*den)),roi_I=pct(im[roi],refI[roi]),full_I=pct(im,refI),
            peak_err_pct=100*(r['peak_grid']/stats['peak_grid']-1),
            xy_dist_um=float(np.hypot(r['x_um']-stats['x_um'],r['y_um']-stats['y_um'])),
            angle_diff_deg=abs(r['angle_deg']-stats['angle_deg']))
        ans[k]=r
        base.update({k:e,'roi_'+k:im[roi],'error_'+k:100*np.sqrt(er/den)})
        print(tag,k,*(round(r[x],4) for x in ('Ex','high50','high60','Ey','roi_I','peak_err_pct','angle_deg')),flush=True)
    np.savez(out/(tag+'.npz'),**base)
    dump(out/(tag+'.json'),ans)
    return ans
@t.inference_mode()
def main(dev):
    setup()
    out.mkdir(exist_ok=True)
    chosen=json.loads((D/'models/chosen.json').read_text())
    assert set(chosen['train']+chosen['validation']).isdisjoint(['T59','OA50'])
    cases=json.loads((D/'manifest.json').read_text())
    allrows=[];logs=[]
    hist=json.loads((D/'history/design.json').read_text())
    cases.append(dict(name='OA50',split='history',n=61,x_um=hist['x_focus_um'],y_um=0.,z_um=hist['z_above_top_um'],theta=50,sha256=hist['geometry_sha256']))
    from run import RandomEx
    for rec in cases:
        if rec['split']=='train':
            _,_,_,_,info=load_f(rec);logs.append(info);continue
        w0=np.load(D/'history/widths_nm.npy' if rec['split']=='history' else D/'data'/(rec['name']+'.npy'))
        outputs=dict(S64r=create(len(w0),dev).mirror(t.tensor(w0[None],device=dev,dtype=t.float32))[0].cpu().numpy(),
                    R33=predict(w0,dev))
        if rec['name']=='OA50':
            old=RandomEx(dev)
            eye=create(61,dev,D/'base/weights/student.pt').mirror(t.tensor(w0[None],device=dev,dtype=t.float32))[0,1].cpu().numpy()
            outputs['R32']=np.stack((old(w0),eye))
        w,f,phase,amp,info=load_f(rec);logs.append(info)
        assert np.array_equal(w,w0)
        ans=evaluate(rec,w,f,phase,amp,outputs)
        if rec['name']=='OA50':
            old_res=json.loads((D/'history/results.json').read_text())
            assert abs(ans['R32']['Ex']-old_res['Ex']['full'])<.0002
            assert abs(ans['S64r']['Ex']-old_res['Ex']['s64r'])<.0002
            assert abs(ans['R32']['roi_I']-old_res['focus']['I_roi_rel_pct'])<.001
        for k in outputs:
            allrows.append(dict(name=rec['name'],split=rec['split'],model=k,**ans[k]))
    table(out/'summary.csv',allrows)
    table(out/'labels.csv',logs)
if __name__=='__main__':main('cpu')
