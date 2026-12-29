"""Choose an equal-weight subset of the four validation winners. No access to test labels."""
from train import *
@t.inference_mode()
def select(dev):
    setup()
    folder=D/'models'
    w,r,m,p,i=load_batch(VALID,dev)
    pred={};checks={};rows=[]
    for k in CONFIG:
        path=folder/k/'model.pt'
        meta=json.loads((folder/k/'best.json').read_text())
        assert sha(path)==meta['sha256'] and meta['last']==NSTEP
        checks[k]=meta['sha256']
        pred[k]=create(27,dev,path).mirror(w)
    for n in range(1,len(CONFIG)+1):
        for keys in itertools.combinations(CONFIG,n):
            v=sum(pred[q] for q in keys)/len(keys)
            met=multiscale(v,r,m,p,i)
            rows.append(dict(arms='+'.join(keys),**met))
    rows.sort(key=lambda z:z['score'])
    table(folder/'validation.csv',rows)
    best=rows[0]
    winners=best['arms'].split('+')
    members=[dict(file=k+'/model.pt',sha256=checks[k],weight=1/len(winners)) for k in winners]
    model=dict(best=best,members=members,train=[q['name'] for q in TRAIN],validation=['V56'],selection_sha256=sha(folder/'validation.csv'))
    if (folder/'chosen.json').exists():assert json.loads((folder/'chosen.json').read_text())['members']==members
    dump(folder/'chosen.json',model)
    print(model,flush=True)
if __name__=='__main__':select('cuda' if t.cuda.is_available() else 'cpu')
