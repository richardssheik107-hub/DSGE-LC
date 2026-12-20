"""Stress the same rounded inequality on coincident months and alternative quotes."""
import argparse
from pathlib import Path
import numpy as np

from . import cost_frontier as cf
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

la = cf.cr.p.la
OUT = VERIFY/'lc_evidence_cost_windows_20261220.json'
FILES = [*cf.FILES,cf.OUT,Path(__file__).resolve()]
PLAN = dict(pp=.12,kk=.18,lq=.175,threshold=1.e-8,paths=3456,px=5,pt=.50,
            dates=27,rules=la.pc.SPEC['rules'],slices=['full','drop','roll_12','roll_18','roll_24'],
            note='Round the full-window lag separating normal after dividing by its pl term. '
                 'Hold these simple numbers fixed for all designs, dates and quote conventions. '
                 'All sensitivity counts refer to overlapping historical windows.')


def flags():
    return np.array([v for _,v in la.masks()],float)


def moment(y,z,h):
    require(y.shape==z.shape and y.shape[0]==h.shape[1] and y.shape[-1]==3,'Shape')
    def signal(x):
        return (h@x.reshape(len(x),-1)).reshape(len(h),-1,3)
    aggregate = h@np.einsum('tni,tnj->tij',y,z).reshape(len(y),-1)
    gram = aggregate.reshape(-1,3,3)-np.einsum('ani,anj->aij',signal(y),signal(z))/h.sum(1)[:,None,None]
    return .5*(gram+gram.swapaxes(1,2))


def bounds(x,h):
    p,l,q,k = x[:4]
    A = moment(l,p+PLAN['lq']*q,h)-PLAN['pp']*moment(p,p,h)-PLAN['kk']*moment(k,k,h)
    B = moment(q,q,h)
    w,v = np.linalg.eigh(B)
    require(np.min(w)>1.e-15,'Output variance')
    W = (v/np.sqrt(w[:,None,:]))@v.swapaxes(1,2)
    top = np.linalg.eigvalsh(W@A@W)[:,-1]
    slack = top[:,None,None]*B-A
    require(np.min(np.linalg.eigvalsh(slack)[:,0]/w[:,-1])>-1.e-10,'PSD slack')
    return top


def support(box,mask,pair):
    # A single common q row denominator. No nonexistent data inserted after a deletion.
    (small,large),max_k = la.support(box,mask)
    p,l = (a[mask] for a in pair)
    z = (l-l.mean())/(len(l)-1)
    D = np.diff(np.eye(len(mask)+1),axis=0)[mask]
    a = z@D
    low_lq = np.minimum(a*box[0],a*box[1]).sum()
    var,cov = np.cov(p,l)[0]
    num = cov+PLAN['lq']*low_lq-PLAN['pp']*var
    lo = num-PLAN['kk']*max_k**2
    floor = min(lo/small**2,lo/large**2)
    return float(floor),float(min(num/small**2,num/large**2)),float(max_k/small)


def group(table,rule=None):
    out = {}
    for s in PLAN['slices']:
        r = [v for v in table if v['part']==s and (rule is None or rule==v['rule'])]
        gap = np.array([v['gap'] for v in r])
        out[s] = dict(n=len(r),positive=int((gap>PLAN['threshold']).sum()),low=float(gap.min()),
                      high=float(gap.max()))
    return out


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['grid']==PLAN['paths'] and len(v['full'])==len(PLAN['rules']),'Design')
    require([r['rule'] for r in v['full']]==PLAN['rules'],'Clocks')
    for row in v['full']:
        close(row['gap'],row['floor']-row['model'],1.e-10)
        close(row['required'],np.sqrt(max(0.,row['gross']-row['model'])/PLAN['kk']),1.e-10)
        require(0<=row['worst']<v['grid'] and row['allowed']>0,'Bounds')
    for k,m in [('all',18),('monthly',1),('last',1)]:
        for (key,r),n in zip(v[k].items(),[1,27,16,10,4],strict=True):
            require(0<=r['positive']<=r['n']==m*n and r['low']<=r['high'],'Counts')
            require((r['positive']==r['n'])==(r['low']>PLAN['threshold'])
                    and (r['positive']>0)==(r['high']>PLAN['threshold']),'Range')
        if k!='all':
            close(v[k]['full']['low'],v['full'][int(k=='last')]['gap'],1.e-10)
    return v


def run(base,e,out):
    private_directory(out)
    cf.validate(read(cf.OUT))
    src = la.inputs(base,e/'产能口径/正式核验')
    box,_ = la.ledger(src,PLAN['px'],PLAN['pt'])
    prices = la.price_clocks(base,src)
    h = flags()
    n = PLAN['paths']
    val = np.zeros((n,len(h)))
    old = cf.cr.validate(read(cf.cr.OUT))
    archives,sha = cf.cr.archived(e)
    require(old['source']==sha and sum(map(len,archives))==n,'Source')
    c = np.array([-PLAN['pp'],-PLAN['kk'],1.,0.,PLAN['lq']])
    for i,(entry,path,_) in enumerate(t for group_ in archives for t in group_):
        require(digest(path)==entry['pulse'] and entry['minimum']>0,'Stored pulse')
        x,_ = cf.cr.p.replay(np.load(path,allow_pickle=False),entry['case'],cf.cr.PLAN['clock'])
        val[i] = bounds(x,h)
        independent = cf.whiten(cf.forms(x)[None])
        close(val[i,0],np.linalg.eigvalsh(np.einsum('a,aij->ij',c,independent[0]))[-1],1.e-9)
        if i%576==575:
            print(i,flush=True)
    table = []
    for j,(key,mask) in enumerate(la.masks()):
        best = int(np.argmax(val[:,j]))
        model = float(val[best,j])
        part = key if key=='full' else 'drop' if key.startswith('drop_') else key.rsplit('_',1)[0]
        for rule,pair in prices.items():
            floor,gross,allowed = support(box,mask,pair)
            table.append(dict(part=part,key=key,rule=rule,model=model,worst=best,floor=floor,
                         gross=gross,allowed=allowed,gap=floor-model,
                         required=float(np.sqrt(max(0.,gross-model)/PLAN['kk']))))
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),grid=len(val),all=group(table),
                  monthly=group(table,0),last=group(table,1),full=table[:len(prices)])
    return finish(out,validate(result),{'windows.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['base','e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
