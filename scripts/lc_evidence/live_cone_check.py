"""Verify the saved PSD primal and polar witnesses independently against dated shocks."""
import argparse
from pathlib import Path
import numpy as np
from . import live_cone as c
from .record import (read,require,check_hashes,fingerprints,rows,digest,write_json,
                     private_directory,finish)

FILES = [*c.FILES,Path(__file__).resolve()]


def verify(impulse,data,witness,rec):
    names = c.P['subset'][witness['subset']]
    a = impulse[names]
    k = a.shape[2]
    sample = data[names][:,names]
    unit = np.sqrt(np.diag(sample))
    y = sample/np.outer(unit,unit)
    direct = a/unit[:,None,None]
    scale = np.linalg.norm(direct,axis=(0,1))
    q,r = np.linalg.qr((direct/scale).reshape(-1,k),mode='reduced')
    X,V = (np.asarray(witness[key]) for key in ('primal','dual'))
    eigen,basis = np.linalg.eigh((X+X.T)*.5)
    require(eigen[0]>-1e-10 and abs(np.linalg.norm(V))<1+1e-12,'Admissible predictors')
    f = np.linalg.solve(r,basis*np.sqrt(np.maximum(0.,eigen)))/scale[:,None]
    yhat = (direct@f).reshape(len(names),-1)
    residual = y-yhat@yhat.T
    # Reprice the dual on the whole original response space.
    z = q.reshape(direct.shape).transpose(1,0,2)
    adjoint = (z.transpose(0,2,1)@(V@z)).sum(0)
    high = float(np.linalg.eigvalsh((adjoint+adjoint.T)*.5)[-1])
    floor = float((V*y).sum()/np.linalg.norm(y))
    upper = float(np.linalg.norm(residual)/np.linalg.norm(y))
    err = max(high,abs(floor-float(rec['lo'])),abs(upper-float(rec['psd'])))
    require(err<1e-8 and high<1e-12 and np.isfinite(err),'Dual or feasible response')
    normalized = np.linalg.norm(f,axis=1)
    return dict(error=err,raw_scale=float(normalized.max()),
                total=float(np.trace(yhat@yhat.T)),gram=float(np.linalg.cond(r)),
                diagonal=np.diag(yhat@yhat.T).tolist())


def recompute(z,j,down):
    # Independent loop: an impulse on date t followed by zero incremental news.
    # Identifies a coefficient, not a simulated shock of size zero.
    impulse = []
    m = z['W'].shape[1]
    for lag in range(c.B+c.H):
        x = np.zeros_like(z['W'])
        table = []
        for t in range(c.B+c.H):
            x = z['T']@x
            if t==lag:
                x = x+z['W']
            if t>=c.B:
                table.append(z['M']@x)
        u = np.array(table)
        levels = np.stack((u[:,5],u[:,4],u[:,7+j],u[:,17] if down else 0.*u[:,5]),axis=1)
        v = np.concatenate([np.diff(levels,axis=0),
                            (u[1:,6]-u[1:,5])[:,None],(u[1:,-1]-u[1:,6])[:,None]],axis=1)
        impulse.append((v-v.mean(0))/np.sqrt(c.H-2))
    return np.asarray(impulse).transpose(2,0,1,3).reshape(6,-1,m)[:,:,np.arange(m)!=3]


def collect(study,run,local,folder,out):
    private_directory(out)
    table = c.stats.split.load(study)[10]
    def log(k):
        return np.log([x[k] for x in table])
    data = np.cov([np.diff(log('spot')-log('cpi')),np.diff(log('q')),np.diff(log('U')),
                   np.diff(log('D')),(log('close1')-log('spot'))[1:],
                   (log('close2')-log('close1'))[1:]])
    all_rows,primary,simul,source = [],[],[],[]
    for j in range(4):
        root = folder/str(j)
        record = read(root/'audit.json')
        check_hashes(record,c.FILES)
        tests = rows(root/'scores.csv',record['local_sha256']['scores.csv'])
        require(len(tests)==record['count']==382 and record['part']==j,'Coverage')
        lookup = {tuple(r[k] for k in ('case','view','subset')):r for r in tests
                  if r['rank']=='10' and r['spot']=='spot' and r['quote']=='close'}
        target = read(root/'extrema.json')
        require(len(lookup)==len(target)==31,'Control and three choices')
        draws = np.load(root/'draws.npy',allow_pickle=False)
        sim = record['simulation']
        require(draws.shape==(sim['count'],) and int((draws>=sim['actual']).sum())==sim['exceed']
                and np.quantile(draws,[.05,.5,.95,.99]).tolist()==sim['levels'],'Repetitions')
        simul.append(sim)
        source.append({f:digest(root/f) for f in ('audit.json','extrema.json','draws.npy','scores.csv')})
        cache = {}
        for case in target:
            key = tuple(case[k] for k in ('case','view','subset'))
            tag,view,subset = key
            row = lookup.pop(key)
            if key[:2] not in cache:
                down = not tag.startswith('base')
                if down:
                    _,z = c.stats.buf.load(local/str(j),int(tag))
                else:
                    _,z = c.stats.buf.supply.load(run/'局部B',int(tag[4:]))
                    z['M'] = np.vstack([z['M'],z['M'][6]@z['T']])
                cache[key[:2]] = recompute(z,c.stats.SCOPE.index(view),down)
            check = verify(cache[key[:2]],data,case,row)
            primary.append(dict(index=case['index'],scale=case['scale'],view=view,subset=subset,
                                **{k:float(row[k]) for k in ['ind','lo','hi','psd']},**check))
        require(not lookup,'All witnesses')
        all_rows.extend(tests)
    joint = [r for r in all_rows if r['subset']=='core']
    require(len(joint)==1440,'40 clocks per mapping and rule')
    summary = []
    for i in c.stats.P['indices']:
        xs = [x for x in joint if int(x['index'])==i]
        summary.append(dict(index=i,count=len(xs),**{k:[min(float(x[k]) for x in xs),max(float(x[k]) for x in xs)]
                                                    for k in ['lo','hi','ind']}))
    r = dict(sha256_lf=fingerprints(FILES),plan=c.P,source=source,primary=primary,groups=summary,
             simulations=simul,largest_gap=max(float(x['hi'])-float(x['lo']) for x in all_rows),
             count=len(all_rows),estimated=False)
    return finish(out,r,{'checks.csv':all_rows})


def validate(r):
    check_hashes(r,FILES)
    require(r['plan']==c.P and r['count']==1528 and not r['estimated'] and
            len(r['primary'])==124 and len(r['simulations'])==4,'Inventory')
    for group in r['groups']:
        require(group['count']==360 and 0<=group['lo'][0]<=group['hi'][1]<=1,'Summary')
    for x in r['primary']:
        require(x['error']<1e-8 and 0<=x['lo']<=x['hi']+1e-8 and
                x['hi']==min(x['psd'],x['ind']) and x['raw_scale']>=0,'Cone membership')
    for s in r['simulations']:
        require(0<=s['exceed']<=s['count']==c.P['reps'] and s['levels']==sorted(s['levels']),'Draws')
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ['study','run','local','folder','out']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    r = validate(collect(a.study,a.run,a.local,a.folder,a.out))
    if a.public:
        write_json(c.OUT,r)
