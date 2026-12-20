"""Independent frozen-policy check on all 16 impact signs and every date of fixed dynamic paths."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import operations_ratios as rat, operations_audit as au
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,read,require,
                     private_directory,write_json)

jets = rat.jets
OUT = VERIFY/'lc_evidence_operations_risk_20261220.json'
FILES = list(dict.fromkeys([*au.FILES,au.OUT,*jets.FILES,Path(rat.__file__).resolve(),Path(__file__).resolve()]))
DESIGN = dict(case=10,seed=20261221046,paths=8,months=69,full_kernel=16,raw=1e-8,settlement=1e-12,
              orders=list(range(2,8)),forms=['T7','R7'],sample=34,from_anchor='private cost stationary interior')


def summarize(records):
    z = max(records,key=lambda t:t['peak'])
    bad = [x for x in records if x['peak']>DESIGN['raw'] or x['settlement']>DESIGN['settlement']
           or min(x[k] for k in ['slack','min_wealth','min_i','early'])<=0]
    return dict(n=len(records),failed=len(bad),peak=z['peak'],binding=z['binding'],worst=[z['path'],z['time']],
                first=[bad[0]['path'],bad[0]['time']] if bad else None,
                floor=min(x['min_i'] for x in records),urgency=min(x['early'] for x in records),
                settlement=max(x['settlement'] for x in records),slack=min(x['slack'] for x in records),
                inventory_gap=max(abs(x['inventory']) for x in records),
                resource=max(abs(x['resource']) for x in records))


def inspect(m,control,x,tag,t,series):
    v = control(x)
    for i,r in enumerate(au.audit(m,x,control)):
        # State, order of kernel signs and the innovation index are sufficient to
        # reconstruct every failure. No branch or path is dropped after a miss.
        series.append(dict(form=tag,path=i,time=t,state=json.dumps(x[i].tolist()),spot=v['spot'][i],
                     q=v['q'][i],forward=v['forward'][i],planned=v['planned'][i],I=v['inv'][i],
                     C=v['c'][i],sales=v['delivered'][i],**r))
    return v


def sample(m,control,tape,tag):
    n,T = tape.shape
    start = np.tile(m.base,(n,1))
    start[:,:4] += m.eps[tape[:,0]]*np.asarray(m.p.shock_scales)
    seq,stats = [],[]
    for t in range(T):
        vals = inspect(m,control,start,tag,t,seq)
        stats.append(np.column_stack([np.log(vals['spot']),np.log(vals['q']),vals['inv']/vals['q']]))
        if t<T-1:
            start = m.successors(start,vals)[np.arange(n),tape[:,t+1]]
        if (t+1)%12==0:
            print(tag,t+1,summarize(seq)['peak'],flush=True)
    stats = np.array(stats)
    p,q = np.diff(stats[-35:,:,:2],axis=0).T
    cor = [np.corrcoef(a,b)[0,1] for a,b in zip(p,q,strict=True)]
    slopes = []
    for k in (p,q):
        slopes.append(k-k.mean(axis=1,keepdims=True))
    A,B = slopes
    return seq,dict(**summarize(seq),cor=cor,pooled=float(np.sum(A*B)/np.linalg.norm(A)/np.linalg.norm(B)),
                    price_sd=float(np.sqrt(np.mean(A*A)*34/33)),quantity_sd=float(np.sqrt(np.mean(B*B)*34/33)),
                    stock=float(stats[-35:,:,2].mean()),shape=control.meta)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==DESIGN and len(v['impact'])==7 and set(v['paths'])==set(DESIGN['forms']),'Plan')
    for name,t in {**v['impact'],**{k+'paths':z for k,z in v['paths'].items()}}.items():
        require(t['n']==(552 if name.endswith('paths') else 16) and 0<=t['failed']<=t['n'] and
                t['peak']>=max(t['inventory_gap'],t['resource'],t['settlement'])-1e-14,'Responses')
        require((t['failed']==0)==(t['first'] is None) and (t['peak']<=DESIGN['raw'] or t['failed']>0),'No silent miss')
    for k,t in v['paths'].items():
        require(len(t['cor'])==DESIGN['paths'] and abs(t['pooled'])<=1 and t['stock']>0,'Path report')
    return v


def run(folder,out):
    hashes = fingerprints(FILES)
    paths,impact,files = {},{},{}
    first,series = [],[]
    tape = np.random.default_rng(DESIGN['seed']).integers(16,size=(DESIGN['paths'],DESIGN['months']))
    for order in DESIGN['orders']+[7]:
        file = folder/f'order{order}.npz'
        files[file.name] = digest(file)
        m = jets.load(file)
        tag = 'R7' if 'T7' in impact else 'T'+str(order)
        control = rat.Frozen(m,tag=='R7')
        x = np.tile(m.base,(16,1))
        x[:,:4] += m.eps*np.array(m.p.shock_scales)
        subset = []
        inspect(m,control,x,tag,-1,subset)
        first.extend(subset)
        impact[tag] = summarize(subset)
        print(tag,impact[tag]['peak'],flush=True)
        if order==7:
            seq,paths[tag] = sample(m,control,tape,tag)
            series.extend(seq)
            print(paths[tag],flush=True)
    result = validate(dict(sha256_lf=hashes,weights=files,plan=DESIGN,impact=impact,paths=paths))
    return finish(private_directory(out),result,{'impact.csv':first,'dynamic.csv':series,
        'innovations.csv':[dict(path=i,time=t,branch=k) for i,row in enumerate(tape) for t,k in enumerate(row)]})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('folder','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.folder or opt.out:
        require(opt.folder and opt.out,'Need both paths')
        rec = run(opt.folder,opt.out)
        if opt.publish:
            write_json(OUT,rec)
    else:
        require(not opt.publish,'Recompute first')
        rec = validate(read(OUT))
    for key,v in rec['paths'].items():
        print(key,v['n'],v['failed'],v['peak'])
