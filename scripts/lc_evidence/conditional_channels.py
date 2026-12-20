"""Where does the price/quantity sign come from? Exact conditioning, no regression.

Each pre-decision state gets 16 equal-weight contemporaneous signs. Contributions
use log changes, centered by history across dates and signs. They sum exactly.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from . import conditional_forks as forks
from .record import (VERIFY,require,read,digest,close,check_hashes,private_directory,
                     fingerprints,write_json,finish)

ref = forks.ref
FILES = [*forks.FILES,ref.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_conditional_channels_20261220.json'
GROUPS = ['history','demand','material','investment','collateral','interaction']
ARCHIVE = ['参照七阶同路径','产线冻结','改排七阶冻结']
PLAN = dict(design=forks.PLAN,groups=GROUPS,split=['toll','own'],
            note='Pre-state history is averaged over fixed paths, only current signs integrated exactly. '
                 'Covariance contributions sum to the correlation in the expanded panel, not to the '
                 'correlation of the 32 selected continuations. No historical shock attribution.')


def walsh(eps):
    eps = np.array(eps)
    require(eps.shape==(16,4) and np.all(np.abs(eps)==1),'Innovations')
    X = np.array([np.prod(eps[:,[j for j in range(4) if i&(1<<j)]],axis=1)
                  for i in range(16)])
    require(np.array_equal(X@X.T,16*np.eye(16)),'Orthogonal basis')
    return X


def center(x):
    return x-x.mean(axis=(1,2),keepdims=True)


def parts(x,y,eps,den):
    Z = walsh(eps)
    px,qx = center(x),center(y)
    u,v = px@Z.T/16,qx@Z.T/16
    comp = np.mean(u*v,axis=(0,1))/den
    vals = comp[[0,1,2,4,8]].tolist()
    vals.append(float(np.sum(np.delete(comp,[0,1,2,4,8]))))
    direct = float(np.mean(px*qx)/den)
    close(sum(vals),direct,1.e-12)
    # Law of total covariance checked separately, without spectral components.
    xp,yp = px.mean(2,keepdims=True),qx.mean(2,keepdims=True)
    close(float(np.mean(xp*yp)/den),vals[0],1.e-12)
    close(float(np.mean((px-xp)*(qx-yp))/den),sum(vals[1:]),1.e-12)
    return dict(total=direct,**dict(zip(GROUPS,vals,strict=True)),by_mask=comp[1:].tolist())


def logged(z,old):
    require(np.all(z>0) and np.all(old>0),'Log support')
    return np.log(z/old)


def quantities(fields,before):
    def change(key):
        return logged(fields[key],before[key])
    p = change('spot')
    y = change('q')
    q = fields['q']
    lag = logged(fields['previous'],fields['older'])
    plan = logged(fields['prior'],before['q'])
    revised = logged(fields['revised'],before['q'])
    # Finite log change, allocated in proportion to level increments. Continuous at zero.
    gap = q-before['q']
    k = np.divide(np.log1p(gap/before['q']),gap,out=1./before['q'].copy(),where=gap!=0.)
    out = dict(output=y,initial=plan,revision=revised-plan,execution=y-revised,
               toll=k*(fields['toll']-before['toll']),own=k*(fields['own']-before['own']),
               capacity=change('capacity'),utilization=y-change('capacity'))
    if 'active' in fields:
        out['run'] = change('active')-change('capacity')
        out['intensity'] = y-change('active')
    for keys in [('initial','revision','execution'),('toll','own'),('capacity','utilization')]:
        require(np.max(abs(y-sum(out[k] for k in keys)))<1.e-12,'Production identity')
    return p,lag,out


def decompose(fields,before,eps):
    p,lag,items = quantities(fields,before)
    y = items['output']
    report = {}
    for title,x in [('current',p),('prior_price',lag)]:
        den = float(np.sqrt(np.mean(center(x)**2)*np.mean(center(y)**2)))
        require(den>0,'Variation')
        terms = {key:parts(x,v,eps,den) for key,v in items.items()}
        for k in ['total',*GROUPS]:
            def v(z):
                return terms[z][k]
            close(v('output'),v('initial')+v('revision')+v('execution'),1.e-11)
            close(v('output'),v('toll')+v('own'),1.e-11)
            close(v('output'),v('capacity')+v('utilization'),1.e-11)
            if 'run' in terms:
                close(v('utilization'),v('run')+v('intensity'),1.e-11)
        for k in list(items) if title=='prior_price' else ['initial','capacity']:
            close(terms[k]['total'],terms[k]['history'],1.e-10)
        report[title] = terms
    d = {}
    for k,v in [('price',p),('output',y)]:
        d[k] = parts(v,v,eps,float(np.mean(center(v)**2)))
    report['variance'] = d
    return report


def read_archive(folder,expected):
    src = read(folder/'audit.json')
    require(digest(folder/'audit.json')==expected['archive'],'Incorrect path archive')
    file = folder/'observations.csv'
    require(digest(file)==src['local_sha256'][file.name],'Observations')
    history = {}
    with file.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['tag']=='fresh':
                k = int(row['path']),int(row['t'])
                require(k not in history and int(row['sign'])==forks.core.draw()[k],'Baseline tape')
                history[k] = {a:float(row[a]) for a in ['spot','q','own','toll','capacity','planned',
                              'inv','physical','forward','c','active','revision'] if a in row}
                history[k]['state'] = np.array(json.loads(row['state']))
    require(len(history)==32*69,'Complete panel')
    return history


def gather(folder,history,name,expected,failures):
    tape = forks.core.draw()
    header,meta = {},{}
    signatures = []
    for i in range(2):
        path = folder/f'条件分解{name}_{i}'
        rec = read(path/'audit.json')
        check_hashes(rec,forks.FILES)
        require(rec['model']==name and rec['plan']==forks.PLAN and
                rec['indices']==list(range(i,32,2)) and rec['tape']==tape[i::2].tolist() and
                rec['part']==i and rec['weights']==expected['policy'] and
                [k['id'] for k in rec['blocks']]==rec['indices'],'Shards')
        if header:
            require(header['eps']==rec['eps'] and header['scales']==rec['scales'],'Signs')
        header = rec
        signatures.append(digest(path/'audit.json'))
        for block in rec['blocks']:
            meta[block['id']] = block
    eps = np.array(header['eps'])
    shift = eps*np.array(header['scales'])
    vals = ['inherited','previous','older','prior','revised','spot','q','toll','own','capacity',
            'physical','client','earmarked','inv']
    if name!='R26':
        vals.append('active')
    z = {k:np.zeros((32,28,16)) for k in vals}
    before = {k:np.zeros_like(z[k]) for k in ['spot','q','toll','own','capacity','active'] if k in z}
    peak,bridge,settlement,low,events = 0.,0.,0.,np.inf,0
    for i in range(len(tape)):
        f = folder/f'条件分解{name}_{i%2}'/f'fork{i:02}.csv'
        require(digest(f)==meta[i]['sha256'],'Fork')
        bad = 0
        with f.open(encoding='utf-8-sig',newline='') as h:
            count = 0
            for r in csv.DictReader(h):
                t,j = divmod(count,16)
                date = t+35
                s = int(tape[i,date])
                idx = i,t,j
                require([int(r[k]) for k in ('path','t','sign','selected')]==[i,date,j,s],'Branch ID')
                for k in vals:
                    z[k][idx] = float(r[k])
                for k in before:
                    before[k][idx] = history[i,date-1][k]
                x = np.array(json.loads(r['state']))
                x[:4] += shift[s]-shift[j]
                bridge = max(bridge,float(abs(x-history[i,date]['state']).max()),
                             abs(z['older'][idx]-history[i,date-2]['spot']),
                             abs(z['prior'][idx]-history[i,date-1]['planned']))
                expected_r = ((z['q'][idx]+z['prior'][idx])/2 if name=='R116' else z['prior'][idx])
                bridge = max(bridge,abs(z['revised'][idx]-expected_r))
                if j==s:
                    keys = ['spot','q','toll','own','inv','physical','capacity']
                    if name!='R26':
                        keys.append('active')
                    if name=='R116':
                        bridge = max(bridge,abs(z['revised'][idx]-history[i,date]['revision']))
                    bridge = max(bridge,max(abs(z[k][idx]-history[i,date][k]) for k in keys))
                if r['failure']:
                    failures.append(dict(model=name,**{k:r[k] for k in
                        ('path','t','sign','selected','state','failure','raw')}))
                    bad += 1
                if r['peak']:
                    raw = json.loads(r['raw'])
                    close(max(abs(v) for v in raw.values()),float(r['peak']),1.e-15)
                    close(float(r['settle']),raw['settlement'],1.e-15)
                    require(bool(r['failure'])==(float(r['floor'])<=0 or float(r['peak'])>1.e-8
                            or abs(float(r['settle']))>1.e-12),'Branch status')
                    peak = max(peak,float(r['peak']))
                    low = min(low,float(r['floor']))
                    settlement = max(settlement,abs(float(r['settle'])))
                count += 1
        require(count==448==meta[i]['count'] and bad==meta[i]['failed'],'Coverage')
        events += bad
    require(max(bridge,np.max(abs(z['inherited']-before['q'])),np.max(abs(z['previous']-before['spot'])),
                np.max(abs(z['physical']-z['client']-z['earmarked']-z['inv'])))<1.e-11,'Matched panel')
    d = dict(n=32*28*16,next=32*28*256,files=signatures,failed=events,agreement=bridge,
             peak=peak,settlement=settlement,minimum=float(low),complete=events==0)
    return z,before,eps,d


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['results'])==forks.PLAN['ids'],'Scope')
    for r in v['results'].values():
        require(r['n']==14336 and r['next']==229376 and r['agreement']<1.e-11 and
                r['complete']==(r['failed']==0)==('decomposition'in r),'Coverage')
        if not r['complete']:
            continue
        require(r['minimum']>0 and r['peak']<=PLAN['design']['limit'] and
                r['settlement']<=PLAN['design']['settle'],'Gate')
        for k in ('current','prior_price'):
            a = r['decomposition'][k]
            for value in a.values():
                close(value['total'],sum(value[g] for g in GROUPS),1.e-10)
                require(len(value['by_mask'])==15,'Sign channels')
                close(value['total']-value['history'],sum(value['by_mask']),1.e-10)
            for j in GROUPS+['total']:
                close(a['output'][j],sum(a[s][j] for s in ('initial','revision','execution')),1.e-10)
                close(a['output'][j],a['toll'][j]+a['own'][j],1.e-10)
        for row in r['decomposition']['variance'].values():
            close(row['total'],1.,1.e-10)
    return v


def run(e,out):
    prior = ref.validate(read(ref.OUT))
    private_directory(out)
    failures,by,groups = [],{},[]
    for name,source in zip(forks.PLAN['ids'],ARCHIVE,strict=True):
        expected = prior['cases'][name]
        data = read_archive(e/source,expected)
        a,b,signs,meta = gather(e,data,name,expected,failures)
        if meta['complete']:
            meta['decomposition'] = decompose(a,b,signs)
            for i in range(32):
                info = decompose({k:y[i:i+1] for k,y in a.items()},
                                 {k:y[i:i+1] for k,y in b.items()},signs)
                groups.append(dict(name=name,path=i,**info['current']['output']))
            z = [t for t in groups if t['name']==name]
            meta['distribution'] = {k:dict(mean=float(np.mean([r[k] for r in z])),
                  positive=sum(r[k]>0 for r in z),minimum=min(r[k] for r in z),
                  maximum=max(r[k] for r in z)) for k in ['total','history','demand','material']}
        by[name] = meta
        print(name,meta['failed'],meta['peak'],flush=True)
    tables = {}
    if failures:
        tables['failures.csv'] = failures
    if groups:
        tables['contributions.csv'] = groups
    return finish(out,validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,results=by)),tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    r = run(args.e,args.out)
    if args.publish:
        write_json(OUT,r)
