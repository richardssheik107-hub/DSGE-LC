"""Direction and duration checks on matched inherited production decisions (#425)."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import live_inherited_plan as ref,live_activity as scale
from .live_paired_public import redact, blocked
from .record import (ROOT,VERIFY,check_hashes,read,digest,rows,months,require,
                     private_directory,fingerprints,write_json,finish)

DOC = ROOT/'references/lc_evidence_live_plant_scale_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*ref.FILES,ref.OUT,*scale.FILES,DOC,Path(__file__).resolve()]))
src = ref.src
fields = ref.FIELDS


def length(label):
    return monthrange(*map(int,label.split('-')))[1]


def slope(q,u,days):
    n = len(days)
    require(q.shape==u.shape==(n,3) and n>=3 and min(q.min(),u.min()-.005,days.min())>0.,
            'Scale data')
    seq = np.arange(n)-(n-1)/2.
    a = seq/(seq@seq)

    def level(rate):
        return np.log((q/rate).sum(axis=1)/days)
    y = level(u)
    b = float(a@y)
    weights = -a.cumsum()[:-1]
    x = np.column_stack([np.ones(n),seq])
    lo = float(a@level(u+np.sign(a)[:,None]*.005))
    hi = float(a@level(u-np.sign(a)[:,None]*.005))
    require(min(weights)>0 and abs(sum(weights)-1.)<1.e-12 and lo<=b<=hi and
            abs(b-weights@np.diff(y))<1.e-12 and abs(b-np.linalg.lstsq(x,y,rcond=None)[0][1])<1.e-12,
            'Training trend and rounding bounds')
    return dict(train=n,monthly=b,low=lo,high=hi)


def training(study,version):
    root = study/'真实校准_20261225'/('工艺'+version)
    source = read(scale.PRIOR['emp_routes'])
    require(source==read(root/'audit.json'),'Frozen routes')
    date = months(*P['train'])
    pre = [r for r in rows(root/'routes.csv',source['local_sha256']['routes.csv'])
           if r['month'] in date]
    require(len(pre)==16 and [r['month'] for r in pre]==date,'Pre-window only')
    days = np.array([length(t) for t in date])
    np.testing.assert_array_equal(days,[int(r['days']) for r in pre])
    q,u = [np.asarray([[float(r[k+s]) for k in scale.ROUTES] for r in pre]) for s in ['_t','_pct']]
    return slope(q,u/100.,days)


def adjusted(raw,d,b):
    p = raw.copy()
    p[1] += d+b
    p[2] += b
    p[4] *= np.exp(-d)
    return p


def balance(now,today,d,b,survival):
    q,u = today[0,1:3]
    x = q+survival*now[0,2]-u
    new = np.exp(d+b)*q+survival*now[0,2]-np.exp(b)*u
    diff = np.expm1(d+b)-np.expm1(b)*u/q
    require(abs((new-x)/q-diff)<=1.e-11 and min(q,u)>0.,'Different flow units')
    return float(diff),bool(new<=0.)


def tree(t,path,v,anchor,index,key,chain,mapping,ratio,solve):
    calls = []
    for seed,start in [('original',v),('anchor',anchor)]:
        folder = path/chain/seed
        meta = dict(index=index,depth=3,prefix=chain,seed=seed,parent=key,anchor=t.origin,
                    policy=t.artifact,sha256_lf=fingerprints(FILES),mapping=mapping,ratio=float(ratio))
        if solve and not (folder/'audit.json').is_file():
            r,w = src.solve(t,folder,meta,start)
        else:
            r,w = src.recover(t,folder,meta,True)
        calls.append(dict(audit=digest(folder/'audit.json'),**{k:r[k] for k in
                     ('check','limit','error','accepted','seed') if k in r}))
        if w is not None:
            return ref.panel.actual(t.allocation(t.s[None],w[0])),calls
    return None,calls

def replay(study,archive,index,version,mapping,solve):
    ref_data = ref.validate(read(ref.OUT))['cases'][index]
    dates,ratios,issues = ref.prepare(study,version)
    plan = training(study,version)
    require([r['month'] for r in dates[3:]]==months(*P['calendar']),'All calendar months')
    b = plan['monthly'] if mapping=='expansion' else 0.
    datespan = np.diff(np.log([length(a['month']) for a in dates[2:]]))
    home = study/'实据校核_20261225'
    target = home/('续期排产复核'+version)/f'c{index}'
    prior = rows(target/'paired.csv',ref_data['local_sha256']['paired.csv'])
    t,base,groups,_ = src.build(study,index,version)
    library,out = {},[]
    for i,tape in enumerate(groups['both']):
        t.s = t.center.copy()
        chain,key,v = '',t.origin,base
        for k,j in enumerate(tape):
            if k>=2:
                now = ref.panel.actual(t.allocation(t.s[None],v[0]))
            chain += str(j)
            v,attempts = src.step(t,v,base,int(j),home/'联合约束A'/f'c{index}',index,chain,key,False)
            require(v is not None,'#415 matched trajectory')
            key = attempts[-1]['artifact']
            if k<2:
                continue
            x = t.s.copy()
            original = ref.panel.actual(t.allocation(x[None],v[0]))
            z = k-2
            d = datespan[z]
            g = np.log(ratios[z])
            ratio = ratios[z] if not (d or b) else ratios[z]*np.exp(-d-b)
            require(abs(np.log(ratio)+d+b-g)<1.e-12,'Intensity ratio')
            l = prior[14*i+z]
            require(l['prefix']==chain and l['month']==dates[k+1]['month'] and
                    abs(float(l['given'])-g)<1.e-12 and abs(x[4]-now[0,1])<1.e-11,'Same parent')
            if chain not in library:
                try:
                    t.s = ref.intervene(x,ratio)
                    if not (d or b):
                        path = home/'继承排产C'/f'c{index}'
                        answer = ref.changed(t,v,base,path,index,chain,key,False)
                    else:
                        answer = tree(t,archive,v,base,index,key,chain,mapping,ratio,solve)
                    library[chain] = answer
                finally:
                    t.s = x
            new,calls = library[chain]
            a = ref.panel.objective(now,original)[0]
            np.testing.assert_allclose(a,[float(l['old_'+p]) for p in fields],rtol=0.,atol=1.e-11)
            row = dict(tape=i,month=l['month'],prefix=chain,issue=issues[z]['forecast'],
                       quote=dates[k+1]['day'],given=g,internal=float(l['internal'])+d+b,
                       success=new is not None,days=d,trend=b,reused=not (d or b))
            for label,levels in [('old_',original),('new_',new)]:
                values = [None]*5
                gap,invalid = None,None
                if levels is not None:
                    values = adjusted(ref.panel.objective(now,levels)[0],d,b)
                    gap,invalid = balance(now,levels,d,b,t.m.p.inventory_survival)
                    if not (d or b):
                        np.testing.assert_allclose(values,[float(l[label+p]) for p in fields],
                                                   rtol=0.,atol=1.e-11)
                row.update({label+p:value for p,value in zip(fields,values,strict=True)})
                row[label+'net'] = gap
                row[label+'nonpositive'] = invalid
            out.append(row)
        print('Plant',index,mapping,i,len(library),flush=True)
    calls = [r for _,z in library.values() for r in z]
    stats = ref.panel.archive.stats.summary(calls)
    stats['unique'] = len(library)
    result = ref.report(dates,stats,out,index)
    result.update(mapping=mapping,trend=plan,reused=sum(r['reused'] for r in out))
    for label,s in result['panels'].items():
        idx = [j for j,r in enumerate(out[:14]) if label=='full' or r['issue'][:10]<r['quote']]
        y = ref.panel.ev.old.observed(dates,'spot','close')[idx,1]
        s['simple'] = float(np.linalg.norm(y-datespan[idx]-b)/np.linalg.norm(y))
        s['basis_flow'] = {}
        for tag in ('old_','new_'):
            s[tag+'nonpositive'] = sum(r[tag+'nonpositive'] for j,r in enumerate(out) if j%14 in idx)
            net = np.array([r[tag+'net'] for j,r in enumerate(out) if j%14 in idx])
            s['basis_flow'][tag] = float(np.sqrt(np.mean(net**2)))
        for arm in ['baseline','revision']:
            s[arm] = {k:s[arm][k] for k in ['relative','joint']}
    return result,out

def validate(obj):
    check_hashes(obj,FILES)
    expected = [(i,m) for i in P['cases'] for m in P['mappings']]
    require([(a['index'],a['mapping']) for a in obj['runs']]==expected,'All scenarios')
    for a in obj['runs']:
        r = a['stats']
        trend = a['trend']
        require(trend==obj['runs'][0]['trend'] and trend['train']==16 and
                trend['low']<=trend['monthly']<=trend['high'],'Earlier denominator growth')
        require(112==r['unique'] and r['tries']>=112 and
                r['checked']==1168*(r['tries']-r['exceptions']) and
                r['solved']==a['successful'] and
                ('full' in a['panels'])==(a['successful']==112) and
                (a['reused']>0)==(a['mapping']=='days'),'All histories retained')
        for label,s in a['panels'].items():
            if label=='full' and blocked(s):
                continue
            require(s['n']=={'early':13,'full':14}[label] and
                    min(s['basis_flow'].values())>=0. and
                    (s['simple']>=0. if 'simple' in s else
                     label=='early' and blocked(a['panels']['full'])),'Timing and flow units')
            for tag in ['baseline','revision']:
                z = s[tag]
                require(set(z)=={'relative','joint'} and
                    abs(z['joint']-np.sqrt(np.mean(np.square(z['relative']))))<1.e-11,
                    'Joint score without disclosive component levels')
    return obj


def join(dest):
    runs = []
    for i in P['cases']:
        for m in P['mappings']:
            record = read(dest/f'{m}{i}'/'audit.json')
            check_hashes(record,FILES)
            runs.append({k:v for k,v in record.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),runs=runs))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--index',type=int,choices=P['cases'])
    p.add_argument('--mapping',choices=P['mappings'])
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--solve',action='store_true')
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.archive.resolve().is_relative_to(ROOT) and not a.dest.resolve().is_relative_to(ROOT),
            'No experimental files in the repository')
    if a.index is not None:
        require(a.mapping in P['mappings'],'Supply scale')
        group = a.mapping+str(a.index)
        private_directory(a.dest/group)
        info,table = replay(a.study,a.archive/group,a.index,a.version,a.mapping,a.solve)
        finish(a.dest/group,dict(sha256_lf=fingerprints(FILES),**info),{'pairs.csv':table})
    else:
        r = join(a.dest)
        write_json(a.dest/'audit.json',r)
        if a.public:
            write_json(OUT,redact('plant_scale',r))
