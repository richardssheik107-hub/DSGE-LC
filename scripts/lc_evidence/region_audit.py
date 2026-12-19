"""Read-only replay of the frozen-policy test matrix, including non-path states."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from . import region_paths as rp,wealth_cross
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require)

PLAN=rp.PLAN
FILES=[*rp.FILES,Path(wealth_cross.__file__).resolve(),Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_region_20261219.json'
STATES=tuple(f'state{i}' for i in range(17))
NAMES={'constant':1104,'children':2624,'first':1280,'second':20480,
       'fresh':35328,'random':141312,'turn':4416,'release':17664,
       'short':5792,'suffix':17664,'R7C':164,'Wturn':462,'Wshort':1,
       'Sfail':54,'Schild':2624,'Wchild':2624}


def table(a):
    return dict(zip(rp.FIELDS,a.T,strict=True))


def read_part(folder,index,k,g,seed,tapes,points):
    tag=f'{k}_{g:04d}'
    loc=folder/tag
    meta=read(loc/'audit.json')
    spec=dict(tag=tag,kind=k,group=g,seed=seed,weights=index['weights'],code=digest(Path(rp.__file__)))
    require(meta==index['parts'][tag] and meta['spec']==spec and
            meta['history']==digest(loc/'history.npz') and meta['bad']==digest(loc/'failures.json'),
            'Frozen record or checksums changed: '+tag)
    with np.load(loc/'history.npz',allow_pickle=False) as z:
        a=z['data']
        worst=z['worst']
        keys=[f'{r[1]}/{r[2]}/{r[3]}/{r[4]}' for r in points]
        require(tuple(z['fields'])==rp.FIELDS and np.array_equal(z['seq'],tapes)
                and z['archive'].tolist()==keys and len(worst)==len(a),'Schema, archive or random stream')
    require(meta['stats']==rp.describe(a) and meta['planned']==len(a)
            and meta['paths']==len(tapes),'Incomplete sample or metadata mismatch')
    f=read(loc/'failures.json')
    require(len(f)==meta['stats']['failed'],'Failure preservation')
    return a,worst,f


def validate_links(m,z,prev,now):
    """Check recorded lags without calling next_state or the approximator."""
    if not len(now):
        return 0.
    err=[]
    def add(x,y):
        err.append(float(np.max(abs(x-y))))
    p=m.p
    shock=m.eps[z['draw'][now].astype(int)]
    for j in range(4):
        add(z[STATES[j]][now],z[STATES[j]][prev]*p.shock_persistence[j]+shock[:,j]*p.shock_scales[j])
    for index,label in [(4,'Q'),(5,'C'),(7,'state8'),(8,'J_choice'),(9,'state7'),
                        (14,'H_I'),(15,'H_D'),(16,'F')]:
        add(z[STATES[index]][now],z[label][prev])
    add(z['state6'][now],(1-p.depreciation)*(z['state6'][prev]+z['state10'][prev]))
    add(z['state10'][now],(1-p.depreciation)*z['state9'][prev])
    return max(err)


def timeline(m,a,paths,prefix=None):
    z=table(a)
    n,t=paths.shape
    require(len(a)==n*t and np.array_equal(z['index'],np.repeat(np.arange(n),t))
            and np.array_equal(z['h'],np.tile(np.arange(t),n))
            and np.array_equal(z['draw'],paths.ravel()) and np.all(z['branch']==-1),'Path ordering')
    base=np.broadcast_to(m.base if prefix is None else prefix,(n,17)).copy()
    base[:,:4]=base[:,:4]*m.p.shock_persistence+m.eps[paths[:,0]]*m.p.shock_scales
    start_err=float(np.max(abs(a[::t,-17:]-base)))
    idx=np.arange(len(a)).reshape(n,t)[:,1:].ravel()
    return max(start_err,validate_links(m,z,idx-1,idx))


def checks(m,a):
    z=table(a)
    p=m.p
    gap=[z['K_e']-z['state6']-p.ramp_weights[0]*z['state9']-p.ramp_weights[1]*z['state10'],
         z['basis']-z['F']+z['P'],z['premium']-z['expected_spot']+z['F'],
         z['Q']-z['committed']-z['flexible'],z['committed']-z['state5'],
         z['H_I']+z['H_D']+z['H_F'],z['m']-p.m_bar*np.exp(z['state1']),
         z['pJ']-p.pj_bar*np.exp(z['state2']),z['required']-p.collateral_bar*np.exp(z['state3']),
         z['wealth_I']-z['state12'],z['wealth_F']+z['state11']+z['state12']+z['state13'],
         z['omega']-1/(1+(1/p.omega_bar-1)*np.exp(-z['state0'])),
         z['SDF_I']+z[rp.E35[1]]-z['bond_price'],z['SDF_F']+z[rp.E35[3]]-z['bond_price']]
    require(np.max(abs(z['I']))==0 and np.min(z['variance'])>0,'Inventory regime or price variance')
    return float(np.max(np.abs(gap))),float(np.max(abs(z['premium']-z['premium_cov'])))


def tree(m,a,g,origin):
    z=table(a)
    index={(int(h),int(b)):i for i,(h,b) in enumerate(zip(z['h'],z['branch']))}
    expected={(h,-1) for h in range(rp.T)}
    for j,h in origin:
        if g==j:
            expected.update((h+1,i) for i in range(16))
    for t in (36,48,60,65,67):
        expected.update((t,16+i) for i in range(16))
        expected.update((t+1,32+i) for i in range(256))
    require(len(index)==len(a) and set(index)==expected,'Missing branch')
    parents=[]
    child=[]
    for (h,b),i in index.items():
        if b>=0:
            require(z['draw'][i]==b%16 and z['index'][i]==0,'Branch order')
            parents.append(index[h-1,-1 if b<32 else 16+(b-32)//16])
            child.append(i)
    return validate_links(m,z,np.array(parents),np.array(child))


def groups(k,a):
    if k!='constant':
        yield k,np.arange(len(a))
    else:
        b=table(a)['branch']
        for key,mask in [('constant',b<0),('children',(b>=0)&(b<16)),('first',(b>=16)&(b<32)),
                         ('second',b>=32)]:
            if mask.any():
                yield key,np.flatnonzero(mask)


def scalar(m,a,i,tag,case):
    z=table(a)
    raw,eq=wealth_cross.scalar(m,m.unpack_state(a[i,-17:]))
    require(raw['passed']==bool(z['accepted'][i]) and len(eq)==PLAN['record_count'] and
            abs(raw['max_raw']-z['raw_max'][i])<2e-13,'Scalar replay')
    return dict(tag=tag,case=case,row=int(i),index=int(z['index'][i]),h=int(z['h'][i]),
                branch=int(z['branch'][i]),**raw)


def summaries(series):
    out={}
    for k,rows in series.items():
        top=max(rows,key=lambda r:r['peak'])
        out[k]=dict(n=sum(r['n'] for r in rows),failed=sum(r['failed'] for r in rows),
            rejected=sum(r['rejected'] for r in rows),domain=sum(r['domain'] for r in rows),
            checks=sum(r['checks'] for r in rows),peak=top['peak'],at=top['at'],worst=top['worst'],
            settlement=max(r['settlement'] for r in rows),inventory=max(r['inventory'] for r in rows),
            variance=min(r['variance'] for r in rows),scalar=max(r['scalar'] for r in rows),
            slack={f:min(r['slack'][f] for r in rows) for f in rp.MARGINS},
            euler=np.max([r['euler'] for r in rows],axis=0).tolist())
    return out


def score(a,indices,worst,tag):
    stats=rp.describe(a[indices])
    j=indices[np.argmax(table(a)['raw_max'][indices])]
    stats.update(at=[tag,int(j),*a[j,:4].astype(int).tolist()],worst=str(worst[j]))
    return stats


def totals(groups):
    return dict(n=sum(r['n'] for r in groups.values()),failed=sum(r['failed'] for r in groups.values()),
                peak=max(r['peak'] for r in groups.values()),checks=sum(r['checks'] for r in groups.values()),
                gap=max(r['scalar'] for r in groups.values()),settlement=max(r['settlement'] for r in groups.values()),
                variance=min(r['variance'] for r in groups.values()),inventory=max(r['inventory'] for r in groups.values()),
                min_slack=min(min(r['slack'].values()) for r in groups.values()))


def header(base,root,kind):
    m,info=rp.policy.load(base,root)
    folder=root/kind
    idx=read(folder/'index.json')
    check_hashes(idx,rp.FILES)
    require(idx['plan']==PLAN and idx['weights']==info['weights'] and
            set(idx['parts'])=={p.parent.name for p in folder.glob('*/audit.json')},'Block coverage')
    return m,info,idx


def run(base,root,out):
    folder=root/rp.HB
    sig=fingerprints(FILES)
    m,info,idx=header(base,root,rp.HB)
    origin=rp.ck.wp.prior(rp.policy.fit.nodes.sn.locations(base)[2]/'原政策复现/corners/history.csv')
    tasks=[(*x,[]) for x in rp.benchmark()]+[(k,g,s,[],pts) for k,g,s,pts in rp.pointsets(base)]
    require(len(idx['parts'])==len(tasks),'Job count')
    table_out,probes,failures=[],[],[]
    collection=defaultdict(list)
    gap=link=cov=0.
    count=Counter()
    for k,g,seed,tapes,pts in tasks:
        tag=f'{k}_{g:04d}'
        a,worst,f=read_part(folder,idx,k,g,seed,tapes,pts)
        z=table(a)
        require(not z['domain'].any(),'Undefined states retained in private failure log')
        if pts:
            require(np.array_equal(a[:,-17:],[v[-1] for v in pts]) and
                    np.array_equal(a[:,:4],[[j,v[3],v[4],v[5]] for j,v in enumerate(pts)]),
                    'Inherited states')
        else:
            count[k]+=len(tapes)
            link=max(link,timeline(m,a[z['branch']==-1],tapes))
            if k=='constant':
                link=max(link,tree(m,a,g,origin))
        u,v=checks(m,a)
        gap,cov=max(gap,u),max(cov,v)
        for kind,l in groups(k,a):
            r=score(a,l,worst,tag)
            collection[kind].append(r)
            table_out.append(dict(part=tag,group=kind,**r))
        for i,row in zip(np.flatnonzero(z['accepted']==0),f,strict=True):
            require(len(row['errors'])==431 and row['h']==z['h'][i] and row['branch']==z['branch'][i],
                    'Failure structure')
            failures.append(scalar(m,a,i,tag,'failure'))
    agg=summaries(collection)
    for k,item in sorted(agg.items()):
        tag,i=item['at'][:2]
        with np.load(folder/tag/'history.npz',allow_pickle=False) as z:
            probes.append(scalar(m,z['data'],i,tag,k))
    t=totals(agg)
    result=dict(groups=agg,paths=dict(count),totals=t,accepted=t['failed']==0,
        independent_counts={'new_switch':count['fresh'],'new_iid':count['random']},
        links=link,algebra=gap,premium_gap=cov,decimal=max(x['decimal_gap'] for x in probes+failures),
        scalar_cases=len(probes+failures),signature=digest(folder/'index.json'),
        freeze_signature=digest(root/'统一冻结/freeze.json'),policy=info['weights'],
        parent=info['parent'],winner=info['winner'],start=idx['t0'],end=idx['t1'],
        development={x['variant']:x['dev_peak'] for x in info['development']},rules=PLAN)
    files={'blocks.csv':table_out,'scalar.csv':probes+failures}
    rec=dict(summary=result,sha256_lf=sig)
    validate(rec)
    return finish(private_directory(out),rec,files)


def validate(rec):
    check_hashes(rec,FILES)
    z=rec['summary']
    t=z['totals']
    require(z['rules']==PLAN and {k:x['n'] for k,x in z['groups'].items()}==NAMES and
            z['independent_counts']=={'new_switch':512,'new_iid':2048} and
            t==totals(z['groups']) and t['n']==253593 and sum(z['paths'].values())==3312,
            'Scope or aggregation')
    require(z['winner']==min(z['development'],key=z['development'].get)
            and z['accepted']==(t['failed']==0) and z['scalar_cases']==len(NAMES)+t['failed'] and
            z['decimal']<2e-14 and max(z['algebra'],z['links'])<1e-12 and t['checks']>0,
            'Independent diagnostics')
    if z['accepted']:
        require(t['peak']<=PLAN['raw'] and t['settlement']<=PLAN['settlement']
                and t['min_slack']>0 and t['inventory']==0 and t['variance']>0,'Gate')
    return z


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','root','out']:
        p.add_argument('--'+k,type=Path)
    x=p.parse_args()
    require(bool(x.base)==bool(x.root)==bool(x.out),'Use all three paths')
    report=run(x.base,x.root,x.out) if x.base else read(OUT)
    print(validate(report)['totals'])
