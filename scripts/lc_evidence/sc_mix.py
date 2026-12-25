"""Separate common production movements from the composition of primary lithium output."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import sc_fresh_read as ext
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,mapped,months,
                     private_directory,read,require,write_json)

sm = ext.sm
t = sm.t
DOC = ROOT/'references/lc_evidence_sc_mix_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*ext.FILES,ext.OUT,DOC,Path(__file__).resolve()]


def groups(q):
    require(q.ndim==3 and q.shape[1:]==(22,3) and q.min()>0,'Route levels')
    a,b,c = q.transpose(2,0,1)
    return {'other':b+c,'mica':b,'salt':c}


def measures(q,prices,days,j):
    """Prices are already in first differences. Keep the same SC vs primary split in each pair."""
    def diff(v):
        return np.diff(np.log(v/days),axis=1)[:,j]
    def center(a):
        return a-a.mean(1,keepdims=True)
    def length(a):
        return np.linalg.norm(center(a),axis=1)
    def value(a,b,den):
        return (center(a)*center(b)).sum(1)/(length(a)*length(den))
    p = prices[:,j]
    y = diff(q.sum(2))
    s = diff(q[:,:,0])
    sl = value(p,s,s)
    total = value(p,y,s)
    share = value(p,s-y,s)
    np.testing.assert_allclose(total+share,sl,rtol=0.,atol=1.e-12)
    out = {}
    for k,v in groups(q).items():
        u = diff(v)
        a,b = [(x.std(1,ddof=1)) for x in (s-u,y)]
        require(b.min()>0. and np.isfinite(b).all(),'Primary signal')
        z = np.column_stack([a/b,value(s,u,u),(s*u<0.).mean(1),a,b,sl,total,share])
        require(np.isfinite(z).all(),'Finite metrics')
        out[k] = z
    return out


def historical(base,night):
    dates = months(*PLAN['dates'])
    raw = t.rs.os.costs.panel(base)
    first = mapped(raw,'month')[dates[0]]
    _,_,_,other,_ = t.rs.os.load(base,night)
    q = np.vstack([[float(first[k+'_t']) for k in t.rs.PLAN['routes']],other[:21,:3]])
    g,_ = t.rm.instruments(base,night/'后期核验A',night/'报价时点E',night/'调查扩展A/月度')
    p = np.stack([r[:,0] for r in g.values()])
    require(dates==t.rm.PLAN['months'] and p.shape==(28,21),'Quote panel')
    i = list(g).index(t.rm.PLAN['primary'])
    np.testing.assert_allclose(np.stack([r[:,1] for r in g.values()]),
                               np.tile(np.diff(np.log(q.sum(1))),(28,1)),rtol=0.,atol=1.e-12)
    days = np.array([monthrange(*map(int,d.split('-')))[1] for d in dates])
    data = {}
    a = np.arange(21)
    sizes = []
    for drop in [-1,*range(22)]:
        j = a[(a!=drop)&(a+1!=drop)]
        sizes.extend([len(j)]*len(p))
        for unit,d in zip(PLAN['units'],[1.,days],strict=True):
            z = measures(np.repeat(q[None],len(p),axis=0),p,d,j)
            for k,v in z.items():
                data.setdefault(k+'_'+unit,[]).append(v)
    data = {k:np.vstack(v) for k,v in data.items()}
    for k in PLAN['groups']:
        np.testing.assert_allclose(data[k+'_monthly'][:,3],data[k+'_daily'][:,3],rtol=0.,atol=1.e-12)
    return data,i,np.array(sizes)


def windows(z,m,starts):
    r,_,err = t.recover(m,z)
    def get(x):
        return np.concatenate([x[:,k:k+22] for k in starts])
    x = measures(get(r),np.diff(np.log(get(z['spot'])),axis=1),1.,np.arange(21))
    return x,~get(z['passed']).all(1)


def ranges(x):
    return dict(low=x.min(0).tolist(),med=np.median(x,0).tolist(),high=x.max(0).tolist())


def minimum_error(x,n,r):
    return np.maximum(0.,x[:,3]-r*x[:,4])/((4.+2.*r)*np.sqrt(n/(n-1.)))


def pooled(data,obs,n):
    out = {}
    for k,x in obs.items():
        route = k.split('_')[0]
        r = max(c['distributions'][route]['high'][0] for c in data)
        out[k] = dict(model_high=r,observed_low=float(x[:,0].min()),
                      necessary_log_error=float(minimum_error(x,n,r).min()),
                      opposite_low=float(x[:,2].min()),
                      opposite_high=max(c['distributions'][route]['high'][2] for c in data))
    return out


def run(base,night,folder,supply,market,extended,out):
    private_directory(out)
    old = sm.validate(read(sm.OUT))
    new = ext.validate(read(ext.OUT))
    obs,ref,n = historical(base,night)
    summary = {k:dict(main=x[ref].tolist(),**ranges(x)) for k,x in obs.items()}
    tab,records = [],[]
    for group,l in [*sm.CONFIG,*[('fresh',k) for k in ext.PLAN['cases']]]:
        chunks = []
        if group=='fresh':
            h,z,_ = ext.fresh.unpack(extended,l)
            require(h['archive']==next(r['archive'] for r in new['cases'] if r['label']==l),'New paths')
            chunks.append(windows(z,ext.original(l)[1],ext.PLAN['starts']))
        else:
            meta,_ = sm.verify(market,group,l)
            require(all(v['source']==meta['sha'] for v in old['results']
                        if (v['group'],v['label'])==(group,l)),'Inputs')
            for d in sm.PLAN['designs']:
                h,z,m = t.frozen(night/'交互A',folder,supply,group,l,d)
                require(h['archive']==meta['inputs'][d]['archive'],'Old paths')
                chunks.append(windows(z,m,t.mc.PLAN['starts'][d]))
        bad = np.concatenate([b for a,b in chunks])
        r = dict(group=group,label=l)
        dist = {}
        for k in PLAN['groups']:
            x = np.vstack([a[k] for a,b in chunks])
            dist[k] = ranges(x)
            for j,v in enumerate(x):
                tab.append(dict(**r,index=j,failed=bad[j],route=k,**dict(zip(PLAN['columns'],v,strict=True))))
        records.append(dict(**r,n=len(bad),failed=int(bad.sum()),distributions=dist))
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,observed=summary,cases=records,
             old=pooled(records[:len(sm.CONFIG)],obs,n),extended=pooled(records[len(sm.CONFIG):],obs,n),
             combined=pooled(records,obs,n))
    return finish(out,validate(v),{'composition.csv':tab})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['observed'])==[k+'_'+u for u in PLAN['units'] for k in PLAN['groups']]
            and [(c['group'],c['label']) for c in v['cases']]==sm.CONFIG+[('fresh',l) for l in ext.PLAN['cases']],
            'Disjoint reports')
    for c in v['cases']:
        require(0<=c['failed']<=c['n']==(384 if c['group']=='fresh' else 352)
                and list(c['distributions'])==PLAN['groups'],'Cases')
    for k,d in v['observed'].items():
        m = d['main']
        require(abs(m[-3]-m[-2]-m[-1])<1.e-12 and abs(m[0]-m[3]/m[4])<1.e-12,'Decomposition')
        for key,rows in [('old',v['cases'][:12]),('extended',v['cases'][12:]),('combined',v['cases'])]:
            q = v[key][k]
            a = k.split('_')[0]
            require(q['model_high']==max(r['distributions'][a]['high'][0] for r in rows)
                    and q['observed_low']==d['low'][0] and q['necessary_log_error']>=0
                    and (q['necessary_log_error']>0)==(q['model_high']<q['observed_low']),'Envelope')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','folder','supply','market','extended','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.folder,a.supply,a.market,a.extended,a.out)
    if a.publish:
        write_json(OUT,v)
