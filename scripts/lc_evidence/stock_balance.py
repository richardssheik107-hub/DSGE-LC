"""Same material balance for the domestic survey and every R6 calendar."""
import argparse
from pathlib import Path

import numpy as np

from . import output_scope as oscope, market_candidates as mc
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,mapped,months,private_directory,
                     read,require,rows,write_json)

DOC = ROOT/'references/lc_evidence_stock_balance_20261225.json'
OUT = VERIFY/'lc_evidence_stock_balance_20261225.json'
FILES = list(dict.fromkeys([*oscope.FILES,oscope.OUT,*mc.FILES,mc.OUT,DOC,Path(__file__).resolve()]))
PLAN = read(DOC)
NAMES = ['output','accumulation','remainder','current','minus_prior','mean_months']
ex = oscope.ex
STARTS = mc.PLAN['starts']


def observed(base,night):
    dates,x,q,_,_ = oscope.load(base,night)
    def archived(m,file):
        return mapped(rows(file,read(m.OUT)['local_sha256'][file.name]),'month')
    items = archived(ex.se,night/'调查扩展A/月度/articles.csv')
    items.update(archived(ex.sf,night/'调查延续A/月度/late.csv'))
    calendar = months(*PLAN['months'])
    h = np.array([float(items[k]['stock_mysteel']) for k in calendar])
    require(calendar[2:]==dates and h.min()>0.,'Observed dates')
    np.testing.assert_allclose(h[1:-1]/h[:-2]-1.,x,atol=1.e-13,rtol=0.)
    return q[None,:],h[None,:]


def changes(q,h):
    # q[0] corresponds to h[1]. No earlier production level is used.
    require(q.shape[0]==h.shape[0] and q.shape[1]+1==h.shape[1] and
            min(q.min(),h.min())>0.,'Stocks and production')
    x = h[:,1:-1]/h[:,:-2]-1.
    B = np.diff(h,axis=1)
    D = q-B
    base = q[:,:-1]
    components = np.stack([np.diff(v,axis=1)/base for v in (q,B,D)]+
                          [B[:,1:]/base,-B[:,:-1]/base,h[:,1:-1]/base],axis=-1)
    np.testing.assert_allclose(components[:,:,0],components[:,:,1]+components[:,:,2],rtol=0.,atol=1.e-12)
    return x,components


def scores(x,y):
    u,v = x-x.mean(1,keepdims=True),y-y.mean(1,keepdims=True)
    den = np.linalg.norm(u,axis=1)*np.linalg.norm(v[:,:,0],axis=1)
    require(np.min(den)>1.e-15,'Variation')
    a = (u[...,None]*v).sum(1)/den[:,None]
    a[:,-1] = y[:,:,-1].mean(1)
    require(np.isfinite(a).all(),'Scores')
    for j,k,l in [(0,1,2),(1,3,4)]:
        np.testing.assert_allclose(a[:,j],a[:,k]+a[:,l],atol=1.e-11,rtol=0.)
    return a


def windows(q,h):
    x,v = changes(q,h)
    require(x.shape[1]==sum(PLAN['periods']),'Calendar')
    return [(u,y) for u,y in zip(np.split(x,[14],axis=1),np.split(v,[14],axis=1),strict=True)]


def estimate(q,h):
    periods = windows(q,h)
    values = []
    starts = [0,14]
    for j in [-1,*range(26)]:
        both = []
        for start,(x,y) in zip(starts,periods,strict=True):
            t = start+np.arange(x.shape[1])
            keep = (t>j)|(t+2<j)
            both.append(scores(x[:,keep],y[:,keep])[0])
        values.append(np.stack([*both,both[1]-both[0]]))
    a = np.stack(values)
    return dict(full=a[0].tolist(),low=a.min(0).tolist(),high=a.max(0).tolist())


def summarize(a,flags,ref):
    n = len(flags)
    require(a.shape==(n,3,len(NAMES)) and np.isfinite(a).all(),'Aligned samples')
    hit = (a>=np.asarray(ref['low']))&(a<=np.asarray(ref['high']))
    joint = hit[:,:,:3].all(2)
    full = joint[:,:2].all(1)
    return dict(n=n,flagged=int(flags.sum()),median=np.median(a,0).tolist(),
                negative=(a<0).sum(0).tolist(),in_range=hit.sum(0).tolist(),
                joint=joint.sum(0).tolist(),both=int(full.sum()),
                both_and_shift=int((full&joint[:,2]).sum()),
                flags_in_both=int((full&flags).sum()))


def compare(root,c,ref):
    d,s,l = c['design'],c['s'],c['label']
    r,z,fail = mc.jc.unpack(root,s,l,d,'ratio')
    require(r['archive']==c['archive'] and len(fail)==c['failures'],'Same paths')
    def take(k):
        return np.concatenate([z[k][:,t:t+26] for t in STARTS[d]])
    flags = (~take('passed')).any(1)
    ids = [(t,p) for t in STARTS[d] for p in range(len(z['q']))]
    cases,rows_ = [],[]
    for w in PLAN['weights']:
        h = (1.-w)*take('inv')+w*take('physical')
        q = take('q')[:,1:]
        e,later = [scores(x,y) for x,y in windows(q,h)]
        a = np.stack([e,later,later-e],1)
        cases.append(dict(s=s,label=l,design=d,weight=w,**summarize(a,flags,ref)))
        for (t,p),bad,block in zip(ids,flags,a,strict=True):
            entry = dict(s=s,label=l,design=d,weight=w,start=t,path=p,flagged=int(bad))
            for pre,v in zip(['early','late','shift'],block,strict=True):
                entry.update({pre+'_'+k:b for k,b in zip(NAMES,v,strict=True)})
            rows_.append(entry)
    return cases,rows_


def validate(v):
    check_hashes(v,FILES)
    b = oscope.validate(read(oscope.OUT))
    rules = mc.rj.validate(read(mc.rj.OUT))
    require(v['plan']==PLAN and v['names']==NAMES and v['starts']==STARTS,'Plan')
    ref = v['observed']
    for i in [0,1]:
        require(abs(b['cases'][i]['full'][0]-ref['full'][i][0])<1.e-11,'Survey')
    full = np.array(ref['full'])
    np.testing.assert_allclose(full[2],full[1]-full[0],atol=1.e-13,rtol=0.)
    require((np.array(ref['low'])<=full).all() and (np.array(ref['high'])>=full).all(),'Range')
    expected = [(r,w) for r in rules['cases'] for w in PLAN['weights']]
    for c,(r,w) in zip(v['cases'],expected,strict=True):
        n = len(STARTS[r['design']])*r['paths']
        require(all(c[k]==r[k] for k in ['s','label','design']) and c['weight']==w and
                n==c['n'] and 0<=c['flags_in_both']<=c['flagged']<=n and
                0<=c['both_and_shift']<=c['both']<=min(c['joint'][:2]) and
                c['both_and_shift']<=c['joint'][2] and c['flags_in_both']<=c['both'],'Counts')
        for i in range(3):
            require(0<=c['joint'][i]<=min(c['in_range'][i][:3]) and
                    all(0<=j<=n for j in c['negative'][i]+c['in_range'][i]),'Directions')
    return v


def run(base,night,root,out):
    private_directory(out)
    ref = estimate(*observed(base,night))
    cases,details = [],[]
    for r in mc.rj.validate(read(mc.rj.OUT))['cases']:
        one,data = compare(root,r,ref)
        cases.extend(one)
        details.extend(data)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),starts=STARTS,
                      names=NAMES,observed=ref,cases=cases))
    return finish(out,v,{'windows.csv':details})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','root','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.root,a.out)
    if a.publish:
        write_json(OUT,v)
