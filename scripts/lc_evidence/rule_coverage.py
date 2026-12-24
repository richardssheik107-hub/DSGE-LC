"""Locate numerical failures in pre-existing projection coordinates; no statewise policy selection."""
import argparse
from pathlib import Path

import numpy as np

from . import joint_comparison as jc
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,write_json)

rp = jc.ratio.rp
FILES = list(dict.fromkeys([*jc.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_rule_coverage_20261225.json'
PLAN = dict(s=4,label='separate',diagnosis='first',paths=16,months=120,
            threshold=1.e-8,frontier='No exposure to validation states during training',
            stages=['ordinary','unprojected','ratio_only','ratio'])


def leverage(training,states,P):
    A = rp.gp.basis(training@P)
    u,s,v = np.linalg.svd(A,full_matrices=False)
    require(s[-1]>1.e-12*s[0],'Rank')
    def score(x):
        return ((rp.gp.basis(x@P)@(v.T/s))**2).sum(1)
    ref = (u*u).sum(1)
    require(abs(score(training)-ref).max()<1.e-9,'Leverage identity')
    return float(max(ref)),score(states)


def locate(base,old,root):
    stats,z,events = jc.unpack(root,4,'separate','first','ordinary')
    jc.provenance(base,old,root,stats)
    m,f,_ = rp.jp.load(base,old,root,4,'separate')
    e = rp.jp.ja.engine(4,'separate')
    source = base/'夜间推进_20261223/原料投影输入'/rp.jp.ja.sr.REFERENCE/'projection.npz'
    require(digest(source)==stats['training'],'Training data')
    _,folder = rp.jp.sp.paths(base,old,4,6)
    with np.load(source) as d,np.load(folder/'rule.npz') as rule:
        train = d['now'][rp.gp.PLAN['burn']*rp.fp.PLAN['paths']:]
        P = rule['proj']
        np.testing.assert_array_equal(d['tapes'],rp.fp.tapes())
    x = z['state'].reshape(-1,27)
    coords = rp.fp.coordinates(m,x,z['spot'].ravel(),e.KEEP)
    require(tuple(e.KEEP[10:13])==(11,12,13),'Settled wealth states')
    top,h = leverage(train,coords,P)
    mask = (coords<train.min(0))|(coords>train.max(0))
    proj = (coords@P<(train@P).min(0))|(coords@P>(train@P).max(0))
    bad = (~z['passed']).ravel()
    require(len(x)==1920 and bad.sum()==len(events) and bad.any(),'Failures retained')
    totals = []
    for name,select in [('all',np.ones_like(bad)),('failed',bad),('other',~bad)]:
        a = h[select]
        totals.append(dict(scope=name,n=len(a),above=int(sum(a>top)),
                           any_raw=int(mask[select].any(1).sum()),all_wealth=int(mask[select,10:13].all(1).sum()),
                           raw=mask[select].sum(0).tolist(),projected=proj[select].sum(0).tolist(),
                           leverage=[float(min(a)),float(np.median(a)),float(max(a))]))
    panel = []
    eq = {}
    for t in range(0,120,12):
        p = jc.paths.location(root,4,'separate','first')/f't{t}.npz'
        with np.load(p) as d:
            out = abs(d['raw'])>PLAN['threshold']
            for k,name in enumerate(d['labels']):
                if out[:,:,k].any():
                    eq[str(name)] = eq.get(str(name),0)+int(out[:,:,k].sum())
    for j in range(len(x)):
        i,t = divmod(j,120)
        panel.append(dict(i=i,t=t,failed=bool(bad[j]),score=float(h[j]),n=int(mask[j].sum()),
                          worker=bool(mask[j,10]),producer=bool(mask[j,11]),processor=bool(mask[j,12]),
                          high=int(proj[j].sum()),peak=float(z['peak'][i,t])))
    return dict(original=stats,training_peak=top,scope=totals,exceeded=eq),panel,x[bad],z['peak'].ravel()[bad]


def probe(base,old,root,x,ref):
    """For diagnosis only. The initial states are identical; every row recomputes its own children."""
    e,m,wrapper,sha = rp.jp.sp.policy(base,old,4,6)
    candidates = [rp.jp.load(base,old,root,4,'separate')[:2],(m,wrapper(m,False)),
                  (m,rp.ft.make_rule(e,m)),rp.load(base,old,root,4,'separate')[:2]]
    summary,rows = [],[]
    for name,(model,rule) in zip(PLAN['stages'],candidates,strict=True):
        z,y,raw = jc.paths.audit.evaluate(model,rule,x)
        peak = np.array([r['peak'] for r in raw])
        if name=='ordinary':
            np.testing.assert_allclose(peak,ref,atol=1.e-13,rtol=0)
        summary.append(dict(name=name,count=len(raw),peak=float(peak.max()),
                            min_slack=float(min(r['floor'] for r in raw)),
                            failures=sum(not jc.st.rep.passes(r) for r in raw)))
        for j,r in enumerate(raw):
            rows.append(dict(name=name,j=j,peak=r['peak'],binding=r['binding'],floor=r['floor'],
                             settlement=r['settlement']))
    return summary,rows


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['scope'][0]['n']==1920 and v['scope'][1]['n']==v['original']['failures']
            and sum(r['n'] for r in v['scope'][1:])==1920,'State sample')
    for key in ('above','any_raw','all_wealth'):
        require(v['scope'][0][key]==sum(r[key] for r in v['scope'][1:]),'Subset totals')
    require([r['name'] for r in v['probes']]==PLAN['stages'] and
            all(r['count']==v['original']['failures'] for r in v['probes']),'No omitted case')
    return v


def run(args):
    private_directory(args.out)
    inputs = args.base,args.old,args.root
    v,history,x,ref = locate(*inputs)
    check,rows = probe(*inputs,x,ref)
    rec = finish(args.out,dict(v,plan=PLAN,sha256_lf=fingerprints(FILES),probes=check,
                 ratio_metadata=digest(rp.location(args.root,4,'separate')/'metadata.json')),
                 {'leverage.csv':history,'recheck.csv':rows})
    print(check)
    validate(rec)
    if args.publish:
        write_json(OUT,rec)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('base','old','root','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    run(p.parse_args())
