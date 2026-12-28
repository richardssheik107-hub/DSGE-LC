"""#669. Physical shipment requirements if both output and plant stocks must match."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_titles_release as titles, dispatch_gate_bound as bound
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_gate_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_gate_20261228.json'
FILES=list(dict.fromkeys([*titles.FILES,titles.PUBLIC,*bound.FILES,REG,Path(__file__).resolve()]))
ARMS=titles.ARMS
EPS=titles.scoring.EPS
BAND=titles.scoring.BAND


def signature():
    return titles.advance.hash_object(fingerprints(FILES))


def branch(ledger,market,truth):
    b,gate,picked,flex,q,s,loss=ledger.T
    require(np.isfinite(ledger).all() and ledger.shape==(len(market),7)
            and np.min(ledger)>0.,'Positive amounts')
    same=titles.same
    same(gate,picked+flex)
    same(s-b,q-gate-loss)
    same(loss,.01*b)
    same(np.log(q),market[:,1])
    same(np.log(s/b),market[:,2])
    r=bound.intervals(b,gate,truth)
    ok,fixed,lo,hi=r['feasible'],r['fixed'],r['lo'],r['hi']
    up=ok&~fixed&(lo>=0.)
    down=ok&~fixed&(hi<=0.)
    require(np.all(fixed.astype(int)+up+down+(~ok)==1),'Partition of physical possibilities')
    def can_move(a):
        # Changing one quantity alone, with the other quantity nonnegative and fixed.
        return ok&((hi> -a)|((hi== -a)&r['upper_closed']))
    change_flex=can_move(flex)&~fixed
    change_pick=can_move(picked)&~fixed
    price=market[:,[0,3]]
    observed=truth[[0,3]]
    close=((titles.scoring._sign(price)==titles.scoring._sign(observed)) &
           (abs(price-observed)<=BAND)).all(1)
    return dict(impossible=~ok,fixed=fixed,raise_gate=up,cut_gate=down,
                flex_only=change_flex,pick_only=change_pick,need_both=ok&~fixed&~change_flex&~change_pick,
                cut_exceeds_flex=down&~change_flex,cut_exceeds_pick=down&~change_pick,
                quoted=close,quoted_feasible=close&ok,quoted_fixed=close&fixed,
                quoted_cut=close&down,quoted_raise=close&up,
                quoted_flex=close&change_flex,quoted_pick=close&change_pick)


def summary(seq):
    require(len(seq) in (22,11) and all(z.keys()==seq[0].keys() for z in seq),'Full windows')
    result={}
    for k in seq[0]:
        arrays=[v[k] for v in seq]
        result[k]=[sum(int(x.any()) for x in arrays),sum(int(x.all()) for x in arrays),
                   round(float(np.mean([x.mean() for x in arrays])),3)]
    return result


def project(base,root):
    stamp=signature()
    data=titles.panel(root)
    markets,_=titles.inputs(root)
    truth,_=titles.advance.trace.load(root)
    titles.joint.stock._survey(base,truth)
    signed={}
    for arm in ARMS:
        rows=[branch(z[:,8:],y,a) for z,y,a in zip(data[arm],markets[arm],truth,strict=True)]
        signed[arm]=dict(all=summary(rows),build=summary([r for r,v in zip(rows,truth,strict=True) if v[2]>EPS]))
    body=dict(id=669,source=stamp,results=signed)
    verify(body)
    return body


def verify(body):
    earlier=read(titles.PUBLIC)
    titles.verify(earlier)
    require(body['id']==read(REG)['id']==669 and body['source']==signature()
            and set(body['results'])==set(ARMS) and BAND==.01 and EPS==1.e-10,'Fixed shipment tests')
    for arm in ARMS:
        for key,n in (('all',22),('build',11)):
            result=body['results'][arm][key]
            for any_day,all_day,mass in result.values():
                require(0<=all_day<=any_day<=n and 0.<=mass<=1. and
                        all_day/n-.00051<=mass<=any_day/n+.00051,'Marginal support and branch mass')
            require(abs(sum(result[k][2] for k in ('fixed','impossible','raise_gate','cut_gate'))-1.)<.0021
                    and abs(sum(result[k][2] for k in ('quoted_fixed','quoted_cut','quoted_raise'))-
                            result['quoted_feasible'][2])<.0021,'Conditional partition of required movements')
            hits=earlier['score'][arm][key]['titles']['physical']['branch']['joint_close']
            require(hits['support']<=result['quoted_fixed'][0] and hits['mass']<=result['quoted_fixed'][2],
                    'Signed matching equilibrium is physically feasible without a change')
    return titles.advance.hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
