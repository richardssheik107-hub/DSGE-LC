"""#629. Conditional upper bounds for the effect of extra pickup delays on observed stocks."""
import argparse
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from . import dispatch_pool as pool
from .record import ROOT, digest, fingerprints, read, require, write_json

REG=ROOT/'references/lc_evidence_dispatch_delay_20261228.json'
P=read(REG)
FILES=[*pool.FILES,REG,Path(__file__).resolve()]
eps=pool.hull.split.DEAD
sign=pool.hull.split.sign


def intersect(gaps,held,flex,margin=eps):
    """Is |gap_i-a*held_i-b*flex_i|<=margin jointly feasible for one a,b in [0,1]?

    Eliminate b using pairwise lower/upper inequalities; retain a witness.
    Evaluate the supplied float coordinates as exact rationals.
    """
    require(len(gaps)==len(held)==len(flex)>0 and np.isfinite([gaps,held,flex]).all()
            and min(held)>=0 and min(flex)>=0 and margin>=0,'Bounded proportional changes')
    lower=[(F(0),F(0))]
    upper=[(F(1),F(0))]
    guards=[]
    band=F(float(margin))
    for values in zip(gaps,held,flex,strict=True):
        g,h,f=map(lambda v:F(float(v)),values)
        if f==0:
            guards.extend([(h,g+band),(-h,-g+band)])
        else:
            lower.append(((g-band)/f,-h/f))
            upper.append(((g+band)/f,-h/f))
    guards.extend((s-t,v-u) for u,s in lower for v,t in upper)
    left,right=F(0),F(1)
    for slope,bound in guards:
        if slope>0:
            right=min(right,bound/slope)
        elif slope<0:
            left=max(left,bound/slope)
        elif bound<0:
            return False
    if left>right:
        return False
    beta=max(v+s*left for v,s in lower)
    require(F(0)<=beta<=F(1) and all(beta<=v+s*left for v,s in upper),
            'Exact common interval witness')
    return True


def postpone(due,change,picked):
    r=.09375
    new=r*due+.25*change
    old=r*due-.75*change
    require(np.isfinite([new,old,due,picked]).all() and
            min(np.min(new),np.min(old),np.min(picked-new))>0.,'Eligible first lot and older lot')
    np.testing.assert_allclose(picked,due-new+.99*old,atol=1.e-11,rtol=0.)
    return new


def bound(observed,base,held,flex,up):
    room=held+flex
    gap=observed-base
    low=sign(gap[up]-room[up])>0
    high=sign(gap[up])<0
    within=~(low|high)
    positive=sign((base+room)[up])>0
    require(not np.any(low&high),'Ordered screen')
    return dict(builds=int(up.sum()),can_turn_positive=int(positive.sum()),
                level_match=int(within.sum()),already_above=int(high.sum()),still_below=int(low.sum()),
                common_build=intersect(gap[up],held[up],flex[up]),
                common_all=intersect(gap,held,flex))


def measure(arm,series):
    require(arm in P['arms'] and pool.hull.solver.PLAN['arms'][arm][0]==.5,
            'Initial half of prepaid first lot postponed')
    dates=pool.DATES
    survey=np.array([series['survey'][d] for d in dates])[:,:2]
    actual,h=survey.T
    field=lambda k:np.asarray([series['fields'][d][k] for d in dates])
    stock=field('observed')
    eligible=postpone(field('due'),field('held'),field('picked'))
    exclude=pool.hull.solver.PLAN['arms'][arm][2]
    share=eligible*(1.-exclude)
    flex=field('flexible')
    output=field('output')
    shift=exclude*(field('toll_change')+field('held'))
    np.testing.assert_allclose(stock,output-field('loss')-field('picked')-flex-shift,
                               atol=1.e-10,rtol=0.)
    up=sign(h)>0
    require(len(h)==22 and int(up.sum())==11 and np.min(flex)>0.,'Full common survey support')
    z=np.zeros_like(flex)
    relaxations=dict(hold=(share,z),flex=(z,flex),both=(share,flex))
    results={}
    for mode,start in [('model',stock),('replace_q',stock+(actual-output))]:
        results[mode]=dict(positive_at_start=int((sign(start[up])>0).sum()),
                           **{name:bound(h,start,*x,up) for name,x in relaxations.items()})
        for k in ('hold','flex'):
            for n in ('level_match','can_turn_positive'):
                require(results[mode][k][n]<=results[mode]['both'][n],'Monotone outer envelope')
    return results


def run(root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Private receipt directory')
    stamp=fingerprints(FILES)
    receipt=read(root/'pool625.json')
    require(receipt['sha256_lf']==fingerprints(pool.FILES),'Same #625 procedure')
    results={}
    for rule in pool.RULES:
        path=root/'hull617'/(rule+'.json')
        require(digest(path)==receipt['sources'][rule],'Retained source signatures')
        rows,_,pins=pool.hull.split.load_records(root,rule,P['arms'])
        marks=read(path)['seals']
        require(all(marks[a]==pins[a] for a in P['arms']),'Score bindings')
        results[rule]={a:measure(a,rows[a]) for a in P['arms']}
    require(stamp==fingerprints(FILES),'Frozen study')
    report=dict(id=629,sha256_lf=stamp,source=digest(root/'pool625.json'),summary=results)
    if not out.exists():
        write_json(out,report)
    require(read(out)==report,'Stable counts')
    for arm in P['arms']:
        for rule in pool.RULES:
            r=results[rule][arm]
            print(arm,rule,[(k,m['positive_at_start'],
                  [(m[l]['can_turn_positive'],m[l]['level_match'],m[l]['already_above'],
                    m[l]['common_build']) for l in ('hold','flex','both')]) for k,m in r.items()])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for s in ('root','out'):
        parser.add_argument('--'+s,type=Path,required=True)
    run(**vars(parser.parse_args()))
