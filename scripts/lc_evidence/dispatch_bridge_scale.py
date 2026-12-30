"""#958. Handoff levels and growth rates on saved D addresses. No new solve."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_bridge_clock as clock, dispatch_bridge_paths as paths
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_bridge_scale_20261230.json'
PUBLIC = VERIFY/REG.name
UNIT = VERIFY/'lc_evidence_dispatch_inherited_price_20261229.json'
old, states = clock.reset, paths.s
FILES = list(dict.fromkeys([*clock.FILES,*paths.FILES,clock.PUBLIC,paths.PUBLIC,
                            paths.spot.PUBLIC,UNIT,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_bridge_scale.py']))
SCALES = ('common','own')
METHODS = ('continued','reset','bridge_common','bridge_own')
EPS,BAND,SURVIVAL = 1.e-10,.01,.99
SIGN = paths.spot.sign


def signature():
    r = read(REG)
    require(r['id']==958 and r['counts']==[20,13824,1728] and
            (r['arm'],r['rule'])==(old.dated.ARM,old.dated.RULE) and
            (r['align'],r['band'],r['survival'])==(EPS,BAND,SURVIVAL) and BAND==paths.BAND and
            states.FIELDS[10:15]==('q','s','q0','s0','pick') and states.FIELDS[8]=='flex',
            'Fixed calendar, units and flow definitions')
    return old.canonical(fingerprints(FILES))


def equal(x,y):
    require(np.allclose(x,y,rtol=0.,atol=EPS),'Physical identity or signed comparison changed')


def ledger(a):
    """Prior and current output/stock, then current pickup and flexible dispatch."""
    before,now = a[:,12:14],a[:,10:12]
    flow = np.column_stack((a[:,14],before[:,0]*np.exp(a[:,8])))
    require(np.all(before>0) and np.all(now>0) and np.all(flow>=0),'Positive support')
    equal(np.log(now/before),a[:,1:3])
    equal(now[:,1],SURVIVAL*before[:,1]+now[:,0]-flow.sum(1))
    return before,now,flow


def weight(x,y):
    # Integral of 1/u along the straight segment from x to y, including equal levels.
    d = y-x
    return np.divide(np.log1p(d/x),d,out=1./x,where=d!=0.)


def compare(left,right,ratio,unit):
    """ratio = newer survey tonne scale / earlier scale. Both trees keep their own lag."""
    require(left.shape==right.shape and len(left)>0 and 0<ratio<np.inf and 0<unit<np.inf,
            'One matching row per sign sequence and strictly positive scales')
    a0,a1,f = ledger(left)
    b0,b1,g = ledger(right)
    delta = right[:,1:3]-left[:,1:3]
    result = {}
    for label,c in zip(SCALES,(1.,ratio),strict=True):
        jump,move = np.log(c*b0/a0),np.log(c*b1/a1)
        equal(move-jump,delta)
        gap0,gap1 = c*b0-a0,c*b1-a1
        w0,w1 = weight(a0[:,1],c*b0[:,1]),weight(a1[:,1],c*b1[:,1])
        terms = np.column_stack(((SURVIVAL*w1-w0)*gap0[:,1],w1*gap1[:,0],
                                  -w1[:,None]*(c*g-f)))
        equal(terms.sum(1),delta[:,1])
        splice = np.log(c*b1/a0)
        equal(splice-right[:,1:3],jump)
        result[label] = dict(splice=splice,terms=terms.mean(0),abs_prev=abs(jump).mean(0),
            abs_shift=abs(move).mean(0),abs_growth=abs(delta).mean(0),
            gap_pre=abs(gap0/unit).max(1).min(),gap_end=abs(gap1/unit).max(1).min(),
            abs_flow=abs(np.c_[gap1[:,1],gap1[:,1]-gap0[:,1]]/unit).mean(0))
    equal(result['own']['splice']-result['common']['splice'],np.log(ratio))
    return result


def measure(x,y):
    m = x.mean(0)
    h = ((SIGN(x)==SIGN(y))&(abs(x-y)<=BAND)).all(1)
    hit = SIGN(m)==SIGN(y)
    return dict(direction=np.r_[hit,hit.all()],error=m-y,build=m[1]>0,
                support=h.any(),mass=h.mean())


def window(d,layout,panel,truth,handoff,unit,prior):
    u = layout['reset'][-1]
    a,b = panel['second'+d],panel['first'+u]
    idx = clock.align(layout['old'],layout['reset'])
    require((len(a),len(b))==(layout['n'],layout['unique']) and handoff['next']==u
            and handoff['shared']==layout['reset'][:-1],'Shared natural month suffix')
    equal(a[:,12:14],panel['first'+d][:,10:12].repeat(8,axis=0))
    ratio = 1.+handoff['reported_anchor_change'][0]
    equal(np.log(ratio),prior['scale_log'])
    parts = compare(a,b[idx],ratio,unit)
    equal(parts['common']['gap_pre'],handoff['score']['joint']['observed_scope']['minimum'])
    cases = dict(continued=a[:,1:3],reset=b[:,1:3])
    for k,row in parts.items():
        cases['bridge_'+k] = row.pop('splice')
        for key,val in row.items():
            expected = prior[k][key]
            if key=='abs_flow':
                expected = np.asarray(expected)[[3,6]]
            equal(val,expected)
    measurements = {}
    for name,z in cases.items():
        rec = measure(z,truth)
        prev = prior['methods'][name]
        equal(rec['error'],prev['bias'])
        equal(rec['direction'],prev['direction'])
        equal(rec['mass'],prev['mass'][-1])
        require(rec['support']==prev['support'][-1],'Joint support')
        measurements[name] = rec
    return dict(methods=measurements,scales=parts,growth=truth[1]>0,scale=abs(np.log(ratio)))


def summary(rows):
    actual = np.array([r['growth'] for r in rows])
    report = dict(n=len(rows),growth=int(actual.sum()),methods={},scales={},
                  scale_abs=float(np.mean([r['scale'] for r in rows])))
    for k in METHODS:
        x = [r['methods'][k] for r in rows]
        build = np.array([r['build'] for r in x])
        report['methods'][k] = dict(
            direction=np.sum([r['direction'] for r in x],axis=0).tolist(),
            rms=np.sqrt(np.mean(np.square([r['error'] for r in x]),0)).tolist(),
            hits=int(sum(r['support'] for r in x)),mass=float(np.mean([r['mass'] for r in x])),
            builds=[int((actual&build).sum()),int((~actual&build).sum())])
    for k in SCALES:
        x = [r['scales'][k] for r in rows]
        report['scales'][k] = {name:(int(sum(r[name]>.01 for r in x)) if name.startswith('gap_')
                   else np.mean([r[name] for r in x],axis=0).tolist()) for name in x[0]}
    return report


def edition(lab,ed,source,prior,reference):
    panels,seal = states.load(lab,ed,'D')
    require(seal==reference['panels'],'Original #956 archive')
    path = lab/'夜间_20261229/同码现货'/f'rows{ed}.json'
    require(digest(path)==read(paths.spot.PUBLIC)['private'],'Original signed quantities')
    targets = read(path)
    unit = read(UNIT)['comparison']['original']['inputs']['quantity_scale']
    rows,stable = [],[]
    for d,layout in clock.windows().items():
        u = layout['reset'][-1]
        y = np.array(targets[u]['actual']['close'][1:3])
        equal(y,targets[u]['actual']['settle'][1:3])
        record = window(d,layout,panels,y,source[d],unit,prior['cases'][d])
        rows.append(record)
        if not any(source[d]['old_survey']<=m<=u for m in old.EXPANSIONS):
            stable.append(record)
    return dict(full=summary(rows),stable=summary(stable))


def compute(lab):
    require(lab.is_absolute() and not lab.is_relative_to(ROOT),'Private inputs only')
    code = signature()
    proof = lab/'结构续验_20261230/延续辨别/量纲/量纲.json'
    require(digest(proof)==read(REG)['receipt'],'Unaltered pre-registration comparison')
    prior = read(proof)
    source = old.old_receipt(lab,read(old.REG))['full']
    reference = read(paths.PUBLIC)
    a,b = [edition(lab,e,source,prior,reference) for e in 'AB']
    require(a==b and signature()==code,'Both archives and frozen sources')
    row = dict(id=958,code=code,editions=2,solves=0,counts=read(REG)['counts'],**a)
    return dict(row,sha=old.canonical(row))


def verify(z):
    ref = read(paths.PUBLIC)
    paths.verify(ref)
    clock.verify(read(clock.PUBLIC))
    require(z['id']==958 and z['code']==signature() and z['editions']==2 and z['solves']==0
            and z['counts']==read(REG)['counts'] and
            z['sha']==old.canonical({k:v for k,v in z.items() if k!='sha'}),'Frozen #958 receipt')
    for group,n in [('full',20),('stable',15)]:
        r = z[group]
        require(r['n']==n and 0<=r['growth']<=n and set(r['methods'])==set(METHODS)
                and set(r['scales'])==set(SCALES),'Complete scope')
        for row in r['methods'].values():
            q,s,j = row['direction']
            good,bad = row['builds']
            require(max(0,q+s-n)<=j<=min(q,s)<=max(q,s)<=n and 0<=good<=r['growth']
                    and 0<=bad<=n-r['growth'] and good+n-r['growth']-bad==s
                    and 0<=row['mass']<=row['hits']/n<=1 and min(row['rms'])>=0,
                    'Directions, stock events and joint addresses')
        equal(r['scales']['common']['abs_growth'],r['scales']['own']['abs_growth'])
    for k,j in zip(('continued','reset'),paths.MODES,strict=True):
        r = z['full']['methods'][k]
        for mark in paths.MARKS:
            h = ref['results']['primary'][mark]
            require(h['growth']==z['full']['growth'] and r['direction'][:2]==h[j]['sign'][1:3]
                    and r['builds'][0]==h[j]['growth_hit'] and r['hits']==h[j]['hits']['physical']['windows'],
                    'Original physical outcomes')
            equal(r['mass'],h[j]['hits']['physical']['mass'])
            equal(r['rms'],h[j]['rms'][1:3])
            equal(z['full']['scales']['common']['abs_growth'],h['mean_shift'])
    pre = read(old.PUBLIC)['aggregate']['changes']['score/different_conversion']['observed_scope']
    require([z['full']['scales'][k]['gap_pre'] for k in SCALES]==pre[:2],'Two #912 handoff counts')


def main():
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    z = compute(opt.lab) if opt.lab else read(PUBLIC)
    verify(z)
    if opt.publish:
        require(opt.lab and not PUBLIC.exists(),'First private reconstruction only')
        write_json(PUBLIC,z)
    require(read(PUBLIC)==z,'Identical public receipt')
    print(z['counts'],[z['full']['methods'][k]['builds'] for k in METHODS])


if __name__=='__main__':
    main()
