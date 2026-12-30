"""#971. Energy discrimination with hidden branches and a shared innovation calendar."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import dispatch_local_resolution as printout, dispatch_industry_screen_curve as curve
from . import dispatch_industry_spot_leg as data, dispatch_industry_score_support as scores
from .record import ROOT, VERIFY, read, fingerprints, require, digest

REG = ROOT/'references/lc_evidence_dispatch_support_mixture_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*printout.FILES,printout.PUBLIC,*curve.FILES,curve.PUBLIC,
                            *data.FILES,data.PUBLIC,*scores.FILES,scores.PUBLIC,
                            REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_mixture.py']))
seal = printout.canonical
SPEC = read(REG)
BINS = 65536
GUARD = 1.e-12
SETS = dict(four=[0,1,2,3],plus_second=[0,1,2,3,5],both=[0,1,2,3,4,5])
WINDOWS = dict(full=22,late=14,timed=4)
SIDES = ('plus','minus')
DAYS = curve.t.s.DAYS
CAL = tuple(str(m) for m in np.arange(np.datetime64('2024-08'),np.datetime64('2026-07')))


def signature():
    require(SPEC==read(REG) and SPEC['id']==971 and SPEC['sets']==SETS and SPEC['windows']==WINDOWS
            and SPEC['bins']==BINS and SPEC['guard']==GUARD and SPEC['screen']==.1 and
            tuple(SPEC['axes'])==printout.PARAMETERS and tuple(SPEC['h'])==printout.STEPS and
            tuple(SPEC['marks'])==data.MARKS and tuple(d for d in CAL if d!='2025-04')==DAYS and
            tuple(curve.t.NAMES[k] for k in (1,3,5))==printout.PARAMETERS,'Frozen local comparison')
    return seal(fingerprints(FILES))


def align(selected,values):
    """Keep unscored calendar letters, including a January letter if first scored is March 26."""
    require(list(selected)==sorted(set(selected)) and len(selected)==len(values)>0
            and all(d in DAYS for d in selected),'Selected original dates')
    start = CAL.index(selected[0])-int(selected[0]=='2026-03')
    v = dict(zip(selected,values,strict=True))
    for d,z in v.items():
        require(z.shape==((512,) if d=='2026-03' else (64,)) and np.isfinite(z).all(),
                'One two- or three-letter emission per date')
    return [v.get(d,np.zeros(64)) for d in CAL[start:CAL.index(selected[-1])+1]]


def counts(rows):
    """Exact integer histogram with one-letter memory, two immediately before a triple.

    Prefix weights use base 2**32 limbs. Each histogram cell is normalized after a
    month. At most 24 letters imply <= 2**72 paths, hence <= 2**40 high words
    even before carry. Low words add at most 64 terms per output state.
    """
    require(1<=len(rows)<=23 and rows[0].shape==(64,) and
            all(a.shape in ((64,),(512,)) and a.dtype.kind in 'iu' and 0<=a.min()<=a.max()
                for a in rows),'Calendar increments')
    a = np.zeros((2,8,1),dtype=np.uint64)
    a[0] = 1
    for j,inc in enumerate(rows):
        keep = j+1<len(rows) and rows[j+1].size==512
        more = np.zeros((2,64 if keep else 8,a.shape[-1]+int(inc.max())),dtype=np.uint64)
        require(a.shape[1]*8==inc.size,'Shared calendar indexing')
        for u,costs in enumerate(inc.reshape(-1,8)):
            for k,cost in enumerate(costs):
                end = 8*(u%8)+k if keep else k
                offset = int(cost)
                more[:,end,offset:offset+a.shape[-1]] += a[:,u]
        more[1] += more[0] >> 32
        more[0] &= 0xffffffff
        a = more
    result = a.sum(axis=1,dtype=np.uint64)
    require(mass(result)==8**(len(rows)+1),'Exact calendar mass')
    return result


def mass(pair):
    return int(pair[0].sum(dtype=np.uint64))+(int(pair[1].sum(dtype=np.uint64))<<32)


def error_band(rows,bins=BINS):
    """Bound Pr(sum >= 0), counting ties against the generating distribution."""
    width = sum(float(np.ptp(x)) for x in rows)
    unit = width/bins if width>0 else 1.
    z = [np.rint((x-x.min())/unit).astype(np.int64) for x in rows]
    r = len(rows)*GUARD+sum(float(abs((x-x.min())-unit*a).max())
                           for a,x in zip(z,rows,strict=True))
    pair = counts(z)
    grid = sum(float(x.min()) for x in rows)+unit*np.arange(pair.shape[1])
    lo = mass(pair[:,grid>=r])
    hi = mass(pair[:,grid>=-r])
    n = 8**(len(rows)+1)
    require(0<=lo<=hi<=n,'Calendar CDF bound')
    return dict(lower=lo/n,upper=hi/n,counts=[lo,hi,n],guard=r/len(rows))


def exposure(table):
    """Outer Euclidean perturbation of real log(Q),log(S) changes under print rounding."""
    m = np.array(table).reshape(2,2,2)
    require((m[:,:,0]>m[:,:,1]).all() and (m[:,:,1]>0).all(),'Original printed levels')
    ratio = m[:,:,1]/m[:,:,0]
    down = np.log1p(-ratio[:,1])-np.log1p(ratio[:,0])
    up = np.log1p(ratio[:,1])-np.log1p(-ratio[:,0])
    return float(np.linalg.norm(np.maximum(up,-down)))


def original(x):
    """#869 represents the last two entries as mean and second-minus-first."""
    a,b = x[...,-2],.5*x[...,-1]
    return np.stack([*(x[...,k] for k in range(4)),a-b,a+b],axis=-1)


def read_rows(lab,ed):
    r = read(printout.PUBLIC)
    printout.verify(r)
    p = read(lab/'resolution775'/('audit'+ed+'.json'))
    require(seal(p)==r['private_sha'] and tuple(p['dates'])==DAYS,'Same #775 disclosure and precision')
    s = read(data.PUBLIC)
    data.verify(s)
    path = lab/'夜间_20261229'/'同码现货'/('rows'+ed+'.json')
    require(digest(path)==s['private'],'Full physical and market book')
    book = read(path)
    curve.verify(read(curve.PUBLIC))
    g = read(curve.t.PUBLIC)
    curve.t.verify(g)
    tangent,risk,worst = curve.data(lab,ed,g)
    timed = [d for d,v in zip(DAYS,p['audit'],strict=True) if v]
    windows = dict(full=list(DAYS),late=list(DAYS[8:]),timed=timed)
    require({k:len(z) for k,z in windows.items()}==WINDOWS,'Availability masks')
    output = []
    for a,h in enumerate(printout.STEPS):
        idx = 2*np.array([1,3,5])+curve.t.STEPS.index(h)
        v = np.array(p['proofs']['full'][a]['QS']['supporting_normal'])
        v *= np.sign(v[np.flatnonzero(v)[0]])
        require(abs(abs(v).max()-1)<1.e-10,'Original unit supporting normal')
        rows = {}
        for j,d in enumerate(DAYS):
            x = original(tangent[d][0])
            y = {k:np.array(book[d]['actual'][k]) for k in data.MARKS}
            require(x.shape==(512 if d=='2026-03' else 64,6) and
                    abs(x-np.array(book[d]['model'])).max()<1.e-10,'Identical hidden branches')
            jac = original(tangent[d][1]['total'][:,idx])
            dx = h*np.einsum('ijk,j->ik',jac,v)
            require(abs(2*h*jac[:,:,1:3].mean(0).T-np.array(p['designs'][a][j])).max()<1.e-10,
                    'Same departure in physical mean')
            rows[d] = x,dx,y,exposure(p['levels'][j])
        output.append((rows,dict(h=h,faces=risk[idx].tolist(),extrapolation=worst[idx].tolist())))
    return output,windows

def emissions(x,delta,actual,cols):
    """Forecast never receives the truth's address. Diagonal energy terms stay in."""
    v = [(x+s*delta)[:,cols] for s in (1,-1)]
    truth = np.vstack([y[cols] for y in actual.values()])
    pool = np.vstack([*v,truth])
    n = len(x)
    loss = []
    for i,w in enumerate(v):
        dist = cdist(w,pool)
        self_term = .5*dist[:,i*n:(i+1)*n].mean()
        loss.append(dist.mean(0)-self_term)
    loss = np.array(loss)
    dif = loss[0]-loss[1]
    inner = [(dif[:n],loss[0,:n]),(-dif[n:2*n],loss[1,n:2*n])]
    require(max(q[0].mean() for q in inner)<=GUARD and
            abs(sum(inner[0][0]-inner[1][0])/n)<GUARD,'Proper symmetric energy discrepancy')
    w = x[:,cols]
    obs = cdist(w,truth).mean(0)-.5*cdist(w,w).mean()
    return inner,np.column_stack((obs,loss[:,2*n:].T))


def compare_range(xs,actual,margin,n):
    lo,hi = scores.extremes(xs)
    lo,hi = lo/n,hi/n
    return dict(lo=lo,hi=hi,mean=float(sum(a.mean() for a in xs)/n),
                outside=[bool(v<lo-margin-GUARD or v>hi+margin+GUARD) for v in actual])


def screen(selected,values,ticks,exact):
    n = len(selected)
    marks = np.stack([values[d][1] for d in selected]).mean(0)
    radius = float(np.mean([ticks[d] for d in selected]))
    out = dict(observed=marks.tolist(),physical=radius)
    for k,arm in enumerate(SIDES):
        gaps = align(selected,[values[d][0][k][0] for d in selected])
        levels = align(selected,[values[d][0][k][1] for d in selected])
        observed = marks[:,1+k]
        signed = observed-marks[:,2-k]
        band = error_band(gaps)
        span = compare_range(gaps,signed,2*radius,n)
        absolute = compare_range(levels,observed,radius,n)
        if exact:
            # Full enumeration. A two-way split would cut through the March triple.
            require(len(gaps)==5,'Fixed timed calendar')
            word = np.arange(8**6,dtype=np.int64)
            total = sum(row[(word//8**i)%len(row)] for i,row in enumerate(reversed(gaps)))
            mn,mx = scores.extremes(gaps)
            require(abs(mn-total.min())<GUARD and abs(mx-total.max())<GUARD,'Independent extrema')
            a,b = (int((total>=sign*len(gaps)*GUARD).sum()) for sign in (1,-1))
            scale = band['counts'][2]
            require(a<=band['counts'][1] and b>=band['counts'][0] and 0<=a<=b<=scale,
                    'Independent split enumeration')
            band['split'] = [a/scale,b/scale]
        out[arm] = dict(error=band,contrast=span,level=absolute)
    return out


def get_decision(reports):
    cases = [a['windows'][win] for a in reports for win in ('full','timed')]
    kept = [panel[k][s] for panel in cases for k in SETS for s in SIDES]
    rate = all(v['error']['upper']<=SPEC['screen'] for v in kept)
    compatible = all(not any(v['level']['outside']) for v in kept)
    incremental = all(w[k][s]['error']['upper']<w['four'][s]['error']['lower']
                      for w in cases for k in ('plus_second','both') for s in SIDES)
    return dict(discriminate=rate,level=compatible,incremental=incremental,
                promote=rate and compatible and incremental)


def compute(lab,ed):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Read-only private inputs')
    code = signature()
    scores.verify(read(scores.PUBLIC))
    archive,windows = read_rows(lab,ed)
    blocks = []
    for rows,diagnostics in archive:
        grids = {k:{} for k in WINDOWS}
        for label,cols in SETS.items():
            values = {d:emissions(*rows[d][:3],cols) for d in DAYS}
            ticks = {d:rows[d][3] for d in DAYS}
            for name,dates in windows.items():
                # Independent count on the short exact history. 2026-03 still has its third letter.
                grids[name][label] = screen(dates,values,ticks,name=='timed')
            print(ed,diagnostics['h'],label,'complete',flush=True)
        blocks.append(dict(**diagnostics,windows=grids))
    require(signature()==code,'Sealed inputs')
    result = dict(id=971,code=code,blocks=blocks,decision=get_decision(blocks))
    return dict(**result,sha=seal(result))


def verify(r):
    require(r['id']==971 and r['code']==signature() and
            r['sha']==seal({k:v for k,v in r.items() if k!='sha'}) and
            [a['h'] for a in r['blocks']]==list(printout.STEPS),'Full receipt and steps')
    for block in r['blocks']:
        require(set(block['windows'])==set(WINDOWS) and len(block['faces'])==3 and
                len(block['extrapolation'])==3,'Two tangent sizes')
        for group,items in block['windows'].items():
            require(set(items)==set(SETS),'All three information sets')
            for key,case in items.items():
                values = np.asarray(case['observed'])
                require(values.shape==(2,3) and np.isfinite(values).all()
                        and values.min()>=0. and case['physical']>0.,'Observed scores')
                for j,s in enumerate(SIDES):
                    d = case[s]
                    e = d['error']
                    a,b,n = e['counts']
                    require(n==8**dict(full=24,late=15,timed=6)[group] and 0<=a<=b<=n and
                            e['lower']==a/n and e['upper']==b/n and e['guard']>=GUARD*.999 and
                            d['contrast']['mean']<=GUARD,'Conditional calendar probability')
                    if group=='timed':
                        require(0<=e['split'][0]<=e['split'][1]<=1 and e['split'][0]<=e['upper']
                                and e['split'][1]>=e['lower'],'Short-period enumeration')
                    for axis,y,rad in (('level',values[:,1+j],case['physical']),
                                       ('contrast',values[:,1+j]-values[:,2-j],2*case['physical'])):
                        z = d[axis]
                        require(z['lo']-GUARD<=z['mean']<=z['hi']+GUARD and
                                z['outside']==[bool(v<z['lo']-rad-GUARD or v>z['hi']+rad+GUARD)
                                               for v in y],'Calendar extrema and print allowance')
                require(abs(case['plus']['contrast']['mean']-case['minus']['contrast']['mean'])<GUARD,
                        'Symmetric between-law separation')
                if key=='four' and group=='late':
                    ref = read(scores.PUBLIC)['summary']['D_ES']
                    require(abs(values[0,0]-ref['observed'])<1.e-10,'Original #889 close score')
    require(r['decision']==get_decision(r['blocks']),'Screen without estimation')
    return r['decision']


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda a:Path(a).resolve())
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    require(a.lab or not a.publish,'Private calculation required')
    if a.lab:
        result = compute(a.lab,'A')
        require(result==compute(a.lab,'B'),'Independent records agree')
        print(verify(result))
        if a.publish:
            data.c.issue.basis.seal(PUBLIC,result)
        require(read(PUBLIC)==result,'Signed receipt')
    else:
        print(verify(read(PUBLIC)))
