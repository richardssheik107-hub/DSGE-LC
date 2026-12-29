"""#879. Retrospective tests of one stock reading on the unchanged 22-month calendar."""
import argparse
from math import hypot, fsum
from pathlib import Path

import numpy as np

from . import dispatch_industry_cov_bound as prior
from .record import ROOT, VERIFY, read, require, digest, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_level_error_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve(),
                             ROOT/'tests/test_lc_dispatch_industry_level_error.py']))
MARKS = prior.MARKS
STEPS = ('marginal','spread','orthogonal')
JAN = '2026-01'
basis = prior.basis


def signature():
    require(read(REG)['id']==879 and prior.CELLS==16 and prior.PAD==1.e-10
            and len(prior.DATES)==22,'Fixed scope and projection envelope')
    return basis.canonical(fingerprints(FILES))


def incidence(days):
    """Columns are +1 at the end of a recorded increment, -1 at its start."""
    require(len(days)>1 and list(days)==sorted(set(days)),'Distinct sorted months')
    end = np.array(days,dtype='datetime64[M]')
    start = end-1
    levels = np.union1d(end,start)
    mask = (end[:,None]==levels).astype(int)-(start[:,None]==levels).astype(int)
    require(np.all((mask==1).sum(1)==1) and np.all((mask==-1).sum(1)==1),'Two endpoints')
    return tuple(map(str,levels)),mask


def overlap(*segments):
    if not all(segments):
        return []
    lo,hi = max(s[0] for s in segments),min(s[1] for s in segments)
    return [lo,hi] if lo<=hi else []


def interval(value,slope,box):
    """Closed inverse image, with no arbitrary restriction on the log correction."""
    a,b = box['lower'],box['upper']
    require(np.isfinite([a,b,value,slope]).all() and a<=b,'Ordered finite projection')
    if slope==0.:
        return [-np.inf,np.inf] if a<=value<=b else []
    return sorted([float((a-value)/slope),float((b-value)/slope)])


def projection(blocks,direction):
    return [np.column_stack((a[:,:2]@direction,a[:,2])) for a in blocks]


def reverse(selected,dates,k=8):
    """Replay both projected bounds backwards, with two future letters as state."""
    n = len(selected)
    c = np.mean([a.mean(0) for a in selected],axis=0)
    rows = dict(zip(dates,selected,strict=True))
    def upper(s):
        z = {d:(v-c)*[1,s] for d,v in rows.items()}
        u = [b[:,0]-b[:,1] for b in z.values()]
        lo,hi = [fsum(f(t) for t in u)/n for f in (min,max)]
        h = (hi-lo)/prior.CELLS
        q = lo+h*(np.arange(prior.CELLS)+.5)
        state = np.zeros((len(q),k,k))
        for d in range(dates[-1],dates[0]-1,-1):
            if d in z:
                x,y = z[d].T
                term = 4*x*y+2*np.outer(q,x-y)
                value = term.reshape(len(q),-1,k,k)
            else:
                value = np.zeros((len(q),1,k,k))
            # state is indexed by letters at d-1,d. Collapse d.
            state = (value+state[:,None]).max(axis=3)
            if state.shape[1]==1:
                state = np.repeat(state,k,axis=1)
        return float((max(state.max((1,2))/n-q*q)+h*h/4)/4+prior.PAD)
    return -upper(-1),upper(1)


def same(x,y):
    require(np.allclose(x,y,rtol=0.,atol=1.e-12),'Independent covariance accounting')


def examine(b,observed,limits,spread,blocks,dates):
    # For each mark, a single path must explain both spot and common.
    # Their correction slopes are b0,bj. The perpendicular projection
    # eliminates delta before any interval is selected.
    single = [interval(x,h,z) for x,h,z in zip(observed,b,limits,strict=True)]
    row = dict(single=dict(zip(MARKS,single,strict=True)))
    for j,key in enumerate(('close','settle'),1):
        norm = hypot(b[0],b[j])
        require(norm>0,'Nonzero paired slope')
        normal = np.array([-b[j],b[0]])/norm
        pair = observed[[0,j]]
        val = float(normal@pair)
        same(normal@b[[0,j]],0.)
        same(val,(b[0]*observed[j]-b[j]*observed[0])/norm)
        projected = projection(blocks,normal)
        limit = prior.bound(projected,dates)
        same(reverse(projected,dates),[limit['lower'],limit['upper']])
        marginal = overlap(single[0],single[j])
        diff = interval(observed[j]-observed[0],b[j]-b[0],spread)
        combined = overlap(marginal,diff)
        if combined:
            for delta in combined:
                same(normal@(pair+delta*b[[0,j]]),val)
        allowed = limit['lower']<=val<=limit['upper']
        row[key] = dict(marginal=marginal,spread=combined,orthogonal=combined if allowed else [],
                        contrast=dict(unit=normal.tolist(),observed=val,**limit))
    row['both'] = {s:overlap(row['close'][s],row['settle'][s]) for s in STEPS}
    return row


def summarize(segments):
    """Nearest boundary in absolute log units. Inclusion does not establish a path."""
    candidates = {}
    for level,pair in segments.items():
        if pair:
            require(np.isfinite(pair).all() and pair[0]<=pair[1],'Bounded correction interval')
            candidates[level] = max(pair[0],min(0.,pair[1]))
    order = sorted(candidates,key=lambda d:(abs(candidates[d]),d))
    nearest = [dict(level=d,delta=candidates[d]) for d in order[:2]]
    return dict(unknown=len(order),excluded=len(segments)-len(order),nearest=nearest)


def compute(lab,edition):
    code = signature()
    market,model = prior.inputs(lab,edition)
    days = prior.DATES
    calendar = list(map(prior.source.c._calendar_date,days))
    blocks = [model[d] for d in days]
    levels,mask = incidence(days)
    require(len(levels)==24 and [tuple(d for d,a in zip(days,col,strict=True) if a)
            for col in mask.T]==prior.omissions()['one_level'],'Same readings and adjacency')
    full = read(prior.PUBLIC)['cases']['full']['values']
    require(prior.evaluate(market,model,())['values']==full,'Original #876 full-window accounting')
    levels_x = np.array([market[d] for d in days])
    x,y = levels_x[:,:3],levels_x[:,3]
    observed = np.array([full[k]['observed'] for k in MARKS])
    limits = [full[k] for k in MARKS]
    slope = mask.T@(x-x.mean(0))/len(days)
    same(slope.sum(0),np.zeros(3))
    spread = prior.bound(projection(blocks,[-1.,1.]),calendar)
    rows = {}
    for level,col,b in zip(levels,mask.T,slope,strict=True):
        # Directly perturb both signed increments. Recompute the population
        # covariance with centered products independently of the slope formula.
        for step in (-1.,1.):
            direct = [prior.source.covariance(v,y+step*col) for v in x.T]
            same(observed+step*b,direct)
        rows[level] = examine(b,observed,limits,spread,blocks,calendar)
    singles = {k:summarize({d:v['single'][k] for d,v in rows.items()}) for k in MARKS}
    totals = {key:{s:summarize({d:v[key][s] for d,v in rows.items()}) for s in STEPS}
              for key in ('close','settle','both')}
    result = dict(id=879,code=code,prior=digest(prior.PUBLIC,True),private=basis.canonical(rows),
                  increments=len(days),levels=len(levels),single=singles,paired=totals,
                  common_minus_spot=spread,january=rows[JAN])
    return dict(result,sha=basis.canonical(result))


def verify(r):
    earlier = read(prior.PUBLIC)
    prior.verify(earlier)
    require(r['id']==879 and r['code']==signature() and r['prior']==digest(prior.PUBLIC,True)
            and r['increments']==22 and r['levels']==24 and len(bytes.fromhex(r['private']))==32
            and r['sha']==basis.canonical({k:v for k,v in r.items() if k!='sha'}),
            'Public certificate and frozen comparison')
    names = incidence(prior.DATES)[0]
    def metric(item):
        n = item['unknown']
        nearest = item['nearest']
        require(type(n) is int and 0<=n<=24 and item['excluded']==24-n
                and len(nearest)==len({v['level'] for v in nearest})==min(n,2)
                and all(v['level'] in names and np.isfinite(v['delta']) for v in nearest)
                and nearest==sorted(nearest,key=lambda v:(abs(v['delta']),v['level'])),
                'Endpoint counts and absolute log distances')
        return n
    def check_limit(z):
        seq = [z[k] for k in ('lower','attained_low','attained_high','upper')]
        require(np.isfinite(seq).all() and seq==sorted(seq),'Projection envelope and feasible words')
    check_limit(r['common_minus_spot'])
    require(r['single'].keys()==set(MARKS) and r['paired'].keys()=={'close','settle','both'},
            'Separate marks and intersection sensitivity')
    for x in r['single'].values():
        metric(x)
    jan = r['january']
    answers = {}
    f = earlier['cases']['full']['values']
    # Recover the January slopes without publishing any price or stock levels.
    # In this sample each original covariance lies strictly above its upper bound.
    slopes = {}
    for key in MARKS:
        z = f[key]
        a,b = jan['single'][key]
        require(z['observed']>z['upper'] and a<b and a*b>0.,'One-sided January correction')
        contact = min((a,b),key=abs)
        h = (z['upper']-z['observed'])/contact
        same(interval(z['observed'],h,z),[a,b])
        slopes[key] = h
        for point in r['single'][key]['nearest']:
            if point['level']==JAN:
                same(point['delta'],contact)
    for key,mark in [('close',MARKS[1]),('settle',MARKS[2]),('both',None)]:
        table = r['paired'][key]
        require(table.keys()==set(STEPS),'Predeclared steps')
        counts = [metric(table[s]) for s in STEPS]
        require(counts==sorted(counts,reverse=True),'Nested unknown sets')
        answers[key] = counts
        for s in STEPS:
            item = table[s]
            if not mark:
                require(jan[key][s]==overlap(jan['close'][s],jan['settle'][s])
                        and item['unknown']<=min(r['paired'][k][s]['unknown'] for k in ('close','settle')),
                        'Joint sensitivity shares only the error')
            for v in item['nearest']:
                if v['level']==JAN:
                    seg = jan[key][s]
                    require(seg and max(seg[0],min(0.,seg[1]))==v['delta'],'Nearest January boundary')
        if mark:
            segment = jan[key]
            z = segment['contrast']
            check_limit(z)
            a,b = z['unit']
            same(hypot(a,b),1.)
            norm = hypot(slopes['spot'],slopes[mark])
            same([a,b],[-slopes[mark]/norm,slopes['spot']/norm])
            same(a*f['spot']['observed']+b*f[mark]['observed'],z['observed'])
            diff = interval(f[mark]['observed']-f['spot']['observed'],
                            slopes[mark]-slopes['spot'],r['common_minus_spot'])
            same(overlap(segment['marginal'],diff),segment['spread'])
            test = z['lower']<=z['observed']<=z['upper']
            require(segment['marginal']==overlap(jan['single']['spot'],jan['single'][mark])
                    and overlap(segment['marginal'],segment['spread'])==segment['spread']
                    and segment['orthogonal']==(segment['spread'] if test else []),
                    'January projection comparison')
    return answers


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda path:Path(path).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Both private archives required for publication')
    if args.lab:
        a,b = [compute(args.lab,edition) for edition in ('A','B')]
        require(a==b,'Both editions agree over all signed corrections and contrasts')
    else:
        a = read(PUBLIC)
    print(verify(a))
    if args.publish:
        basis.seal(PUBLIC,a)
