"""#591. Audit the full five-transition worker tree using #574's original equations."""
from copy import copy
from pathlib import Path

import numpy as np

from . import delivery_worker_verify as old
from .record import ROOT, require

REG = ROOT/'references/lc_evidence_delivery_worker_fifth_verify_20261226.json'
FILES = list(dict.fromkeys([*old.FILES,REG,Path(__file__).resolve()]))
signed,arrival = old.informed.signed,old.arrival
H = 5
BRANCHES = 16*(8**H-1)//7
require(signed.H==H==old.H+1 and BRANCHES==74896,'Original five-transition support')


def _layout(x,v):
    require(len(x)==len(v)==H+1 and all(isinstance(a,np.ndarray) for layer in (x,v) for a in layer),
            'Six full state and control arrays')
    signed._layout(x,v)


def _replay(t,x,v,cover,k,ratio,delta):
    """Reconstruct the signed openings independently of the stored controls' origin."""
    old.informed._index(k,range(1,16,2))
    _layout(x,v)
    history = old.memory._history(t,delta)
    for sign in (int(k),int(k)-1):
        context = copy(t)
        context.s = old.memory.root(t,cover,sign,ratio,history)
        rebuilt = arrival.b.states(context,v)
        _layout(rebuilt,v)
        for j,(saved,layer) in enumerate(zip(x,rebuilt,strict=True)):
            if sign==k:
                arrival.rr.close(saved,layer,arrival.b.K['state'])
            else:
                difference = np.zeros_like(layer)
                difference[:,3] = 2.*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                arrival.rr.close(saved-layer,difference,arrival.b.K['state'])
        yield context,rebuilt,sign,history


def _block(t,j,a,b,children,choices):
    """The last dynamic node prices all 16 terminal states before the stored leaf check."""
    require(0<=j<=H and len(a)==len(b)>0,'Nonempty block in the signed tree')
    z,errors,low,*_ = old.controls(t,a,b)
    plan_error = 0.
    if j==H:
        require(children is choices is None,'Only terminal controls at level five')
        checks,gap = old.leaf(t,a,b,z)
    else:
        require(len(children)==len(choices)==8*len(a),'Eight child pairs per parent')
        plan_error = old.peak(children[:,17].reshape(len(a),8)-z['planned'][:,None])
        old.combine(errors,dict(transition=plan_error,shock=signed._innovation_error(t.m,a,children)))
        checks,room,gap = old.parent(t,a,z,children,choices,j+1==H)
        old.combine(low,room,True)
    old.combine(errors,checks)
    return j,old._counts(t.m,a,z,gap,j==H),errors,low,plan_error


def _blocks(t,x,v):
    for j,(states,controls) in enumerate(zip(x,v,strict=True)):
        width = 768 if j==H else 80
        for start in range(0,len(states),width):
            stop = min(start+width,len(states))
            block = slice(8*start,8*stop)
            children,choices = (None,None) if j==H else (x[j+1][block],v[j+1][block])
            yield _block(t,j,states[start:stop],controls[start:stop],children,choices)


def _report(sign,initial,margins,blocks):
    """Count stored nodes once, including any worker violations. Preserve every gate."""
    require([(r['month'],r['n']) for r in margins]==[(j,8**j) for j in range(H+1)],
            'Unchanged D, fee and stock screen on every level')
    margins = [dict(r) for r in margins]
    maximum,minimum = dict(initial=initial),{}
    branches,plan_error = 0,0.
    for j,counts,errors,low,plan in blocks:
        kind = 'absorption' if j==H else 'multiplier'
        require(0<=j<=H and counts['worker_kind']==kind and counts['worker_nodes']>0,
                'Dynamic price multipliers and terminal log gaps')
        old.combine(maximum,errors)
        old.combine(minimum,low,True)
        plan_error = max(plan_error,plan)
        if j<H:
            branches += 16*counts['worker_nodes']
        row = margins[j]
        for key,value in counts.items():
            if key=='worker_kind':
                row[key] = kind
            elif key.startswith(('worker_max','worker_min')):
                row[key] = (min if key.startswith('worker_min') else max)(row.get(key,value),value)
            else:
                row[key] = row.get(key,0)+value
    require(branches==BRANCHES and all(r.get('worker_nodes')==r['n'] for r in margins),
            'Five full conditional supports and exactly one worker pair per stored node')
    scan = dict(failed={k:w for k,w in maximum.items() if not w<=old.ck.threshold(k)},
                bad={k:w for k,w in minimum.items() if not w>0.},minimum=min(minimum.values()),
                raw=maximum['raw'],scaled=maximum['scaled'],initial=initial,branches=branches,
                plan_inherited=plan_error,worker_dynamic_error=maximum['worker_dynamic_error'],
                worker_leaf_error=maximum['worker_leaf_error'],
                worker_dynamic_binding=sum(r['worker_binding'] for r in margins[:-1]),
                worker_leaf_binding=margins[-1]['worker_binding'])
    limit = max(maximum[key] for key in ('raw','scaled','leaf_raw','leaf_scaled'))
    passed = arrival.s.d.accepted(scan,limit) and all(
        not any(r[key] for key in ('nonpositive','over','worker_over','worker_old_over',
                                   'worker_negative')) for r in margins)
    return dict(sign=sign,scan=scan,limit=limit,passed=bool(passed),margins=margins)


def verify(t,X,V,cover,k,ratio,delta):
    """Return the #574 report for each opening collateral sign at the longer horizon."""
    reports = []
    for context,x,sign,history in _replay(t,X,V,cover,k,ratio,delta):
        initial = old._opening(context,x[0][0],cover,sign,ratio,history)
        margins = arrival.s.d.margins(context,x,V)
        reports.append(_report(sign,initial,margins,_blocks(context,x,V)))
    return reports
