"""#534. Dated quantity comparisons for separately certified one-root #532 trees."""
from fractions import Fraction as F
import math
from pathlib import Path

import numpy as np

from . import delivery_previous_survey as survey
from .record import ROOT, check_hashes, digest, read, require


DOC = ROOT/'references/lc_evidence_delivery_history_measure_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*survey.FILES,DOC,Path(__file__).resolve()]))
EPS,STATE,DEPTH = P['tolerance'],P['state_tolerance'],P['depth']
VARIANTS,COORDS = survey.VARIANTS,survey.COORDS
CUSTODY = ('full','client','flexible')
DENOMS = ('ratio','level')
SURVEY = '历史上月调查_513AB/previous_survey.json'


def observations(study,base,version):
    """Verify the original #513 survey in the specified edition; no solution archive needed."""
    path = (base/SURVEY).resolve()
    require(version in ('A','B') and not path.is_relative_to(ROOT) and
            not study.resolve().is_relative_to(ROOT),'Private authenticated survey edition')
    stamp = digest(path)
    original = read(path)
    check_hashes(original,survey.FILES)
    groups,receipts = survey.verify_book(study,base)
    data,hashes = survey.read_survey(study,version)
    rows = survey.observations(groups,data)
    require(original['id']==513 and original['depth']==survey.DEPTH
            and original['sources']==receipts and original['input_sha256'][version]==hashes
            and original['months']==rows and len(rows)==26 and digest(path)==stamp,
            'Identical calendar, sources, publication screens and ratio boxes')
    return {k:dict(v,month=k,cover=v['anchor']['cover']) for k,v in rows.items()}


def geometry(row):
    """Restore the numerator boxes with the #513 denominator cut at H[m]/Y[m]."""
    anchor = row['anchor']
    require(survey.month_offset(row['month'],-1)==row['previous_month']
            and row['cover']==anchor['cover'] and set(row['observed']).isdisjoint(row['missing'])
            and set(row['observed'])|set(row['missing'])==set(COORDS),'Adjacent signed survey month')
    old = [survey.Measure(**row['observed'][k]) if k in row['observed'] else None for k in COORDS]
    raw = survey.ratio_boxes(survey.Measure(**anchor['stock']),survey.Measure(**anchor['output']),
                             old,row['cover'])
    require(all(row[k]==v for k,v in raw.items()),'Unaltered common-denominator geometry')
    out = {}
    for variant in VARIANTS:
        d = raw['anchor_denominator'][variant]
        numerators = {}
        for j,s in enumerate(old):
            if s is None:
                continue
            w = (.5 if variant==VARIANTS[-1] else 0.) if j==0 else (0. if variant==VARIANTS[0] else s.half)
            a,b = s.value-w,s.value+w
            require(raw['anchored_intervals'][variant][COORDS[j]]==[a/d[1],b/d[0]],
                    'Same marginal ranges as #513')
            numerators[COORDS[j]] = [a,b]
        out[variant] = (d,numerators)
    return out


def common(denominator,numerators,model,keys,current=None):
    """A single displayed Y[m] must give a feasible value on every included ratio."""
    if any(k not in numerators for k in keys):
        return 'missing'
    def hits(tolerance):
        t = F(tolerance)
        low,high = map(F,denominator)
        if current is not None and abs(F(current)-1)>t:
            return False
        for k in keys:
            a,b = map(F,numerators[k])
            lo,hi = map(F,model[k])
            require(0<a<=b and 0<=lo<=hi and hi>0,'Positive observed quantity and model support')
            low = max(low,a/(hi+t))
            if lo>t:
                high = min(high,b/(lo-t))
        return low<=high
    return 'compatible' if hits(STATE) else 'ambiguous' if hits(EPS) else 'contradicted'


def compare(d,nums,stock,output,plan,current):
    model = dict(previous_stock=stock,previous_output=(output,output),plan=(plan,plan))
    result = dict(stock_range=list(stock))
    for name,k in zip(('stock','output','plan'),COORDS,strict=True):
        result[name+'_status'] = common(d,nums,model,[k])
        gap = None
        if k in nums:
            l,h = model[k]
            a,b = nums[k]
            gap = max(0.,a/d[1]-h,l-b/d[0])
        result[name+'_gap'] = gap
    result['quantity_status'] = common(d,nums,model,COORDS[:2])
    result['joint_status'] = common(d,nums,model,COORDS)
    result['with_current_status'] = common(d,nums,model,COORDS,current)
    return result


def close(a,b,tol=STATE):
    left,right = np.asarray(a),np.asarray(b)
    require(left.shape==right.shape and np.max(abs(left-right))<=tol,'Dated physical ledger identity')


def quantities(t,x,v):
    """Verify the dated measurement inputs. Tree certification is a separate prerequisite."""
    require(len(x)==len(v)==DEPTH+1 and
            all(a.shape==(8**j,width) and np.isrealobj(a) and np.isfinite(a).all()
                for group,width in ((x,27),(v,32)) for j,a in enumerate(group)),
            'Full compressed d5 tree with a single root')
    m = t.m
    old = x[0][0]
    close(np.delete(old,18),np.delete(t.center,18))
    old_q,plan,J,L = map(float,old[[4,17,18,19]])
    q0,e,tau,nu = map(float,(m.c0.q,m.e,m.tau,m.p.inventory_survival))
    require(J>=0 and min(old_q,plan,L,q0)>0 and 0<e<1 and 0<tau<1 and 0<nu<=1,
            'Positive inherited quantities and production technology')
    z = t.allocation(x[0],v[0])
    q,I,free,due,delivery = (float(z[k][0]) for k in ('q','physical','inv','due_next','physical_delivery'))
    protected = e*L/nu
    require(min(q,I,due,delivery)>0 and free>=-EPS,'Positive current output and custody')
    close(q,m.positive_anchor[0]*math.exp(float(v[0][0,0])))
    close(z['due'][0],L)
    close(z['client'][0],tau*e*due/nu)
    close(z['earmarked'][0],(1.-tau)*e*due/nu)
    close(I,free+e*due/nu)
    close(delivery,z['ds'][0]+L,EPS)
    close(I,nu*(J+protected)+q-delivery,EPS)
    for k,want in ((4,q),(17,z['planned'][0]),(18,free),(19,due)):
        close(x[1][:,k],np.full(8,want))
    return dict(q=q,q0=q0,physical=I,previous_output=old_q,plan=plan,free=J,
                reserved=protected,client=tau*protected,previous_stock=J+protected)


def assess(t,x,v,observation,denom='ratio'):
    """Separate the achieved end-stock anchor from independently measured history."""
    require(denom in DENOMS,'Known denominator rule')
    geometry_by_variant = geometry(observation)
    z = quantities(t,x,v)
    q,q0,I = z['q'],z['q0'],z['physical']
    D = q if denom=='ratio' else q0
    cover = float(observation['cover'])
    anchor_error = I/D-cover
    require(abs(anchor_error)<=EPS,'Signed end-stock anchor for this denominator')
    full = z['previous_stock']/D
    owned = (z['free']+z['reserved']-z['client'])/D
    free = z['free']/D
    model = dict(previous_stock=full,owned_stock=owned,free_stock=free,
                 previous_output=z['previous_output']/D,plan=z['plan']/D)
    lower = dict(full=full,client=owned,flexible=free)
    variants = {}
    for key,(d,nums) in geometry_by_variant.items():
        variants[key] = {name:compare(d,nums,(lower[name],full),model['previous_output'],
                                      model['plan'],q/D) for name in CUSTODY}
    current = common((1.,1.),{},{},(),q/D)
    return dict(month=observation['month'],previous_month=observation['previous_month'],
                denom=denom,denominator=D,q=q,q0=q0,q_over_q0=q/q0,q_deviation=q/q0-1.,
                current_output_status=current,cover=cover,anchor_error=anchor_error,
                actual_cover=I/q,actual_cover_error=I/q-cover,model=model,levels=z,
                missing=observation['missing'],variants=variants)
