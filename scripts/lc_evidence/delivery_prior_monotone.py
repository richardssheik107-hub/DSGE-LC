"""#524. Fixed current anchor, common measurement maps for recovered prior stocks only."""
import argparse
from bisect import bisect_right
from fractions import Fraction as F
import json
from math import inf, isfinite
from pathlib import Path

from . import delivery_quantity_check as check
from .record import ROOT, check_hashes, digest, fingerprints, private_directory, read, require, rows, write_json

DOC = ROOT/'references/lc_evidence_delivery_prior_monotone_20261226.json'
P = read(DOC)
EPS, STATE = P['tolerance'], P['state_tolerance']
CUSTODY = ('full','flexible')
survey, old = check.survey, check.old


def merge(parts):
    result = []
    for l,h in sorted(parts):
        if result and l<=result[-1][1]:
            result[-1] = (result[-1][0],max(h,result[-1][1]))
        else:
            result.append((l,h))
    return result


def scales(inputs,boxes):
    """Exact intersection of monthly unions. Zero input alone cannot hit a positive box."""
    shared = [(0,inf)]
    for i,parts in inputs.items():
        a,b = boxes[i]
        allowed = merge((a/h,b/l if l else inf) for l,h in parts if h>0)
        shared = merge((max(u,l),min(v,h)) for u,v in shared for l,h in allowed
                       if max(u,l)<=min(v,h))
    return shared


def choose(inputs,boxes):
    """Earliest feasible ranks on an exact grid. Output a monotone graph or None."""
    endpoints = sorted({v for union in inputs.values() for edge in union for v in edge})
    n = len(inputs)
    selected = {}
    for i in sorted(inputs,key=lambda k:boxes[k][0]):
        after = max((x for j,x in selected.items() if boxes[j][1]<boxes[i][0]),default=None)
        for l,h in inputs[i]:
            if after is None or l>after:
                selected[i] = l
                break
            if h>after:
                # At most n selected ranks per open gap. Every endpoint is on this grid.
                k = bisect_right(endpoints,after)
                selected[i] = after+(endpoints[k]-endpoints[k-1])/(n+1)
                require(selected[i]<=h,'Strict successor inside closed component')
                break
        else:
            return None
    graph = {}
    for i,x in selected.items():
        y = max(boxes[j][0] for j,z in selected.items() if z<=x)
        require(boxes[i][0]<=y<=boxes[i][1],'Nondecreasing witness in observation box')
        graph[i] = [float(x),float(y)]
    return graph


def as_numbers(parts):
    return [[float(l),float(h) if h!=inf else None] for l,h in parts]


def evaluate(support,observations,pad=0.):
    """Test actual unions and their most permissive monthly interval hulls."""
    require(support and support.keys()==observations.keys() and 0<=pad<=EPS,'Matched month sets')
    pad = F(pad)
    inputs,boxes = {},{}
    for i,union in support.items():
        a,b = map(F,observations[i])
        require(a>pad and a<=b and union,'Positive observed ratio and covered support')
        boxes[i] = (a-pad,b+pad)
        require(all(0<=l<=h and h>0 for l,h in union),'Ordered physical ranges')
        inputs[i] = merge((max(F(0),F(l)-pad),F(h)+pad) for l,h in union)
    low = {i:parts[0][0] for i,parts in inputs.items()}
    high = {i:parts[-1][1] for i,parts in inputs.items()}
    hull = {i:[(low[i],high[i])] for i in inputs}
    lower = max(boxes[i][0]/high[i] for i in inputs)
    upper = min((boxes[i][1]/low[i] for i in inputs if low[i]),default=inf)
    scale = scales(inputs,boxes)
    reversals = [dict(higher_observation=i,lower_observation=j,
                      input_gap=float(low[j]-high[i]),observed_gap=float(a-b))
                 for i,(a,_) in boxes.items() for j,(_,b) in boxes.items()
                 if a>b and high[i]<=low[j]]
    graph = choose(inputs,boxes)
    require((choose(hull,boxes) is None)==bool(reversals)
            and scales(hull,boxes)==([(lower,upper)] if lower<=upper else [])
            and (graph is None or not reversals) and (not scale or graph is not None),
            'Hull theorem and nested map classes')
    return dict(scale=bool(scale),scale_set=as_numbers(scale),hull_scale=lower<=upper,
                hull_lower=float(lower),hull_upper=None if upper==inf else float(upper),
                monotone=graph is not None,witness=graph,hull_monotone=not reversals,
                reversals=reversals,pairs=len(reversals),
                strict_pairs=sum(p['input_gap']>0 for p in reversals))


def diagnose(support,observations):
    intact = [k for k in support if support[k] and observations.get(k) is not None]
    missing = [k for k in support if k not in intact]
    out = dict(months=len(intact),missing=missing)
    if not intact:
        return dict(out,status='missing')
    data = {k:support[k] for k in intact}
    y = {k:observations[k] for k in intact}
    native,wide = evaluate(data,y),evaluate(data,y,EPS)
    labels = {}
    for k in ('scale','hull_scale','monotone','hull_monotone'):
        require(not native[k] or wide[k],'Expanding inputs cannot eliminate a witness')
        labels[k] = 'compatible' if native[k] else 'uncertain' if wide[k] else 'separated'
    return dict(out,status='subset' if missing else 'covered',native=native,wide=wide,tests=labels)


def custody(Q,e,nu,J,L):
    require(all(map(isfinite,(Q,e,nu,J,L))) and Q>0 and 0<e<1 and 0<nu<=1 and J>=0 and L>0,
            'Positive production, due quantities and survival')
    upper = (J+e*L/nu)/Q
    return dict(full=[upper,upper],flexible=[J/Q,upper])


def boxes(month,row):
    """Rebuild the anchored survey interval from reported values, not archived distances."""
    anchor = row['anchor']
    require(survey.month_offset(month,-1)==row['previous_month'],'Adjacent historical observation')
    previous = [survey.Measure(**row['observed'][k]) if k in row['observed'] else None
                for k in survey.COORDS]
    geom = survey.ratio_boxes(survey.Measure(**anchor['stock']),survey.Measure(**anchor['output']),
                              previous,anchor['cover'])
    require(all(row[k]==v for k,v in geom.items()),'Unchanged survey geometry and opening anchor')
    return {v:geom['anchored_intervals'][v].get('previous_stock') for v in survey.VARIANTS}


def technology(t,cover):
    # Only the four coordinates 14:18 are revised by the predecessor closure.
    require(check.cv.c.SUB==slice(14,18),'Fixed production state under both designs')
    x = check.cv.a.b.inherited(t,cover,0.)
    Q,e,nu = float(x[4]),float(t.m.e),float(t.m.p.inventory_survival)
    require(abs(Q-t.m.c0.q)<=STATE and abs((x[18]+e*x[19]/nu)/Q-cover)<=STATE,
            'Original neutral production and current full-custody anchor')
    return Q,e,nu


def paths(family):
    return list(dict.fromkeys([*check.files(family),Path(check.__file__).resolve(),DOC,Path(__file__).resolve()]))


def load(source,base,family,version):
    """Read only the signed #513 survey and ledgers and the #504 leg of their bindings."""
    qdir = check.private(source/('quantity'+version))
    rdir = check.private(source/('resources'+version))
    q,r,b = qdir/'audit.json',rdir/'audit.json',rdir/'binding.json'
    quota,resource,binding = map(read,(q,r,b))
    files = check.checkpoint.paths(family)
    check_hashes(quota,check.files(family))
    check_hashes(resource,[*check.resources.FILES,*files])
    check_hashes(binding,files)
    pinned = dict(binding=digest(b),audit=digest(r))
    require((binding['task'],binding['version'],binding['family'],binding['audit'])==
            ('resources',version,family,pinned['audit']) and quota['binding']['resources']==pinned
            and resource['antecedent_sha256']==quota['binding']['budgets']['audit']
            and resource['inputs']==[f.resolve().relative_to(ROOT).as_posix() for f in files],
            'Original signed resources bound to this quantity replay')
    def table(folder,receipt,name,task):
        require((receipt['id'],receipt['source'],receipt['version'])==(task,family,version)
                and set(receipt['local_sha256'])=={name},'Certified family, version and table')
        data = rows(folder/name,receipt['local_sha256'][name])
        require(tuple(map(check.row_key,data))==old.KEYS,'All signed rows in original order')
        return data
    qt = table(qdir,quota,'quantity.csv',513)
    rt = table(rdir,resource,'resources.csv',504)
    observed,snapshot = check.survey_input(base)
    require(snapshot==quota['survey'],'Same signed survey snapshot')
    return (qt,rt,observed),dict(quantity=digest(q),resources=pinned,survey=snapshot['sha256'])


def replay(study,version,records):
    qt,rt,observed = records
    survey_boxes = {i:boxes(i,observed[i]) for i in old.MONTHS}
    recovered = {i:[] for i in old.MONTHS}
    unavailable = []
    design,t = None,None
    for q,r in zip(qt,rt,strict=True):
        ix,mode,i = check.row_key(q)
        case = dict(ix=ix,mode=mode,month=i)
        require(q['outcome']==r['outcome'] and q['outcome']!='audit_error','Matched source disposition')
        if q['outcome']!='complete':
            require(not q['evidence'] and not r['evidence'],'No fabricated missing candidates')
            unavailable.append(dict(**case,reason=q['outcome']))
            continue
        if design!=(ix,mode):
            design = ix,mode
            t = check.cv.a.s.system(study,ix,mode,version)
        Q,e,nu = technology(t,observed[i]['anchor']['cover'])
        y,z = json.loads(q['evidence']),json.loads(r['evidence'])
        check.resources.verify(z)
        ready = {k for k,v in z['branches'].items() if {'prior_stock','due'}<=v.keys()}
        if len(ready)!=len(check.resources.BRANCHES):
            unavailable.append(dict(**case,reason='partial_recovery',available=sorted(ready)))
        require(set(y)==set(survey.VARIANTS),'Original stock variants')
        for j,d in y.items():
            c = d['check']
            require(c['anchor_verified'] and c['adjacent'] and c['resource_status']==z['status']
                    and set(d['standalone_stock']['branches'])==
                    (ready if survey_boxes[i][j] is not None else set()),'All recovered stocks')
        for name in sorted(ready):
            v = z['branches'][name]
            J,L = v['prior_stock'],v['due']
            options = custody(Q,e,nu,J,L)
            for j,d in y.items():
                if survey_boxes[i][j] is None:
                    continue
                saved = d['standalone_stock']['branches'][name]
                status,gap = check.quantity.match(options['full'][0],survey_boxes[i][j])
                require(saved['stock_only_status']==d['check']['branches'][name]['stock_only_status']==status
                        and saved['resource_status']==v['status']
                        and abs(saved['model_stock_ratio']-options['full'][0])<=STATE
                        and abs(saved['stock_distance']-gap)<=STATE,'Original per-branch #513 test')
            recovered[i].append(dict(**case,branch=name,resource_status=v['status'],Q=Q,e=e,nu=nu,
                                     J=J,L=L,reserved=e*L/nu,**options))
    tests = {}
    for j in survey.VARIANTS:
        y = {i:d[j] for i,d in survey_boxes.items()}
        tests[j] = {k:diagnose({i:[r[k] for r in group] for i,group in recovered.items()},y)
                    for k in CUSTODY}
    return dict(cases=len(qt),branches=sum(map(len,recovered.values())),unavailable=unavailable,
                all_recovered=not unavailable,observations=survey_boxes,candidates=recovered,tests=tests)


def run(study,base,source,dest,family):
    stamp = fingerprints(paths(family))
    receipts = {}
    for v in 'AB':
        records,receipts[v] = load(source,base,family,v)
        result = replay(study,v,records)
        if v=='A':
            first,original = result,records
        else:
            require(records==original and first==result,'Independent A/B ledgers and tests agree')
    require(stamp==fingerprints(paths(family)) and
            all(receipts[v]==load(source,base,family,v)[1] for v in 'AB'),'Unchanged inputs')
    data = dict(id=P['id'],source=family,sha256_lf=stamp,receipts=receipts,replicas_match=True,
                population='recovered_candidates_only',**first)
    folder = private_directory(check.private(dest))
    write_json(folder/'audit.json',data)
    require(read(folder/'audit.json')==data,'Private replay readback')
    return data


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('study','base','source','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--family',choices=(489,495),type=int,required=True)
    data = run(**vars(cli.parse_args()))
    print('Replayed private A/B ledgers',data['source'],data['cases'],data['branches'])
