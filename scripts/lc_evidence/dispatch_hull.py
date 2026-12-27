"""#617. How far is one observation from combinations of the same physical branches?"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from . import dispatch_distance as lp, dispatch_split as split
from . import dispatch_opening_review as opening
from .record import ROOT, read, require, write_json, digest, check_hashes, fingerprints

src = split.src
solver = src.solver
REG = ROOT/'references/lc_evidence_dispatch_hull_20261227.json'
FILES = list(dict.fromkeys([*split.FILES,*opening.FILES,REG,Path(lp.__file__).resolve(),Path(__file__).resolve()]))
SPEC = read(REG)
GROUPS = SPEC['groups']
LIMITS = dict(near=1.e-8, band=.01)


def fit(x,y):
    """Keep independent increments, the log basis level and one row per branch."""
    require(x.ndim==2 and x.shape[1]==4 and y.shape==(4,) and
            np.isfinite(x).all() and np.isfinite(y).all(),'Finite log vectors')
    inside = np.maximum(np.maximum(x.min(0)-y,y-x.max(0)),0.)
    signature = hashlib.sha256(np.vstack((x,y)).astype('<f8',copy=False).tobytes()).hexdigest()
    row = dict(marginal=inside.tolist(),single=float(np.min(np.max(abs(x-y),axis=1))),dist={},
               branch_target_hash=signature,certificates={})
    for label,axes in GROUPS.items():
        result = lp.distance(x[:,axes],y[axes])
        low,high = float(result['lower']),float(result['upper'])
        require(0<=low<=high and high+1.e-10>=max(inside[axes]) and
                low<=row['single']+1.e-10,'Outer distances and branch check')
        row['dist'][label] = [low,high]
        weights = np.asarray(result['weights'],float)
        vector = np.asarray(result['direction'],float)
        require(weights.shape==(len(x),) and weights.min()>=0 and weights.sum()>0 and
                np.sum(abs(vector))<=1+1.e-12,'Separating or reproducing witnesses')
        residual = x[:,axes]-y[axes]
        require(np.max(abs(weights@residual))/weights.sum()<=high+1.e-12 and
                max(0.,float(-np.max(residual@vector)))>=low-1.e-12,'Replay retained witnesses')
        row['certificates'][label] = dict(weight=[[i,float(a)] for i,a in enumerate(weights) if a],
                                           direction=vector.tolist())
    for k in GROUPS:
        require(row['dist'][k][0]<=row['dist']['all'][1]+1.e-10,'Nested bound')
    return row


def nested(x,y):
    require(x.shape in ((64,4),(512,4)), 'Consecutive eight-way reductions by parent')
    free = fit(x,y)
    fixed = fit(x.reshape(-1,8,4).mean(1),y)
    for k in GROUPS:
        require(free['dist'][k][0]<=fixed['dist'][k][1]+1.e-11,'Parent restriction nests in free weights')
    return dict(free=free,parent=fixed)


def counts(rows,limit):
    n = len(rows)
    band = np.asarray([r['marginal'] for r in rows])<=limit
    singles = int(sum(r['single']<=limit for r in rows))
    independent = int(band.all(1).sum())
    support = {}
    for k,axes in GROUPS.items():
        lo,hi = np.asarray([r['dist'][k] for r in rows]).T
        marginal = band[:,axes].all(1)
        support[k] = [int((hi<=limit).sum()),int((lo>limit).sum()),int(((lo<=limit)&(hi>limit)).sum())]
        require(sum(support[k])==n and support[k][0]<=int(marginal.sum()) and
                singles<=support[k][0]+support[k][2], 'Distance ordering under a common threshold')
    return dict(n=n,each=band.sum(0).tolist(),all_marginal=independent,single=singles,
                joint=support,additional_exclusions=sum(bool(f) and r['dist']['all'][0]>limit
                                                        for f,r in zip(band.all(1),rows,strict=True)))


def rebuild(root,t,d,k,key,reference,signed,arm):
    if arm=='identity':
        return reference[:2],reference[2]
    guard = arm in src.seller.PLAN['arms']
    base = root/('runs611' if guard else 'runs607')/arm/signed['rule']/f'lane{k%4}'/d/f'pair{k}'
    sha = digest(base/'audit.json')
    require(sha==signed[arm][d,k],'Reference must match the registered receipt')
    if guard:
        origin = src.seller.PLAN['arms'][arm][0]
        parent,source = rebuild(root,t,d,k,key,reference,signed,origin)
        row,output = src.seller.replay(t,base,arm,key,*parent,source,False)
    else:
        row,output = solver.replay(t,base,arm,key,reference[2],False)
    require(row['passed'] and output is not None,'No imputed controls')
    return output,sha


def selected(root,rule,edition,arms,base):
    t,inputs,origin = solver.prepare(base,rule,edition)
    reference = read(base/'载荷核查572'/rule/edition/'audit.json')
    check_hashes(reference,src.old.FILES)
    panel = src.old.score.seq.market.panel(base.parent,edition)
    require(reference['lanes']==origin and src.old.projection(reference)==read(src.old.PUBLIC)['groups'][rule]
            and src.market.observation_data(panel)==reference['scored']['market'],'Signed market and #571')
    records,_,seals = split.load_records(root,rule,arms)
    eligible = [k for k,r in records.items() if r['summary']['months']==22]
    signed = {'rule':rule}
    for arm in eligible:
        guard = arm in src.seller.PLAN['arms']
        fun,location = (src.guarded_lane,'runs611') if guard else (src.receipts.lane,'runs607')
        signed[arm] = {}
        for i in range(4):
            signed[arm].update(fun(root/location,arm,rule,i,origin))
        require(len(signed[arm])==176,'Full authenticated roster')
    require('both_half' not in eligible or 'both' in eligible,'Unchanged predecessor')
    targets = {q:dict(zip(src.DATES,src.market.observed(panel,src.DATES,q),strict=True))
               for q in src.market.SCOPES}
    baseline = src.signed(reference['scored'],'571')
    seals['origin'] = origin
    seals['candidates'] = {arm:[signed[arm][d,k] for d in src.DATES for k in range(8)]
                            for arm in eligible}
    return t,inputs,signed,targets,baseline,records,seals


def compute(root,base,rule,edition,arms):
    args = selected(root,rule,edition,arms,base)
    t,inputs,signed,targets,baseline,records,seals = args
    early = src.timing.private_flags(base.parent)
    require(sum(early.values())==6,'Same conservative timing')
    details,slack,summary = {},{},{}
    for arm in ['identity',*arms]:
        if arm!='identity' and arm not in signed:
            summary[arm]=None
            continue
        factory = src.seller.guard if arm in src.seller.PLAN['arms'] else src.model
        by_scope = details[arm] = {q:{} for q in targets}
        minima = []
        for d in src.DATES:
            pieces = []
            for k in range(8):
                key,*parent = inputs(d,k)
                (x,v),_ = rebuild(root,t,d,k,key,parent,signed,arm)
                with factory.installed(t,arm):
                    initial = parent[0][0][0]
                    require(initial.shape==(27,), 'One root vector, prior to opening adjustment')
                    np.testing.assert_allclose(x[0][0],src.model.opening(t.m,initial),
                                               atol=1.e-11,rtol=0.)
                    pieces.append(src.path(t,x,v,key['layer'])[0][0])
                    minima.append(min(float(np.min(t.m.positive_anchor[18]*np.exp(a[:,18])/t.m.pref))
                                      for a in v[:-1]))
            x = np.concatenate(pieces)
            require(x.shape==(8**(1+key['layer']),4),'All equally weighted representative branches')
            prior = baseline[d] if arm=='identity' else records[arm]['means'][d]
            np.testing.assert_allclose(x.mean(0),prior,atol=1.e-11,rtol=0.)
            for scope,y in targets.items():
                by_scope[scope][d] = nested(x,y[d])
        slack[arm]=min(minima)
        require(np.isfinite(slack[arm]) and slack[arm]>0.,'Shadow price coordinate')
        summary[arm] = {scope:{label:{window:{mode:counts([rows[d][mode] for d in dates],limit)
                        for mode in ('free','parent')}
                        for window,dates in [('full',src.DATES),('early',[d for d in src.DATES if early[d]])]}
                        for label,limit in LIMITS.items()} for scope,rows in by_scope.items()}
        print('checked',rule,edition,arm,flush=True)
    return dict(id=617,rule=rule,seals=seals,details=details,min_shadow_slack=slack,summary=summary)


def run(root,base,rule,out,pilot=False):
    require(all(not out.resolve().is_relative_to(p.resolve()) for p in (ROOT,base,root/'runs607',
            root/'runs611')),'Separate private destination')
    groups = ['pickup','flex','both'] if pilot else list(src.ARMS)
    frozen = fingerprints(FILES)
    excluded = {}
    if not pilot:
        closure = opening.combined(root,rule)
        if closure['rejected_months']:
            groups.remove(opening.ARM)
            excluded[opening.ARM]=dict(reason='incompatible_opening',
                                       months=closure['rejected_months'],attempts=176)
    a,b = [compute(root,base,rule,v,groups) for v in 'AB']
    require(a==b and frozen==fingerprints(FILES),'Identical branch results and registration')
    packet = dict(a,pilot=pilot,excluded=excluded,sha256_lf=frozen)
    if not out.exists():
        write_json(out,packet)
    require(read(out)==packet,'No silent replacement')
    print('complete',rule,pilot,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for label in ('root','base','out'):
        cli.add_argument('--'+label,required=True,type=Path)
    cli.add_argument('--rule',choices=solver.PLAN['rules'],required=True)
    cli.add_argument('--pilot',action='store_true')
    run(**vars(cli.parse_args()))
