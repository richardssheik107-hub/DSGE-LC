"""#472. Seven loss inequalities in the two remaining movable-endpoint regions of #469."""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import live_dual_custody as dual
from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints, private_directory,
                     read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_coverage_direction_20261225.json'
require(digest(DOC,True)=='1cb2456d4412cf61abc74f4e884a349dff808bc7f21734528646ed79e1fc3da5',
        'Prespecified clocks, interval, criteria and scope')
P = read(DOC)
OUT = VERIFY/DOC.name
FULL = VERIFY/'lc_evidence_live_joint_inventory_20261225.json'
FILES = list(dict.fromkeys([*dual.FILES,dual.OUT,FULL,DOC,Path(__file__).resolve(),
                             ROOT/'tests/test_lc_live_joint_inventory.py',
                             ROOT/'tests/test_lc_live_coverage_direction.py']))
K = 256
END = 29
EPS = P['margin']
FLOORS = P['scale_floors']
TABLES = {'directions.csv':2*END,'grid.csv':4*(END+1),'intervals.csv':4*END}
same = dual.equal


def pin():
    require(digest(dual.OUT,True)==P['inputs']['live_dual_custody'] and
            digest(FULL,True)==P['inputs']['live_joint_inventory'],'Previous decisions')
    ref = dual.validate(read(dual.OUT))
    for group in P['groups']:
        earlier = ref['cases']['all'][group]['cases']['movable']
        require(earlier['tail']==END and earlier['seven']==[0,0] and earlier['witnesses']==END,
                'Only old pair witnesses, not new seven-target results')
    return ref


def inputs(study,version):
    ref = pin()
    names,r,pred,moves,_ = dual.cr.mb.data(study,version)
    home = study/'实据校核_20261225'
    def part(root,receipt,file):
        return rows(home/(root+version)/file,receipt['local_sha256'][file])
    raw = part('双约货权',ref,'change.csv')
    layers = part('两约联合',read(dual.j.OUT),'response.csv')
    history = part('双约货权',ref,'screen.csv')
    previous = [item for item in history if item['witness']]
    require(len(previous)==2*END and all(item['scope']=='all' and item['clock']=='movable'
            and item['method'] in P['groups'] and float(item['common'])<=EPS and float(item['steel_full'])<=EPS
            for item in previous),'Retain all prior failures of the specific seven-way check')
    index = {(s['method'],s['name'],int(s['index'])):s for s in raw}
    require(len(index)==len(raw)==42*(K+1),'Complete customer series')
    q = {(s['method'],s['name'],s['month']):s for s in layers
         if s['quote']=='spot_close' and s['leg']=='same'}
    assert_names = [(tag,n) for tag in dual.j.NEW for n in names]
    values = np.array([[[float(q[tag,n,t][k]) for k in ['quantity','stock','basis']]
                            for t in dual.cr.mb.stock.T[:12]] for tag,n in assert_names])
    curves = np.array([[[float(index[tag,n,i]['m'+str(t)]) for t in range(12)]
                        for tag,n in assert_names] for i in [*range(END+1),K]])
    same(values[:14],pred)
    same(values[:,:,1],curves[-1])
    curvature = read(dual.cr.OUT)['max_error']*8*dual.cr.N**2
    require(curvature>0. and dual.cr.N*2==K,'Original uniform curvature')
    return r,moves,values,curves[:-1],curvature/(8*K*K)


def frontiers(v,u,r,moves):
    """Relax strict basis improvement to a closed halfspace, still common to all dates."""
    basis = (v[:,:,2]@r[6])/(r[6]@r[6])
    require(np.min(abs(basis))>EPS and basis.max()>0.,'Separated original signs')
    edge = dual.cone.vertices(basis)
    inv = edge@u
    y = edge@v[:,:,0]
    exposure = inv@moves
    top = inv@r[3]+np.maximum(exposure,0.).sum(2)
    # Store actual endpoint assignments for the subsequent constructive search.
    corners = (exposure[np.arange(len(top)),top.argmax(1)]>0.).astype(float)
    return inv,y,top,corners


def bounds(a,b,y,left,right,error,budget,den):
    """For each cell enclose twice the coverage direction at both limiting scales.

    The linear upper bound uses a common month-end within each vertex, possibly
    different choices between vertices. This relaxes the shared-observation test.
    """
    worst = np.maximum(abs(a),abs(b)).sum(1)+abs(y).sum(1)
    raw = 2.*error*budget
    bilinear = abs(a-b)@abs(a-b).T/4.
    safety = raw+error*(worst[:,None]+worst[None,:])+len(a[0])*error**2+bilinear
    def endpoint(inv,line):
        first = line[:,None]+line[None,:]
        cross = inv@y.T
        return first,first+cross+cross.T-inv@inv.T
    a0,a1 = endpoint(a,left)
    b0,b1 = endpoint(b,right)
    zero = np.maximum(a0,b0)+raw
    unit = np.maximum(a1,b1)+safety
    return [float(max(unit.max(),((1.-x)*zero+x*unit).max())/den) for x in FLOORS]


def allocations(r,moves,x,v,u,method):
    actual = r.copy()
    actual[[1,3]] += moves@x
    y,physical,basis = v.transpose(2,0,1)
    steel = physical if method=='steel_full' else u
    d = np.stack([steel,u,steel,u,y,y,basis])
    return actual,d


def criteria(r,actual,d,w,alpha):
    """The same H and the same observations on both sides of the comparison."""
    require(w.min()>=0. and abs(w.sum()-1.)<1.e-12 and 0.<alpha<=1.,'Common positive update')
    add = alpha*(w@d)
    residual = actual.copy()
    residual[[2,3]] += add[4]
    diff = np.square(residual).sum(1)-np.square(residual-add).sum(1)
    den = np.maximum(np.square(r).sum(1),np.square(actual).sum(1))
    require(den.min()>0.,'Positive error scales')
    # Passing the larger denominator with positive gain passes both normalizations.
    return diff/den,residual,add,den


def witness(r,moves,x,v,u,method):
    """The LP only proposes a constant direction; acceptance uses original SSEs."""
    actual,d = allocations(r,moves,x,v,u,method)
    scores = np.einsum('kt,kjt->kj',actual,d)/np.square(r).sum(1)[:,None]
    n = scores.shape[1]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*threads.*')
        fit = linprog(np.r_[np.zeros(n),-1.],A_ub=np.column_stack([-scores,np.ones(len(scores))]),
                      b_ub=np.zeros(len(scores)),A_eq=[np.r_[np.ones(n),0.]],b_eq=[1.],
                      bounds=[(0.,None)]*n+[(None,None)],method='highs-ds',
                      options=dict(threads=1,primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
    if not fit.success or fit.x[:-1].max()<=0.:
        return None
    w = np.maximum(fit.x[:-1],0.)
    w /= w.sum()
    for k in range(27):
        alpha = 2.**(-k)
        gain = criteria(r,actual,d,w,alpha)[0]
        if min(gain)>EPS:
            return dict(weights=w.tolist(),endpoint=x.tolist(),alpha=alpha,gains=gain.tolist())
    return None


def guarantee(r,moves,v,a,b,method,trial,error):
    """One witness throughout a cell. Convexity bounds the new residual norm."""
    w = np.asarray(trial['weights'])
    alpha = trial['alpha']
    x = np.asarray(trial['endpoint'])
    require(np.array_equal(x,x*x),'Genuine common endpoint assignment')
    endpoints = []
    for inv in (a,b):
        actual,d = allocations(r,moves,x,v,inv,method)
        gain,baseline,delta,den = criteria(r,actual,d,w,alpha)
        endpoints.append(baseline-delta)
    # Only inventory increments vary within the cell; the other three forecasts
    # and all evaluation baselines are independent of the customer fraction.
    radius = alpha*error*np.sqrt(a.shape[1])
    uncertainty = radius*np.array([method=='common',True,method=='common',True,False,False,False])
    worst = np.linalg.norm(endpoints,axis=2).max(0)+uncertainty
    return (np.square(baseline).sum(1)-worst**2)/den



def interval_status(infeasible,passing):
    require(not np.any(infeasible&passing),'No contradictory cell')
    n = len(infeasible)
    leading = int(np.flatnonzero(~passing)[0]) if not passing.all() else n
    tail = int(np.flatnonzero(~infeasible)[-1]+1) if not infeasible.all() else 0
    return dict(feasible=int(passing.sum()),excluded=int(infeasible.sum()),
                open=int((~infeasible&~passing).sum()),leading=leading,tail=tail)


def compute(study,version):
    r,moves,values,curves,error = inputs(study,version)
    budget = (np.abs(r[3])+np.abs(moves).sum(1)).sum()
    directions,grid,intervals = [],[],[]
    panels = {}
    shared = None
    for group,size in zip(P['groups'],[14,42],strict=True):
        v,u = values[:size],curves[:,:size]
        inv,y,top,corners = frontiers(v,u,r,moves)
        ceilings = []
        for i in range(END):
            upper = bounds(inv[i],inv[i+1],y,top[i],top[i+1],error,budget,r[3]@r[3])
            directions.append(dict(group=group,cell=i,upper=json.dumps(upper)))
            ceilings.append(upper)
        reject = np.asarray(ceilings)<-EPS
        require((np.diff(np.asarray(ceilings),axis=1)<=1.e-10).all(),'Nested scale ranges')
        cases = {}
        for method in P['mapping']:
            examples = []
            for j in range(END+1):
                ex = witness(r,moves,corners[j],v,u[j],method)
                grid.append(dict(group=group,method=method,index=j,proof=json.dumps(ex) if ex else ''))
                examples.append(ex)
            # Also check whether a single example can cover all successful cells
            # in both groups and both survey mappings, without reweighting.
            if group=='kernel' and method=='steel_full':
                shared = next((i for i in range(END,-1,-1) if examples[i] is not None),None)
                template = examples[shared] if shared is not None else None
            if shared is not None:
                common = dict(template,weights=template['weights']+[0.]*(size-14))
            valid = []
            repeated = []
            for j in range(END):
                passed = False
                lower = None
                source = None
                for node in [j+1,j]:
                    ex = examples[node]
                    if ex is None:
                        continue
                    lower = guarantee(r,moves,v,u[j],u[j+1],method,ex,error)
                    if lower.min()>EPS:
                        source = node
                        passed = True
                        break
                valid.append(passed)
                common_min = None
                if shared is not None:
                    common_min = float(guarantee(r,moves,v,u[j],u[j+1],method,common,error).min())
                    repeated.append(common_min>EPS)
                intervals.append(dict(group=group,method=method,cell=j,node=source if passed else '',
                                      lower=json.dumps(lower.tolist()) if passed else '',
                                      common_node=shared,common_min=common_min))
            stats = interval_status(reject[:,0],np.asarray(valid))
            stats['shared_leading'] = next((i for i,vv in enumerate(repeated) if not vv),len(repeated))
            qualified = [t for t in examples if t is not None]
            for i,trial in enumerate(examples):
                if trial:
                    cells = list(range(max(i-1,0),min(END,i+1)))
                    require(not reject[cells][:,np.asarray(FLOORS)<=trial['alpha']].any(),'No rejected example')
            stats.update(grid=len(qualified),below_percent=sum(t['alpha']<.01 for t in qualified))
            cases[method] = stats
        panels[group] = dict(vertices=len(y),exclusions=reject.sum(0).tolist(),cases=cases)
    tables = dict(zip(TABLES,[directions,grid,intervals],strict=True))
    require({k:len(v) for k,v in tables.items()}==TABLES,'No missing cases')
    public = dict(sha256_lf=fingerprints(FILES),records=TABLES,panels=panels)
    return public,tables


def validate(c):
    pin()
    check_hashes(c,FILES)
    require(set(c)=={'sha256_lf','local_sha256','records','panels'} and c['records']==TABLES and
            set(c['local_sha256'])==set(TABLES) and list(c['panels'])==P['groups'] and
            all(len(x)==64 and set(x)<=set('0123456789abcdef') for x in c['local_sha256'].values()),
            'Aggregate release only')
    old = read(dual.OUT)
    for name,v in c['panels'].items():
        counts = v['exclusions']
        require(set(v)=={'vertices','exclusions','cases'} and
                v['vertices']==old['cases']['all'][name]['vertices'] and
                len(counts)==len(FLOORS) and sorted(counts)==counts and
                all(type(k) is int and 0<=k<=END for k in counts) and
                list(v['cases'])==P['mapping'],'Original basis face and scale tests')
        for case in v['cases'].values():
            require(set(case)=={'feasible','excluded','open','leading','tail','grid','below_percent','shared_leading'} and
                    all(type(x) is int and x>=0 for x in case.values()) and
                    case['excluded']==counts[0] and case['excluded']+case['feasible']+case['open']==END and
                    case['shared_leading']<=case['leading']<=case['feasible']<=case['tail']<=END and
                    END-case['tail']<=case['excluded'] and case['below_percent']<=case['grid']<=END+1,
                    'All interval counts recorded')
    return c


def run(study,version,dest):
    require(not dest.resolve().is_relative_to(ROOT),'No private directions in repository')
    report,tables = compute(study,version)
    return validate(finish(private_directory(dest),report,tables))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    summary = run(args.study,args.version,args.dest)
    if args.public:
        write_json(OUT,summary)
    elif OUT.exists():
        require(summary==read(OUT),'Matches public comparison')
    print(args.version,summary['panels'])
