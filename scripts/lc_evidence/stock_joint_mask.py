"""Fixed inventory ownership and base stock on the frozen policy calendar.

Read complete archives, never re-solve a policy or change a production choice.
Each survey is compared to both correlations using three-route output.
"""
import argparse
from pathlib import Path

import numpy as np

from . import policy_calendar as pc,stock_joint_mask_geometry as geo
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_stock_joint_mask_20261223.json'
FILES = [*pc.FILES,Path(geo.__file__).resolve(),Path(__file__).resolve()]
SOURCES = ['common_last','monthly']
BATCH = ['matched','second']
WINDOWS = list(pc.PLAN['dates'])
COORD = [(b,w,k) for b in BATCH for w in WINDOWS for k in ['ps','qs_route']]
SUBSETS = {u+'_'+v:[(u in (b,'both') and v in (w,'both')) for b,w,_ in COORD]
           for u in BATCH+['both'] for v in WINDOWS+['both']}
LABELS = SOURCES+['same_mask']
RULES = ['no_bottom','any_bottom']
PLAN = dict(cases=pc.PLAN['cases'],dates=pc.PLAN['dates'],seeds=pc.PLAN['groups'],
            signals=['_'.join(x) for x in COORD],targets=LABELS,subsets=SUBSETS,
            rules=RULES,precision=geo.PRECISION,guard=geo.GUARD,finite=geo.FINITE,
            anchors=['free','seller','physical'],range_order=['lower','min_witness','max_witness','upper'],
            joint_order=['lower','upper','locked_weight','bottom'],
            scope='One time-invariant reporting definition per comparison. '
                  'Physical units S = I + locked_weight * (earmarked + client) + bottom. '
                  'Weight in [0,1], bottom >= 0, fixed across the selected paths and dates. '
                  'Matched and second in the same objective use the maximum, not pooled paths. '
                  'A common mask across surveys is an additional sensitivity. '
                  'Source-specific masks can differ, policies cannot. '
                  'Exploratory finite-history discrepancies, not estimates or tests.')


def calendar(group,folder=None):
    path = pc.OUT[group] if folder is None else folder/group/'audit.json'
    require(path.is_file(),f'Missing policy calendar for {group}')
    ref = pc.validate(read(path))
    require(ref['group']==group and len(ref['cases'])==len(PLAN['cases'][group]),'Incomplete calendar')
    if folder is not None:
        for key,sha in ref['local_sha256'].items():
            require(digest(path.parent/key)==sha,'Changed calendar export')
    return ref,digest(path,True)


def objective(market):
    data = np.array([[market[w][name][k] for _,w,k in COORD] for name in SOURCES])
    target = np.vstack([data,data.mean(0)])
    pad = np.zeros_like(target)
    pad[-1] = .5*abs(data[0]-data[1])
    return geo.Objectives(target,list(SUBSETS.values()),pad)


def archive(group,key,root,ref):
    src,base = [root/k for k in pc.FOLDER[group]]
    folder = base/key
    original = pc.sc.mr.ma.original(key) if group=='m' else key
    file = src/original/'order6.npz'
    require(digest(folder/'audit.json')==ref['archive'] and digest(file)==ref['policy'] and
            digest(file.with_suffix('.json'))==ref['metadata'],'Wrong archive or policy')
    mod = pc.MODULE[group].driver()
    rec,data = mod.archive(folder)
    require(rec['name']==key and rec['accepted']==ref['accepted'] and
            rec['policy']==ref['policy'] and rec['local_sha256']==ref['local'],'Frozen identity')
    if not rec['accepted']:
        return [],{}
    m = pc.instance(group,key)
    require(0<m.tau<1 and m.e>0 and m.loss>0,'Locked inventory specification')
    panels = []
    peak = 0.
    for batch,tape in mod.tapes():
        if batch=='impact':
            continue
        sample = sorted(data[batch],key=lambda x:(x['path'],x['t']))
        require([(r['path'],r['t']) for r in sample]==list(np.ndindex(tape.shape)) and
                tape.shape==(mod.PLAN[batch],69),'Dates or paths')
        def level(k):
            return np.array([row[k] for row in sample]).reshape(tape.shape)
        free,own,client = map(level,['inv','earmarked','client'])
        p,q = level('spot'),level('q')
        total = level('physical')
        locked = own+client
        due = level('due_next')
        c = level('c')
        require(all(a.min()>0 for a in (p,q,free,own,client,total,due,c)),'Nonpositive stocks or flows')
        # Check the actual split. A mask that counts each class separately
        # gives lambda=(1-tau)*w_own+tau*w_client, attainable for every lambda.
        for err in (total-free-locked,client-m.tau*locked,own-(1-m.tau)*locked,
                    locked-m.e*due/m.loss,due[:,1:]-(1-m.late)*c[:,1:]-m.late*c[:,:-1],
                    q-sum(level('q_'+k) for k in pc.sc.pa.pd.LABELS)):
            peak = max(peak,float(abs(err).max()))
        require(peak<1.e-12,'Stock ownership, cohorts or route quantities')
        for lo,hi in PLAN['dates'].values():
            panels.append(tuple(z[:,lo-1:hi] for z in [p,q,free,locked]))
    return panels,dict(ownership=float(m.tau),peak=peak)


def reference(ref):
    return np.array([ref['batches'][b]['results']['periods'][w]['nonlinear']['cor']
                     ['qs' if k=='qs_route' else k] for b,w,k in COORD])


def probes(model,obj,result):
    """Direct grid in original units. Diagnostic only, not the continuum proof."""
    peak = 0.
    for a in [1.,.73,.27,.011,geo.FINITE]:
        for r in np.linspace(0.,1.,9):
            direct = model.direct(*model.physical(r,a))
            peak = max(peak,float(abs(model.point(r,a)-direct).max()))
            actual = obj.evaluate(direct)
            for rule,search in result.items():
                if rule=='any_bottom' or a==1.:
                    require(min(actual-search['lower'])>=-geo.GUARD,'Grid violated a lower bound')
    require(peak<1.e-10,'Mask parameterization')
    return peak


def ranges(result,n):
    low,high = result['lower'][-2*n:].reshape(2,n)
    lo,hi = result['upper'][-2*n:].reshape(2,n)
    return np.column_stack([low,lo,-hi,-high])


def objective_label(obj,k):
    if k<obj.njoint:
        survey,scope = divmod(k,len(SUBSETS))
        return LABELS[survey]+'_'+list(SUBSETS)[scope]
    sign,which = divmod(k-obj.njoint,obj.k)
    return ('negative_' if sign else 'positive_')+PLAN['signals'][which]


def program(model,obj,owner):
    profiles = np.array([model.direct(lam,0.) for lam in (0.,1.-owner,1.)])
    calc = {name:geo.solve(model,obj,offset=name=='any_bottom') for name in RULES}
    check = probes(model,obj,calc)
    result = dict(anchors=profiles.tolist(),probe=check,regimes={})
    trace = []
    for rule,y in calc.items():
        take = slice(obj.njoint)
        pairs = np.column_stack([y['lower'][take],y['upper'][take],y['witness'][take]])
        joint = pairs.reshape(len(LABELS),len(SUBSETS),4)
        result['regimes'][rule] = dict(boxes=y['boxes'],depth=y['depth'],norm_floor=y['norm_floor'],
                                        ranges=ranges(y,obj.k).tolist(),joint=joint.tolist())
        for k,(lam,base) in enumerate(y['witness']):
            label = objective_label(obj,k)
            val = model.direct(lam,base)
            trace.append(dict(rule=rule,objective=label,lower=y['lower'][k],upper=y['upper'][k],
                              weight=lam,bottom=base,**dict(zip(PLAN['signals'],val,strict=True))))
    return result,trace


def check_result(v,ref,obj):
    require(v['accepted']==ref['accepted'] and v['policy']==ref['policy'] and
            v['archive']==ref['archive'],'Case identity')
    if not v['accepted']:
        require(list(v)==['accepted','policy','archive'],'Failed gate must not be scored')
        return
    require(0<v['ownership']<1 and 0<=v['peak']<1.e-12 and 0<=v['probe']<1.e-10 and
            list(v['regimes'])==RULES,'Checks')
    anchors = np.asarray(v['anchors'])
    require(anchors.shape==(3,obj.k) and abs(anchors).max()<=1.+1.e-12,'Reference stocks')
    close(float(abs(anchors[2]-reference(ref)).max()),0.,1.e-11)
    values = np.min([obj.evaluate(z) for z in anchors],axis=0)
    previous = None
    for rule in RULES:
        y = v['regimes'][rule]
        require(1<=y['boxes']<=geo.LIMIT and y['boxes']%2==1 and 0<=y['depth']<=70 and
                1.e-12<y['norm_floor']<np.inf,'Unresolved search')
        joint = np.array(y['joint'])
        span = np.array(y['ranges'])
        require(joint.shape==(len(LABELS),len(SUBSETS),4) and span.shape==(obj.k,4) and
                np.isfinite(joint).all() and np.isfinite(span).all(),'Missing comparisons')
        low,high,weight,base = joint.transpose(2,0,1)
        require(low.min()>=0. and high.max()<=2.+1.e-12 and 0<=weight.min()<=weight.max()<=1. and
                base.min()>=0. and (rule=='any_bottom' or base.max()==0.),'Nonphysical witness')
        left,left_in,right_in,right = span.T
        require(np.all(left_in<=right_in+geo.GUARD) and abs(span).max()<=1.+geo.GUARD,'Range')
        lb = np.r_[low.ravel(),left,-right]
        ub = np.r_[high.ravel(),left_in,-right_in]
        require(min(ub-lb)>=-geo.GUARD and max(ub-lb)<=geo.PRECISION and
                max(lb-values)<geo.GUARD,'Precision or anchors')
        if previous is not None:
            require(max(lb-previous)<geo.GUARD,'Larger family')
        previous = ub
        # Marginal projections cannot exclude more than the joint problem.
        marginal = np.maximum.reduce([left-obj.target,0.*obj.target,obj.target-right])+obj.pad
        require(max(obj.select(marginal,obj.masks)-high.ravel())<=geo.GUARD,'Single coordinates')
        for i,subset in enumerate(obj.masks):
            covered = (obj.masks<=subset).all(1)
            require(np.all(high[:,i,None]+geo.GUARD>=low[:,covered]) and
                    high[-1,i]+geo.GUARD>=max(low[:-1,i]),'Joint mask inclusion')


def validate_group(v,ref,sha):
    check_hashes(v,FILES)
    group = v['group']
    require(v['plan']==PLAN and v['calendar']==sha and group==ref['group'] and
            list(v['cases'])==PLAN['cases'][group],'Calendar or cases')
    obj = objective(ref['market'])
    for key,x in v['cases'].items():
        check_result(x,ref['cases'][key],obj)
    return v


def run(group,root,folder,out):
    ref,sha = calendar(group,folder)
    private_directory(out)
    obj = objective(ref['market'])
    v = dict(plan=PLAN,group=group,calendar=sha,sha256_lf=fingerprints(FILES),cases={})
    trace = []
    for key,source in ref['cases'].items():
        panels,checks = archive(group,key,root,source)
        case = dict(accepted=source['accepted'],policy=source['policy'],archive=source['archive'])
        if source['accepted']:
            model = geo.Geometry(panels)
            scores,detail = program(model,obj,checks['ownership'])
            case.update(**checks,**scores)
            trace.extend(dict(group=group,key=key,**r) for r in detail)
        check_result(case,source,obj)
        v['cases'][key] = case
        print(group,key,case['accepted'],flush=True)
    tables = {'witness.csv':trace} if trace else {}
    return finish(out,validate_group(v,ref,sha),tables)


def marginal_gap(span,obj):
    left,left_in,right_in,right = np.asarray(span).T
    def bound(lo,hi):
        d = np.maximum.reduce([lo-obj.target,0.*obj.target,obj.target-hi])+obj.pad
        return obj.select(d,obj.masks).reshape(len(LABELS),-1)
    return bound(left,right),bound(left_in,right_in)


def comparisons(group,key,case,obj):
    """One row per criterion. Separate masks remain tied to the same policy."""
    if not case['accepted']:
        return
    anchors = np.stack([obj.evaluate(np.asarray(c))[:obj.njoint].reshape(len(LABELS),-1)
                        for c in case['anchors']])
    for rule,r in case['regimes'].items():
        joint = np.array(r['joint'])
        left,right = marginal_gap(r['ranges'],obj)
        for i,source in enumerate([*LABELS,'separate']):
            for j,k in enumerate(SUBSETS):
                selection = [i] if source!='separate' else [0,1]
                cut = joint[selection,j]
                gap = cut[:,:2].max(axis=0)
                a = int(selection[0])
                b = int(selection[-1])
                f,s,p = anchors[:,selection,j].max(1)
                yield dict(group=group,key=key,rule=rule,source=source,scope=k,
                           lower=gap[0],upper=gap[1],
                           marginal_lower=max(left[selection,j]),marginal_upper=max(right[selection,j]),
                           free=f,seller=s,physical=p,weight=joint[a,j,2],bottom=joint[a,j,3],
                           weight_other=joint[b,j,2],bottom_other=joint[b,j,3])


def check_trace(log,group,records,obj):
    keys = [k for k,v in records.items() if v['accepted']]
    count = obj.njoint+2*obj.k
    require(len(log)==len(keys)*len(RULES)*count,'Missing witnesses')
    cursor = 0
    for key in keys:
        for rule,z in records[key]['regimes'].items():
            joint = np.array(z['joint']).reshape(-1,4)
            left,lo,hi,right = np.array(z['ranges']).T
            target = np.vstack([joint[:,:2],np.column_stack([left,lo]),np.column_stack([-right,-hi])])
            for i in range(count):
                row = log[cursor]
                cursor += 1
                require(row['group']==group and row['key']==key and row['rule']==rule and
                        row['objective']==objective_label(obj,i),'Witness identity')
                point = np.array([float(row[k]) for k in PLAN['signals']])
                require(abs(point).max()<=1.+1.e-10,'Witness statistic')
                cost = obj.evaluate(point)[i]
                close(cost,target[i,1],1.e-11)
                close(float(row['upper']),target[i,1],1.e-11)
                close(float(row['lower']),target[i,0],1.e-11)
                lam,base = float(row['weight']),float(row['bottom'])
                require(0<=lam<=1 and 0<=base<np.inf and (rule!='no_bottom' or base==0.),'Witness')
                if i<obj.njoint:
                    require(lam==joint[i,2] and base==joint[i,3],'Changed mask')


def validate(v,folder=None):
    check_hashes(v,FILES)
    groups = list(PLAN['cases'])
    require(v['plan']==PLAN and list(v['groups'])==groups and v['market']==pc.truth(),'Public scope')
    for group,rec in v['groups'].items():
        ref,sha = calendar(group,folder)
        item = dict(plan=PLAN,group=group,sha256_lf=v['sha256_lf'],**rec)
        validate_group(item,ref,sha)
    cases = [case for value in v['groups'].values() for case in value['cases'].values()]
    require(len(cases)==66 and v['accepted']==sum(item['accepted'] for item in cases),'Full universe')
    return v


def all_comparisons(v):
    """Expand a validated complete record into comparison rows without local histories."""
    obj = objective(v['market'])
    for group,value in v['groups'].items():
        for key,item in value['cases'].items():
            yield from comparisons(group,key,item,obj)


def collect(source,folder,out):
    missing = [key for key in PLAN['cases'] if not (source/key/'audit.json').is_file()]
    require(not missing,'Missing ownership groups '+','.join(missing))
    v = dict(plan=PLAN,market=pc.truth(),sha256_lf=fingerprints(FILES),groups={},accepted=0)
    obj = objective(v['market'])
    # All five calendar groups and archives are mandatory. A failed policy
    # remains in the tally and never contributes a partial trajectory.
    for group in PLAN['cases']:
        ref,sha = calendar(group,folder)
        root = source/group
        record = validate_group(read(root/'audit.json'),ref,sha)
        cases = record['cases']
        k = 'witness.csv'
        trace = rows(root/k,record['local_sha256'][k]) if k in record['local_sha256'] else []
        check_trace(trace,group,cases,obj)
        v['groups'][group] = dict(calendar=sha,cases=cases,local_sha256=record['local_sha256'])
        v['accepted'] += sum(item['accepted'] for item in cases.values())
    validate(v,folder)
    result = list(all_comparisons(v))
    require(len(result)==v['accepted']*len(RULES)*(len(LABELS)+1)*len(SUBSETS),'Joint counts')
    private_directory(out)
    return finish(out,v,{'comparisons.csv':result} if result else {})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--group',choices=PLAN['cases'])
    mode.add_argument('--collect',type=Path)
    for arg in ['root','calendar','out']:
        cli.add_argument('--'+arg,type=Path)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    if a.group:
        require(a.root is not None and a.out is not None and not a.publish,'Group arguments')
        run(a.group,a.root,a.calendar,a.out)
    elif a.collect:
        require(a.root is None and a.out is not None,'Collection arguments')
        full = collect(a.collect,a.calendar,a.out)
        if a.publish:
            write_json(OUT,validate(full))
        print(full['accepted'],'accepted of 66')
    else:
        require(not any([a.publish,a.root,a.calendar,a.out]),'Validation arguments')
        validate(read(OUT))
