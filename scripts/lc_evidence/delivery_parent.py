"""#490. Joint parent and child support of accepted delivery trees."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import delivery_market as m
from .record import ROOT, digest, fingerprints, finish, mapped, private_directory, read, require, rows

b, tail, rep = m.b, m.e, m.rep
DOC = ROOT/'references/lc_evidence_delivery_parent_20261226.json'
P = read(DOC)
FILES = [*m.FILES,DOC,Path(__file__).resolve()]
EPS = 1.e-8
COORDS = ('parent_stock','parent_plan','child_output','child_stock_change')
TESTS = dict(parent_stock=(0,),parent_plan=(1,),parent_pair=(0,1),child_pair=(2,3),joint=(0,1,2,3))
VARIANTS = ('point','client_and_production_rounding','plus_stock_display_tolerance')
CUSTODY = tuple(product((0.,1.),repeat=2))
OUTCOMES = 8


def ratios(raw):
    stock, prior, plan, actual, closing = np.moveaxis(np.asarray(raw,dtype=float),-1,0)
    require(np.isfinite(raw).all() and np.min([stock, prior, plan, actual, closing])>0.,
            'Positive observed quantities')
    return np.stack((stock/prior,plan/prior,actual/prior,(closing-stock)/prior),axis=-1)


def observed_vertices(levels, width):
    width = np.asarray(width,dtype=float)
    require(np.isfinite(width).all() and width.min()>=0.,'Nonnegative display half-steps')
    # All four numerators are affine and have the same strictly positive denominator.
    corners = np.unique(np.array(list(product(*zip(levels-width,levels+width,strict=True)))),axis=0)
    return ratios(corners)


def observed(study,version):
    market = mapped(rows(study/'真实校准_20261225'/('市场'+version)/'monthly.csv',
                         read(b.level.PIN['emp_market'])['local_sha256']['monthly.csv']),'month')
    plans = mapped(rows(study/'实据校核_20261225'/('排产'+version)/'issues.csv',
                        read(b.level.PIN['live_plan'])['local_sha256']['issues.csv']),'target')
    production,inventory,_ = tail.sources(study,version)
    result = {}
    for d in b.DATES+tail.DATES:
        prev = m.PRIOR[d]
        if d in b.DATES:
            q,p,a = [float(plans[d][k]) for k in ('prior','planned','reported')]
            require(plans[d]['forecast']==plans[prev]['release'] and
                    plans[d]['plan_source']==plans[prev]['report_source'] and
                    q==float(plans[prev]['reported']),'Same announced previous production')
            half = [0.,*[float(plans[d][k]) for k in ('prior_half','plan_half','actual_half')],0.]
            i,j = [float(market[t]['mysteel']) for t in (prev,d)]
            for t,quantity,stock in ((prev,q,i),(d,a,j)):
                if t in production:
                    m.same(quantity,float(production[t]['调研产量吨']))
                if t in inventory:
                    m.same(stock,float(inventory[t]['数量吨']))
            stock_half = [.5,0.,0.,0.,.5]
        else:
            q,p = [float(production[prev][k]) for k in ('调研产量吨','下月计划吨')]
            a = float(production[d]['调研产量吨'])
            require(production[prev]['下月']==d,'Same extension announcement')
            i,j = [float(inventory[t]['数量吨']) for t in (prev,d)]
            half = stock_half = np.zeros(5)
        raw = np.array([i,q,p,a,j])
        result[d] = dict(zip(VARIANTS,
                             [ratios(raw[None]),observed_vertices(raw,half),
                              observed_vertices(raw,np.asarray(half)+stock_half)],strict=True))
    return result


def model(table):
    def field(k):
        return np.array([float(row[k]) for row in table])

    require(len(table)>0 and len(table)%OUTCOMES==0,'Complete eight-child parent blocks')
    q,plan,old,new,actual = [field(k) for k in ('p_q','p_planned','p_physical','c_physical','c_q')]
    client_old,client_new = [field(k) for k in ('p_client','c_client')]
    for x in (q,plan,old,client_old):
        z = x.reshape(-1,OUTCOMES)
        require(np.array_equal(z,np.repeat(z[:,:1],OUTCOMES,axis=1))
                and np.isfinite(z).all(),'Same parent repeated for all eight children')
    require(np.min([q,plan,old,new,actual])>0. and np.min([client_old,client_new])>=0. and
            np.isfinite([q,plan,old,new,actual,client_old,client_new]).all() and
            np.min([old-client_old,new-client_new])>=-EPS,'Physical custody support')
    for label,total,client in (('p',old,client_old),('c',new,client_new)):
        m.same(total,field(label+'_inv')+field(label+'_earmarked')+client,EPS)
    n = len(table)//OUTCOMES
    require([(int(r['parent']),int(r['branch'])) for r in table]
            ==list(product(range(n),range(OUTCOMES))),
            'One copy of every conditional child')
    own_old,own_new = old-client_old,new-client_new
    planned,produced = plan/q,actual/q
    full = np.column_stack([old/q,planned,produced,(new-old)/q])
    envelope = []
    for p,c in CUSTODY:
        opening = own_old+p*client_old
        closing = own_new+c*client_new
        envelope.append(np.column_stack([opening/q,planned,produced,(closing-opening)/q]))
    wide = np.vstack(envelope)
    m.same(envelope[-1],full,EPS)
    return full,wide,produced.reshape(-1,OUTCOMES)


def hull(values,targets):
    """Certify the minimum maximum-coordinate distance between two convex sets."""
    require(values.ndim==targets.ndim==2 and values.shape[1]==targets.shape[1]
            and len(values)>0 and len(targets)>0 and np.isfinite(values).all()
            and np.isfinite(targets).all(),'Finite conformable candidate sets')
    z,zi = np.unique(values,axis=0,return_index=True)
    y,yi = np.unique(targets,axis=0,return_index=True)
    k,h = len(z),len(y)
    axes = values.shape[1]
    center = y.mean(axis=0)
    z,y = z-center,y-center
    difference = np.column_stack([z.T,-y.T])
    inequality = np.column_stack([np.vstack([difference,-difference]),-np.ones(2*axes)])
    equality = np.array([np.r_[np.ones(k),np.zeros(h+1)],np.r_[np.zeros(k),np.ones(h),0.]])
    lp = linprog(np.r_[np.zeros(k+h),1.],A_ub=inequality,b_ub=np.zeros(2*axes),
                 A_eq=equality,b_eq=[1.,1.],method='highs',
                 options={'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
    require(lp.success and np.isfinite(lp.fun),'Joint feasibility LP')
    weights = lp.x[:k]
    other = lp.x[k:k+h]
    direction = lp.ineqlin.marginals[axes:]-lp.ineqlin.marginals[:axes]
    require(np.isfinite(lp.x).all() and np.isfinite(direction).all()
            and weights.max()>0. and other.max()>0.,'Finite primal and dual candidates')
    # Reconstruct feasible witnesses before checking their objective bounds.
    weights = np.maximum(0.,weights)
    weights /= weights.sum()
    other = np.maximum(0.,other)
    other /= other.sum()
    direction /= max(1.,np.abs(direction).sum())
    upper = float(np.max(np.abs(weights@z-other@y)))
    lower = max(0.,float((z@direction).min()-(y@direction).max()))
    require(lower<=upper+1.e-12 and upper-lower<=EPS and abs(lp.fun-upper)<=EPS
            and not lower<=EPS<upper,'Certified lower and upper bounds')
    return dict(lower=lower,upper=upper,direction=direction.tolist(),
                model_mix=[[int(i),float(w)] for i,w in zip(zi,weights,strict=True) if w>0.],
                observed_mix=[[int(i),float(w)] for i,w in zip(yi,other,strict=True) if w>0.])


def gap(lo,hi,target):
    return np.maximum(0.,np.maximum(lo-target.max(),target.min()-hi))


def planning(blocks,target):
    """Each parent has its own eight conditional children and probability mean."""
    x = np.vstack(blocks)
    mean = x.mean(axis=1)
    low,high = x.min(axis=1),x.max(axis=1)
    misses = dict(
        single_parent_physical=np.min(gap(mean,mean,target)),
        mixture_physical=gap(mean.min(),mean.max(),target),
        single_parent_posterior=np.min(gap(low,high,target)),
        mixture_posterior=gap(low.min(),high.max(),target),
    )
    require(misses['mixture_posterior']<=min(misses['single_parent_posterior'],
            misses['mixture_physical'])+EPS and
            misses['single_parent_posterior']<=misses['single_parent_physical']+EPS and
            misses['mixture_physical']<=misses['single_parent_physical']+EPS,
            'Nested physical and posterior planning supports')
    return {k:float(v) for k,v in misses.items()}


def verify_nesting(reports):
    for a,bound in zip(VARIANTS,VARIANTS[1:]):
        require(all(reports[bound][k]['upper']<=reports[a][k]['upper']+EPS for k in TESTS),
                'Relaxed observation and custody bounds')
    for entries in reports.values():
        require(entries['parent_pair']['lower']+EPS>=max(entries[k]['lower'] for k in COORDS[:2])
                and entries['joint']['lower']+EPS>=max(entries[k]['lower'] for k in ('parent_pair','child_pair')),
                'One joint witness restricts all subproblems')


def evaluation(dates,truth,groups,labels,ledger,planning_ledger):
    totals = {v:dict(tested=0,complete=0,outside={k:0 for k in TESTS},parent_union=0,
                     parent_joint_only=0,full_joint_only=0,complete_outside={k:0 for k in TESTS},
                     plan_outside={},support={}) for v in VARIANTS}
    for d in dates:
        tables = [data[d] for data in groups.values() if d in data]
        if not tables:
            continue
        full,wide,physical = zip(*tables,strict=True)
        model_points = np.vstack(full)
        model_wide = np.vstack(wide)
        complete = len(tables)==len(groups)
        key = dict(**labels,date=d,accepted_blocks=len(tables),expected_blocks=len(groups),
                   children=len(model_points),parents=len(model_points)//OUTCOMES,complete=complete)
        reports = {}
        for variant, targets in truth[d].items():
            source = model_points if variant=='point' else model_wide
            tests = {name:hull(source[:,cols],targets[:,cols]) for name,cols in TESTS.items()}
            reports[variant] = tests
            arithmetic = planning(physical,targets[:,1])
            planning_ledger.append(dict(**key,variant=variant,**arithmetic))
            result = totals[variant]
            result['tested'] += 1
            result['complete'] += int(complete)
            status = {name:r['lower']>EPS for name,r in tests.items()}
            result['parent_union'] += any(status[k] for k in COORDS[:2])
            result['parent_joint_only'] += status['parent_pair'] and not any(status[k] for k in COORDS[:2])
            result['full_joint_only'] += status['joint'] and not (status['parent_pair'] or status['child_pair'])
            for name,r in tests.items():
                result['outside'][name] += status[name]
                result['complete_outside'][name] += status[name] and complete
                ledger.append(dict(**key,variant=variant,test=name,model_vertices=len(source),
                                   observed_vertices=len(targets),excluded=status[name],lower=r['lower'],
                                   upper=r['upper'],direction=json.dumps(r['direction']),
                                   model_mix=json.dumps(r['model_mix']),observed_mix=json.dumps(r['observed_mix'])))
            for name,delta in arithmetic.items():
                result['plan_outside'][name] = result['plan_outside'].get(name,0)+int(delta>EPS)
            support = str(len(tables))
            result['support'][support] = result['support'].get(support,0)+1
        verify_nesting(reports)
    return totals


def build(study,base,version,dest,depths,first=None):
    require(depths and len(depths)==len(set(depths)) and set(depths)<=set(b.P['depths']),
            'Use registered depths')
    require(not dest.resolve().is_relative_to(ROOT),'Use a fresh output outside the repository')
    depths = [d for d in b.P['depths'] if d in depths]
    full = depths==b.P['depths']
    groups = list(rep.designs(depths))
    truth = observed(study,version)
    innovations = {} if first is None else read(first)
    require(innovations.keys()<=truth.keys() and (first is None or innovations),
            'First-innovation table keyed by score date')
    result = dict(id=P['id'],depths=depths,first_nonzero=None if first is None else digest(first),
                  sha256_lf=fingerprints([*FILES,*([b.OUT,tail.OUT] if full else [])]))
    ledger,plans = [],[]
    for section,suffix,dates in [('book','',b.DATES),('tail','后段',tail.DATES)]:
        dirs = base/('交付树'+suffix+'A'),base/('交付复核'+suffix+version)
        tables,checks = m.cases(study,version,section,dirs,groups,full)
        data = {key:{d:model(table) for d,table in samples.items()} for key,samples in tables.items()}
        windows = {d:[key for key in data if key.rsplit('_',2)[1]==f'd{d}'] for d in depths}
        result[section] = {}
        for window,names in [(str(d),keys) for d,keys in windows.items()]+([('both',list(data))] if full else []):
            result[section][window] = {}
            for pool in ('neutral','all_orders'):
                selected = {key:data[key] for key in names if pool=='all_orders' or key.endswith('_0')}
                result[section][window][pool] = evaluation(
                    dates,truth,selected,dict(section=section,depth=window,pool=pool),ledger,plans)
        if first is not None:
            cases = {d:model(innovations[d]) for d in dates if d in innovations}
            result[section]['first_nonzero'] = evaluation(
                dates,truth,{'registered':cases},dict(section=section,depth='supplied',pool='first_nonzero'),
                ledger,plans)
        result[section]['roots'] = checks
    return finish(private_directory(dest),result,{'bounds.csv':ledger,'means.csv':plans})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('study','base','dest'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--depths',type=int,nargs='+',default=b.P['depths'])
    cli.add_argument('--first',type=Path)
    report = build(**vars(cli.parse_args()))
    print('Parent tests complete. Depths',report['depths'],'| first innovation included',
          report['first_nonzero'] is not None,flush=True)
