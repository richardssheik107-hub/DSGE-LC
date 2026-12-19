"""Check E24 on the frozen zero stock policy and price-taking deviations at its quotes."""
import argparse
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from model.dsge.economy import budgets
from model.dsge.residuals import evaluate
from model.dsge.shocks import kernel
from model.dsge.state import Branch, next_state
from . import region_audit as au
from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, fingerprints,
                     finish, private_directory, read, require)

rp=au.rp
SCOPE=HERE/'carry_gap_scope.json'
PLAN=read(SCOPE)
OUT=VERIFY/'lc_evidence_carry_gap_20261219.json'
FILES=[*au.FILES,au.OUT,SCOPE,Path(__file__).resolve(),ROOT/'docs/06_equation_chain.md',
       *(ROOT/'model/dsge'/f'{k}.py' for k in ('economy','residuals','local_projection','state','shocks'))]
EPS=rp.PLAN['raw']
TOL=PLAN['identity_tolerance']
CASES=['+'.join(k for b,k in zip(mask,PLAN['frictions']) if b) or 'none'
       for mask in product([True,False],repeat=3)]


def parts(P,F,q,alpha,fee):
    """Split the common loss-discount interaction equally between the two terms."""
    return dict(storage=fee/P,loss=(1-alpha)*(1+q)*F/(2*P),
                funding=(1-q)*(1+alpha)*F/(2*P),spread=1-F/P)


def screen(P,F,q,alpha,fee,label):
    mask=label.split('+')
    return P+(fee if 'storage' in mask else 0)-(alpha if 'loss' in mask else 1)*(
        q if 'funding' in mask else 1)*F


def diagnostic(z,p):
    P,F,q,D,sdf=(z[k] for k in ('P','F','bond_price','inventory_gap','SDF_I'))
    fee,a=p.storage_linear,p.inventory_survival
    require(min(P.min(),F.min(),q.min(),sdf.min(),z['debt'].min())>0 and
            (z['I']==0).all() and (z['accepted']==1).all(),'Strictly feasible zero stock')
    # Original raw diagnostic D stored by residuals.evaluate on all 16 branches.
    mp=(P+fee-D)/a
    e22=mp-sdf*F
    e35=z[rp.E35[1]]
    no_friction=P-mp
    hedged=P+fee-a*q*F
    terms=parts(P,F,q,a,fee)
    diff=D-hedged
    errors=np.array([z['I']*D,np.minimum(D,0),sdf+e35-q,
                     diff-a*(e35*F-e22),sum(terms.values())-hedged/P])
    require(np.max(abs(errors))<TOL and np.all(abs(e22)<=z['raw_max']+TOL),
            'E22 identity, original E24 primal/dual/complementarity or E35')
    # A lower bound for P-E[M P_next] allowing both pricing equations to miss by EPS.
    conservative=P-q*F-EPS*(1+F)
    require((no_friction>=conservative-TOL).all(),'Pricing error allowance')
    critical=(P+fee)/(a*q)
    return dict(raw=D,gap=D/P,hedged=hedged/P,**terms,repricing=diff/P,
                pricing_difference=abs(diff),implied_e22=abs(e22),identity=abs(errors).max(axis=0),
                entry=critical/P-1,distance=(critical-F)/P,basis=F/P-1,rate=1/q-1,
                no_loss_value=mp-P,free_margin=no_friction/P,free_bound=conservative,
                qF_minus_P=q*F-P,critical_survival_without_fee=P/mp)


def summarize(a,p,label):
    z=au.table(a)
    v=diagnostic(z,p)
    require(len(a)==au.NAMES[label] and all(np.isfinite(r).all() for r in v.values()),
            'Invalid or missing rows')
    report={k:dict(min=float(x.min()),mean=float(x.mean()),max=float(x.max())) for k,x in v.items()}
    screens={}
    for key in CASES:
        d=screen(z['P'],z['F'],z['bond_price'],p.inventory_survival,p.storage_linear,key)
        screens[key]=dict(above=int((d>EPS).sum()),near=int((abs(d)<=EPS).sum()),
                          below=int((d<-EPS).sum()),minimum=float(d.min()),
                          min_relative=float((d/z['P']).min()))
    indices=[0,v['raw'].argmin(),v['gap'].argmin(),v['basis'].argmax(),
             v['no_loss_value'].argmax(),v['qF_minus_P'].argmax(),v['pricing_difference'].argmax()]
    return dict(n=len(a),statistics=report,frictions=screens),dict(zip(PLAN['probes'],indices,strict=True))


def utility_change(c,dc,gamma):
    """CRRA utility difference divided by marginal utility at c, without subtraction."""
    require(np.all(c>0) and np.all(c+dc>0),'Interior consumption')
    logdiff=np.log1p(dc/c)
    return c*(logdiff if gamma==1 else np.expm1((1-gamma)*logdiff)/(1-gamma))


def deviate(s,c,branches,p,d,hedged):
    """Individual budget test. No off-policy continuation at positive aggregate stocks."""
    alpha=p.inventory_survival
    P,F=c.spot,c.forward
    carry=P+p.storage_linear
    b=-alpha*F*d if hedged else 0.
    h=-alpha*d if hedged else 0.
    cons=-carry*d-.5*p.storage_quadratic*d*d-b/c.gross_rate
    alternative=replace(c,inventory=d,consumption=c.consumption.copy(),
                        next_bonds=c.next_bonds.copy(),positions=c.positions.copy())
    alternative.consumption[1]+=cons
    alternative.next_bonds[1]+=b
    alternative.positions[0]+=h
    require(alternative.next_bonds[1]>p.debt_floors[1] and d>0,'Private financing')
    error=abs(budgets(s,alternative,p)[1]-budgets(s,c,p)[1])
    advance=[]
    for branch in branches:
        ns,f=branch.state,branch.choice
        changes=alpha*d*f.spot+h*(f.spot-F)+b
        if hedged:
            require(abs(changes)<TOL*d,'Unhedged payoff')
        future=replace(f,consumption=f.consumption.copy())
        future.consumption[1]+=changes
        # The altered I-owner sells the entire surviving increment next period.
        # Other agents and clearing equations are not evaluated as a new equilibrium.
        altered=next_state(s,alternative,branch.innovation,p)
        error=max(error,abs(budgets(altered,future,p)[1]-budgets(ns,f,p)[1]))
        advance.append(changes)
    gamma=p.gamma[1]
    now=c.consumption[1]
    later=np.array([v.choice.consumption[1] for v in branches])
    gains=utility_change(later,np.array(advance),gamma)
    value=utility_change(now,cons,gamma)+p.beta*np.mean((now/later)**gamma*gains)
    return float(-value/d),float(error)


def probe(m,row):
    p=m.p
    z=au.table(row[None,:])
    s=m.unpack_state(row[-17:])
    c=m.choice(None,s)
    require(c.inventory==s.inventory_prev==c.debt_multipliers[1]==0,'Branch conditions')
    successors=[]
    for prob,eps in kernel(p):
        ns=next_state(s,c,eps,p)
        successors.append(Branch(prob,eps,ns,m.choice(None,ns)))
    require(len(successors)==16 and all(b.probability==1/16 for b in successors),'Support')
    r=evaluate(s,c,successors,p,EPS)
    require(r['passed'] and len(r['residuals'])==rp.PLAN['record_count'],'Raw branch replay')
    currency=np.array([b.choice.spot for b in successors])
    em=p.beta*(c.consumption[1]/np.array([b.choice.consumption[1] for b in successors]))**p.gamma[1]
    P,F,q=c.spot,c.forward,1/c.gross_rate
    a=p.inventory_survival
    direct=P+p.storage_linear-a*np.mean(currency*em)
    adj=r['residuals']['E22.futures_I']
    e35=r['residuals'][rp.E35[1]]
    hedged=P+p.storage_linear-a*q*F
    discrepancy=max(abs(direct-z['inventory_gap'][0]),abs(P-z['P'][0]),abs(F-z['F'][0]),
                    abs(q-z['bond_price'][0]),abs(direct-r['diagnostics']['inventory_gap']),
                    abs(direct-hedged-a*(F*e35-adj)),abs(adj-np.mean((currency-F)*em)),
                    abs(e35-z[rp.E35[1]][0]),abs(direct-P-p.storage_linear+a*em.mean()*F+a*adj))
    require(discrepancy<TOL,'Scalar identity')
    columns=dict(P=P,F=F,q=q,E22=adj,E35=e35,direct=direct,hedged=hedged,
                 no_fee_no_loss=P-np.mean(currency*em),replay_error=discrepancy)
    for mode,target in [('unhedged',direct),('hedged',hedged)]:
        vals=[]
        for fraction in PLAN['positive_direction_steps']:
            d=fraction*c.consumption[1]/(P+p.storage_linear)
            vals.append(deviate(s,c,successors,p,d,mode=='hedged'))
        estimate=2*vals[1][0]-vals[0][0]
        gap=abs(estimate-target)
        error=max(y for _,y in vals)
        require(gap<PLAN['utility_tolerance'] and error<TOL,'Budget or derivative check')
        columns.update({mode+'_first':vals[0][0],mode+'_second':vals[1][0],
                        mode+'_error':gap,mode+'_budget':error})
    return {k:float(v) for k,v in columns.items()}


def run(base,root,out):
    hashes=fingerprints(FILES)
    prior=au.validate(read(au.OUT))
    folder=root/rp.HB
    m,info,index=au.header(base,root,rp.HB)
    require(prior['accepted'] and prior['signature']==digest(folder/'index.json') and
            prior['policy']==info['weights'] and info['winner']=='B','Original frozen archive')
    # Replay the inherited-stock domain guard explicitly. Keep this out of economic tests.
    try:
        m.pack_state(replace(m.s0,inventory_prev=0.01*m.c0.q))
    except ValueError as ex:
        require('inventory' in str(ex),'Unexpected rejection cause')
    else:
        raise ValueError('Original branch restriction changed')
    jobs=[(*x,[]) for x in rp.benchmark()]+[(k,g,seed,[],pts) for k,g,seed,pts in rp.pointsets(base)]
    require(len(jobs)==len(index['parts']),'Independent blocks')
    groups=defaultdict(list)
    origins=defaultdict(list)
    for k,g,seed,tapes,pts in jobs:
        a,_,failures=au.read_part(folder,index,k,g,seed,tapes,pts)
        require(not failures,'Prior failure')
        for kind,ids in au.groups(k,a):
            groups[kind].append(a[ids])
            origins[kind].extend((f'{k}_{g:04d}',int(i)) for i in ids)
    stats={}
    details=[]
    tests=[]
    probes=[]
    p=m.p
    require(set(groups)==set(PLAN['groups'])==set(au.NAMES),'Coverage')
    for name in PLAN['groups']:
        a=np.vstack(groups.pop(name))
        item,points=summarize(a,p,name)
        stats[name]=item
        for k,v in item['statistics'].items():
            details.append(dict(group=name,measure=k,n=len(a),**v))
        for k,v in item['frictions'].items():
            tests.append(dict(group=name,retained=k,n=len(a),**v))
        cache={}
        for target,i in points.items():
            if i not in cache:
                cache[i]=probe(m,a[i])
            block,row=origins[name][i]
            probes.append(dict(group=name,target=target,block=block,row=row,
                          path=int(a[i,0]),h=int(a[i,1]),branch=int(a[i,2]),draw=int(a[i,3]),**cache[i]))
    summary=dict(policy=info['weights'],index=prior['signature'],groups=stats,
                 parameters=dict(alpha=p.inventory_survival,s=p.storage_linear,chi=p.storage_quadratic),
                 inherited_stock_rejected=True,probes=len(probes),
                 distinct_probes=len({(r['block'],r['row']) for r in probes}),
                 maxima={k:max(r[k] for r in probes) for k in probes[0] if k.endswith(('_error','_budget'))},
                 min_step=min(r[k] for r in probes for k in r if k.endswith(('_first','_second'))))
    summary['pooled']=aggregate(stats)
    result=dict(summary=summary,sha256_lf=hashes)
    validate(result)
    return finish(private_directory(out),result,{'thresholds.csv':details,'screens.csv':tests,'deviations.csv':probes})


def aggregate(groups):
    n=sum(x['n'] for x in groups.values())
    metrics={}
    for k in groups['random']['statistics']:
        items=[(x['n'],x['statistics'][k]) for x in groups.values()]
        metrics[k]=dict(min=min(r['min'] for _,r in items),max=max(r['max'] for _,r in items),
                        mean=sum(r['mean']*w for w,r in items)/n)
    screens={}
    for k in CASES:
        items=[x['frictions'][k] for x in groups.values()]
        screens[k]={f:(min if f.startswith('min') else sum)(r[f] for r in items) for f in items[0]}
    return dict(n=n,statistics=metrics,frictions=screens)


def validate(rec):
    check_hashes(rec,FILES)
    prior=au.validate(read(au.OUT))
    z=rec['summary']
    require(prior['accepted'] and z['policy']==prior['policy'] and z['index']==prior['signature']
            and z['inherited_stock_rejected'] and z['probes']==len(PLAN['probes'])*len(au.NAMES)
            and len(au.NAMES)<=z['distinct_probes']<=z['probes'],'Policy and probes')
    require(z['parameters']==dict(alpha=.99,s=.02,chi=.05) and
            {k:v['n'] for k,v in z['groups'].items()}==au.NAMES and
            z['pooled']==aggregate(z['groups']) and z['pooled']['n']==prior['totals']['n'],'Original design')
    for name,item in z['groups'].items():
        s=item['statistics']
        n=item['n']
        require(all(r['min']-TOL<=r['mean']<=r['max']+TOL for r in s.values()),'Range')
        close(s['raw']['min'],prior['groups'][name]['slack']['inventory_gap'],TOL)
        require(s['identity']['max']<TOL and s['implied_e22']['max']<EPS+TOL and
                s['raw']['min']>0 and s['free_bound']['min']>EPS and s['no_loss_value']['max']<0 and
                s['critical_survival_without_fee']['min']>1,'Zero stock condition')
        close(s['hedged']['mean'],sum(s[k]['mean'] for k in ['storage','funding','loss','spread']),TOL)
        close(s['gap']['mean'],s['hedged']['mean']+s['repricing']['mean'],TOL)
        close(s['entry']['mean'],s['basis']['mean']+s['distance']['mean'],TOL)
        checks=item['frictions']
        require(set(checks)==set(CASES) and all(r['near']+r['above']+r['below']==n
                and min(r['above'],r['near'],r['below'])>=0 for r in checks.values()),'Counts')
        for key in CASES[:-1]:
            require(checks[key]['above']==n and checks[key]['minimum']>EPS,'Single term dominance')
        close(checks['funding']['minimum'],-s['qF_minus_P']['max'],TOL)
        close(checks['none']['min_relative'],-s['basis']['max'],TOL)
    require(z['min_step']>0 and all(v<(TOL if k.endswith('_budget') or k=='replay_error'
            else PLAN['utility_tolerance']) for k,v in z['maxima'].items()),'Owner deviations')
    return z


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','out'):
        cli.add_argument('--'+key,type=Path)
    args=cli.parse_args()
    require(bool(args.base)==bool(args.root)==bool(args.out),'All three directories required')
    record=run(args.base,args.root,args.out) if args.base else read(OUT)
    print(validate(record)['pooled']['frictions'])
