"""Can a physical survey be partitioned into free, reserved and customer-owned stock?"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import owner_mix as mix
from .record import (HERE,VERIFY,check_hashes,close,finish,fingerprints,private_directory,
                     read,require,rows,write_json)

SPEC = HERE/'stock_partition_scope.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_stock_partition_20261220.json'
FILES = [*mix.FILES,mix.OUT,SPEC,Path(__file__).resolve()]
SCALES = (0,1,2)


def stock(base,keys,near,a):
    v = rows(base/'生产决策_20261220/出货代理/location.csv',
             read(mix.dg.OUT)['local_sha256']['location.csv'])
    tab = [t for t in v if (t['nearest']=='True')==near and float(t['alpha'])==a]
    require([t['month'] for t in tab]==keys[1:],'Stock dates')
    start = (float(tab[0]['balance'])-float(tab[0]['book'])+float(tab[0]['ship']))/a
    dates = [tab[0]['middle']]+[t['end'] for t in tab]
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    registry = {t['date']:float(t['smelter_t']) for t in mix.dg.intake(home,'lc_inventory.csv')}
    S = np.array([registry[k] for k in dates])
    close(S[0],start,1e-6)
    require(abs(S[1:]-[float(t['balance']) for t in tab]).max()<1e-6,'Stock series')
    return S,dates


def optimize(q,s,p,a,reserved,life,counter,free_cap):
    """Units of mean monthly output. Q is total, not the smaller seller output.

    At t=0 the two opening balances are unknown. No means of evading the
    residual dates by throwing away a first difference. Customer goods cannot
    become seller goods. Shipping deadlines are one-sided necessary bounds.
    """
    n = len(q)
    require(len(s)==n and len(p)==n-1 and q.min()>0 and s.min()>=0 and 0<a<=1,'Domains')
    v = np.eye(3*n+1)
    h,i,d,t = v[:n],v[n:2*n],v[2*n:3*n],v[-1]
    lhs,rhs = [],[]
    def add(coef,limit):
        lhs.append(coef)
        rhs.append(limit)
    for j in range(n):
        add(i[j]+h[j],s[j])
        if not reserved:
            add(-i[j]-h[j],-s[j])
        add(d[j],q[j])
        add(i[j]-q[j]*t,0) if free_cap is None else add(i[j],free_cap*q[j])
        if free_cap is not None:
            add(d[j]-q[j]*t,0)
        if j:
            # 0 <= customer shipments <= gross shipments
            sale = q[j]+a*s[j-1]-s[j]
            flow = d[j]+a*h[j-1]-h[j]
            add(-flow,0)
            add(flow,sale)
        if life and j>=life-1:
            add(h[j]-sum(a**k*d[j-k] for k in range(life)),0)
        if reserved and j>=reserved:
            # Commitment at j-L must fit in seller dispatch during j-L+1,...,j.
            add(sum(a**k*d[j-k] for k in range(reserved))-h[j]-a**reserved*i[j-reserved],
                sum(a**k*q[j-k] for k in range(reserved))-s[j])
    if counter:
        c = (p-p.mean())/q[:-1]
        add(-c@np.diff(d,axis=0),-c@np.diff(q))
    A,b = np.array(lhs),np.array(rhs)
    r = linprog(t,A_ub=A,b_ub=b,bounds=(0,None),method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if r.status==2:
        # Explicit normalized Farkas multiplier. No reliance on an exit flag alone.
        proof = linprog(b,A_ub=-A.T,b_ub=np.zeros(A.shape[1]),A_eq=np.ones((1,len(b))),b_eq=[1.],
                        bounds=(0,None),method='highs',options={'dual_feasibility_tolerance':1e-9})
        require(proof.success and (proof.x@A).min()>=-1e-8 and proof.x@b < -1e-8,'Infeasibility certificate')
        return dict(ok=False,value=None,gap=None,separation=float(-proof.fun)),None,proof.x
    require(r.success,'Solver')
    y = -r.ineqlin.marginals
    err = abs(r.fun+b@y)
    require(y.min()>=-1e-9 and min(t+A.T@y)>=-1e-8 and err<=1e-7,'Weak duality')
    H,I,D = h@r.x,i@r.x,d@r.x
    B = s-H-I
    sale = q[1:]+a*s[:-1]-s[1:]
    cust = D[1:]+a*H[:-1]-H[1:]
    merchant = (q-D)[1:]+a*(I+B)[:-1]-(I+B)[1:]
    require(min(B.min(),cust.min(),merchant.min(),(q-D).min())>=-1e-8 and
            np.max(abs(merchant+cust-sale))<1e-8,'Separated ledgers')
    if life:
        for j in range(life-1,n):
            require(H[j]<=sum(a**k*D[j-k] for k in range(life))+1e-8,'Age limit')
    if reserved:
        for j in range(n-reserved):
            due = a**reserved*B[j]
            shipped = sum(a**(reserved-k-1)*merchant[j+k] for k in range(reserved))
            require(due<=shipped+1e-8,'Deadline')
    else:
        require(abs(B).max()<1e-8,'Seller stock')
    if counter:
        require((p-p.mean())@(np.diff(q-D)/q[:-1])<=1e-8,'Sign threshold')
    if free_cap is not None:
        require(max(I/q)<=free_cap+1e-8,'Stock cap')
    close(r.fun,max(I/q if free_cap is None else D/q),1e-8)
    return dict(ok=True,value=float(r.fun),gap=float(err),separation=None),np.column_stack([H,I,B,D]),y


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and 0<v['cap']<1 and len(v['checks'])==360,'Coverage')
    for t,expected in zip(v['checks'],designs(),strict=True):
        require(tuple(t[k] for k in KEYS)==expected,'Design')
        if t['ok']:
            require(t['gap']<=1e-7 and t['value']>=-1e-9,'Threshold')
        else:
            require(t['value'] is None and t['separation']>1e-8,'Infeasible')
    return v


KEYS = ('date','a','reserved','life','sign','multiple')


def designs():
    return product(PLAN['calendar'],PLAN['survival'],PLAN['owner_delivery_months'],
                   PLAN['customer_holding_months'],(False,True),SCALES)


def run(base,out):
    mix.validate(read(mix.OUT))
    T,p,q,*_ = mix.public_inputs(base)
    q,p,T = q[-27:],p[-26:],T[-27:]
    require([T[0],T[-1]]==[PLAN['from'],PLAN['through']],'Market window')
    s = mix.risk.validate(read(mix.risk.OUT))
    paths = rows(base/'机制复核_20261220/高阶独立路径/dynamic.csv',s['local_sha256']['dynamic.csv'])
    cap = max(float(t['I'])/float(t['q']) for t in paths if t['form']=='R7')
    levels = {(k,a):stock(base,T,k=='nearest',a) for k in PLAN['calendar'] for a in PLAN['survival']}
    scenario,detail,proof,worst = [],[],[],[]
    unit = q.mean()
    for (label,a),(S,dates) in levels.items():
        width = (S[1:]-q[1:])/(a*q[:-1])
        j = int(np.argmax(width))+1
        worst.append(dict(date=label,a=a,month=T[j],survey=dates[j],previous=dates[j-1],
                          lower=float(width[j-1]),ratio=float(S[j]/q[j])))
    for j,args in enumerate(designs()):
        k,a,r,h,c,f = args
        S,dates = levels[k,a]
        facts,allocation,y = optimize(q/unit,S/unit,p,a,r,h,c,cap*f if f else None)
        row = dict(case=j,**dict(zip(KEYS,args,strict=True)),**facts)
        scenario.append(row)
        proof.append(dict(case=j,multiplier=y.tolist()))
        if allocation is None:
            continue
        for m,date,obs,total,(client,free,bound,work) in zip(T,dates,S,q,allocation*unit,strict=True):
            detail.append(dict(case=j,month=m,date=date,survey=obs,production=total,
                         customer=client,free=free,committed=bound,toll=work))
    rec = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,checks=scenario,cap=cap,exception=worst))
    return finish(private_directory(out),rec,{'allocation.csv':detail,'certificates.csv':proof,'grid.csv':scenario})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','out'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.out:
        require(opt.base and opt.out,'Full paths')
        rec = run(opt.base,opt.out)
        if opt.publish:
            write_json(OUT,rec)
    else:
        require(not opt.publish,'Recompute first')
        rec = validate(read(OUT))
    print(len(rec['checks']),sum(k['ok'] for k in rec['checks']),rec['cap'],rec['exception'][0])
