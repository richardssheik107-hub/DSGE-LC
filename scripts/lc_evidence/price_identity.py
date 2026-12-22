"""Exact within-policy accounting for price/output, stock and futures comovement."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import structural_check as sc
from .record import (check_hashes,close,digest,fingerprints,finish,private_directory,read,require)

MODULE = dict(m=sc.mr.ma,**sc.MODULE)
FOLDER = dict(m=['曲率政策','曲率验证'],**sc.FOLDER)
FILES = [*sc.FILES,Path(__file__).resolve()]
PLAN = dict(designs={group:list(mod.PLAN['designs']) for group,mod in MODULE.items()},
            monthly=[37,64],survey=[53,69],contract=[48,68],
            scope='Accounting in unchanged frozen rules, holding all endogenous choices in place. '
            'The covariance terms are not interventions. Raw and paired phase windows retained.',
            limit=1.e-8,step=32)


def rows(m,x,z,f):
    """Unscaled Euler conditions from dated quantities and all 16 future branches."""
    n,k = len(x),len(m.prob)
    p,a,b = m.p,m.loss,m.share
    P,F,Q,I = (z[j] for j in ['spot','forward','q','inv'])
    def ahead(j):
        return f[j].reshape(n,k)
    sdf = p.beta*(f['consumption'][:,1].reshape(n,k)/z['consumption'][:,1,None])**(-p.gamma[1])
    weight = sdf*m.prob
    def value(v):
        return (weight*v).sum(1)
    bond = weight.sum(1)
    U = m.u*(b*(z['ds']+(1-m.e)*x[:,19])-a*x[:,18])
    U1 = m.u*(b*(ahead('ds')+(1-m.e)*z['due_next'][:,None])-a*I[:,None])
    require(min(U.min(),U1.min())>0,'Hurry boundary')
    close(max(abs(U-z['U'])),0.,1.e-12)
    close(abs(U1-ahead('U')).max(),0.,1.e-12)
    cap = np.column_stack([z.get('a_'+j,z['active']) for j in sc.pa.pd.LABELS])*m.other
    h = cap@(1/m.slopes)
    intensity = (Q-z['toll']-m.r0*cap.sum(1))/h
    pass_through = m.p.m_bar*np.expm1(x[:,1])*(cap@(m.expo/m.slopes))/h
    price = dict(labor=z['w']/p.al,constant=0.*Q+m.mc0+p.m_bar,
                 processing=intensity,procurement=pass_through,
                 current_output=p.adjustment_q*(Q-x[:,4]),
                 next_output=-p.adjustment_q*value(ahead('q')-Q[:,None]),
                 off_schedule=m.k*(Q-x[:,17]),rush=b*U,
                 mismatch=-m.theta*m.xi*(z['toll']-m.theta*Q))
    # The fixed term is required for the level check but vanishes from changes.
    price['error'] = P-sum(price.values())
    D = a*bond
    forward = dict(loss=(1.-a)*P/D,discount=a*(1.-bond)*P/D,
                   storage=(p.storage_linear+p.storage_quadratic*I)/D,
                   rush=-b*U/D,future_rush=-a*(1.-b)*value(U1)/D,
                   inventory=m.kI*(I-x[:,18])/D,
                   expected_inventory=-m.kI*value(ahead('inv')-I[:,None])/D)
    # Algebraically identical to the producer Euler equation: E[M P'] = E[M] F.
    forward['error'] = F-P-sum(forward.values())
    risk = ahead('spot')@m.prob-F
    covariance = value(ahead('spot')-(F+risk)[:,None])
    premium_error = risk+covariance/bond
    stocks = dict(free=I,own=z['earmarked'],client=z['client'])
    close(max(abs(z['physical']-sum(stocks.values()))),0.,1.e-12)
    return price,forward,stocks,risk,premium_error


def increment(x):
    return np.diff(x,axis=1)


def multiplier(y,x):
    return np.divide(np.log(y)-np.log(x),y-x,out=1./x,where=(x!=y))


def correlation(y,x,components):
    cen = sc.dj.centered
    z = cen(x)
    normal = float(np.linalg.norm(cen(y))*np.linalg.norm(z))
    corr = sc.dj.cor(y,x)
    pieces = {k:float(cen(b)@z/normal) for k,b in components.items()}
    close(abs(sum(components.values())-y).max(),0.,1.e-11)
    close(sum(pieces.values()),corr,1.e-9)
    return dict(correlation=corr,terms=pieces)


def summarize(n,values,parts,risk):
    P,Q,S,F = [values[k].reshape(n,69) for k in ('spot','q','physical','forward')]
    stock = parts['stock']
    def movement(a):
        return increment(np.log(a))
    def terms(components,source,sl):
        mul = multiplier(source[:,1:],source[:,:-1])
        return {k:(increment(v.reshape(n,69))*mul)[:,sl] for k,v in components.items()}
    g,h = movement(P),movement(Q)
    xp = np.s_[36:63]
    xs = np.s_[52:68]
    p = correlation(g[:,xp],h[:,xp],terms(parts['production'],P,xp))
    d = terms(stock,S,xs)
    s = correlation(movement(S)[:,xs],g[:,xs],d)
    q = correlation(movement(S)[:,xs],h[:,xs],d)
    xf = np.s_[48:68]
    mul = multiplier(F,P)
    f = correlation(np.log(F/P)[:,xf],g[:,47:67],
                    {k:(v.reshape(n,69)*mul)[:,xf] for k,v in parts['basis'].items()})
    # Direct forecast-minus-price decomposition and covariance-based risk.
    mean = risk.reshape(n,69)+F
    h1 = dict(expectation=(np.log(mean/P))[:,xf],premium=(np.log(F/mean))[:,xf])
    y = correlation(np.log(F/P)[:,xf],g[:,47:67],h1)
    close(f['correlation'],y['correlation'],1.e-12)
    return dict(price=p,stock_p=s,stock_q=q,basis=f,expectation=y,
                risk_min=float(risk.min()),risk_max=float(risk.max()),
                premium_sd=float(np.linalg.norm(sc.dj.centered(h1['premium']))),
                basis_sd=float(np.linalg.norm(sc.dj.centered(np.log(F/P)[:,xf]))))


def batch(m,f,group,tape,series):
    n = len(tape)
    recs = sorted(series,key=lambda r:(r['path'],r['t']))
    require([(r['path'],r['t']) for r in recs]==list(np.ndindex(n,69)),'Time order')
    z = np.array([json.loads(r['state']) for r in recs])
    check = 0.
    data = []
    for i in range(0,len(z),PLAN['step']):
        x = z[i:i+PLAN['step']]
        u = f(x)
        y = m.successors(x,u).reshape(-1,m.ns)
        v = f(y)
        a,b,c,risk,gap = rows(m,x,u,v)
        for j in range(len(x)):
            row = recs[i+j]
            close(risk[j],row['premium'],1.e-12)
            for k in ('spot','forward','q','inv','physical','c','toll','active'):
                close(row[k],u[k][j],1.e-12)
        check = max(check,float(max(abs(gap))),float(max(abs(a['error']))),float(max(abs(b['error']))))
        data.append((a,b,c,risk))
    require(check<=PLAN['limit'],'Raw accounting')
    parts = {k:{name:np.concatenate([piece[j][name] for piece in data])
                for name in data[0][j]} for j,k in enumerate(['production','basis','stock'])}
    prem = np.concatenate([piece[3] for piece in data])
    obs = {k:np.array([row[k] for row in recs]) for k in ('spot','q','physical','forward')}
    result = summarize(n,obs,parts,prem)
    log = []
    for i,r in enumerate(recs):
        log.append(dict(path=r['path'],t=r['t'],batch=group,
                        **{k+'_'+name:v[i] for k,g in parts.items() for name,v in g.items()},
                        risk=prem[i]))
    return dict(peak=check,rows=len(log),**result),log


def validate(v):
    check_hashes(v,FILES)
    group,key = v['group'],v['key']
    require(v['plan']==PLAN and key in PLAN['designs'][group],'Plan')
    require(list(v['cases'])==(['matched','second'] if v['accepted'] else []),'No survivor analysis')
    for tag,z in v['cases'].items():
        require(z['peak']<=PLAN['limit'] and z['rows']==MODULE[group].PLAN[tag]*69,'Counts')
        for name in ['price','stock_p','stock_q','basis','expectation']:
            r = z[name]
            close(sum(r['terms'].values()),r['correlation'],1.e-9)
        close(z['basis']['correlation'],z['expectation']['correlation'],1.e-11)
    return v


def run(group,key,root,out):
    mod = MODULE[group].driver()
    src,results = [root/d for d in FOLDER[group]]
    rec,series = mod.archive(results/key)
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),group=group,key=key,
             policy=rec['policy'],accepted=rec['accepted'],cases={},archive=digest(results/key/'audit.json'))
    detail = []
    if rec['accepted']:
        m,path,sha = mod.frozen(key,src,None)
        require(sha==rec['policy'],'Wrong policy')
        f = mod.oi.op.au.rat.Frozen(m,False)
        for tag,tape in mod.tapes():
            if tag!='impact':
                v['cases'][tag],log = batch(m,f,tag,tape,series[tag])
                detail.extend(log)
                print(group,key,tag,v['cases'][tag]['peak'],flush=True)
        require(digest(path)==sha,'Changed policy')
    return finish(out,validate(v),{'terms.csv':detail} if detail else {})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--group',choices=MODULE,required=True)
    cli.add_argument('--key',required=True)
    for k in ('root','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    a = cli.parse_args()
    run(**vars(a))
