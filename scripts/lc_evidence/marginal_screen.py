"""Price, route, quantity and ownership checks before expensive trajectory comparisons."""
import argparse
from pathlib import Path

import numpy as np

from model.dsge.linear_re import complex_jacobian
from . import marginal_routes as mr, dispatch_contrast as dc, dispatch_joint as dj
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months, private_directory,
                     read, require, write_json)

dm = dc.dm
FILES = list(dict.fromkeys([*mr.FILES,*dc.FILES,dc.OUT,*dj.FILES,dj.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_marginal_screen_20261223.json'
PLAN = dict(cases=[f'{s}_{e}' for s in mr.SLOPES for e in mr.EXPOSURES],
            nonlinear=mr.MAIN,months=69,window=dm.PLAN['dates'],routes=mr.rd.ROUTES,
            orientation='Mica minus spodumene log growth. Changes are within-path centered. '
            'The response decomposition has a common denominator and is additive. '
            'Do not compare parts as separately identified shocks.')


def policy(m):
    res = mr.sa.jets.op.b.op.re.select_portfolio(m)
    sol = res['solution']
    quality = dict(steady=float(m.stationary_check(sol)),linear=float(sol['linear_equation_max_residual']),
                   hedge=float(res['portfolio_scaled_residual']),
                   slack=float(res['zero_risk_anchor_collateral_slack']))
    eigen = np.linalg.eigvals(sol['transition'])
    quality.update(neutral=int(sum(abs(eigen-1)<2e-7)),radius=float(abs(eigen).max()))
    return sol,quality


def components(m):
    # Exact normalized share identity at arbitrary interior intensities:
    # s_i=w_i+a_i*(1-r0*A/Q)+b_i*(T/Q-d)+c_i*(A/Q)*(m-m0).
    w = m.other/m.slopes/m.H
    a = (1-m.ded)*w+m.ded*m.mix-m.shares
    b = m.mix-w
    c = (m.load-m.expo)*m.other/m.slopes
    mat = np.column_stack([a,b,c])
    close(abs(mat.sum(0)).max(),0.,1.e-12)
    return mat


def response(m):
    s,test = policy(m)
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    A = components(m)
    def obs(v):
        x = center+m.scale*v
        y = m.positive_anchor*np.exp(s['policy']@v)
        a = m.recover(x[None,:],y[None,:],s['holdings'][None,:])
        def at(k):
            return a[k][0]
        q,u,t = map(at,['q','active','toll'])
        z = [1-m.r0*u/q,t/q-m.ded,u*(at('m')-m.p.m_bar)/q]
        routes = [at('q_'+i) for i in mr.rd.ROUTES]
        g = np.array([at(k) for k in ['spot','q','physical','capacity','forward',
                                     'inv','c','planned','due','active']]+routes)
        return np.r_[np.log(g),z]
    j = complex_jacobian(obs,np.zeros(m.ns))
    state = np.eye(m.ns,4)*(np.array(m.p.shock_scales)/m.scale[:4])
    impulse = []
    for _ in range(PLAN['months']):
        impulse.append(j@state)
        state = s['transition']@state
    x = np.array(impulse)
    close(abs(x[:,:,3]).max(),0.,1.e-12)
    close(abs(x[:-1,4]-x[1:,0]).max(),0.,1.e-11)
    h = x[:,13:]
    diff = np.einsum('ij,tjk->tik',A,h)
    test['share_error'] = float(abs(diff-m.shares[:,None]*(x[:,10:13]-x[:,1:2])).max())
    return x,test


def dot(v,w):
    return float(v@w/(np.linalg.norm(v)*np.linalg.norm(w)))


def stats(m,x):
    p,q,_,_,_,_,order,plan,due,act,sc,mi,salt,*delta = dm.dt.changes(x,37,64)
    lag,_,_,_,_,_,before,scheduled,*_ = dm.dt.changes(x,37,64,1)
    p2,q2,stock,*_ = dm.dt.changes(x,53,69)
    A = components(m)
    shift = mi-sc
    coef = A[1]/m.shares[1]-A[0]/m.shares[0]
    parts = coef[:,None]*np.array(delta)
    close(abs(parts.sum(0)-shift).max(),0.,1.e-11)
    def explain(v):
        norm = np.linalg.norm(v)*np.linalg.norm(shift)
        value = [float(k@v/norm) for k in parts]
        close(dot(v,shift),sum(value),1.e-10)
        return value
    return dict(pq=dot(p,q),lag=dot(lag,q),ps=dot(p2,stock),qs=dot(q2,stock),
                routes=[dot(sc,mi),dot(sc,salt),dot(mi,salt)],p_mica=dot(p,mi),p_sc=dot(p,sc),
                sd_p=float(np.linalg.norm(p)),sd_q=float(np.linalg.norm(q)),
                rise=dot(p,shift),output=dot(q,shift),relative_sd=float(np.linalg.norm(shift)),
                previous_order=dot(before,shift),previous_plan=dot(scheduled,shift),
                current_order=dot(order,shift),current_due=dot(due,shift),running=dot(act,shift),
                price_terms=explain(p),output_terms=explain(q),
                chain=dj.chain.chain(x))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['cases'],'Plan')
    for name,test in v['cases'].items():
        z = test['quality']
        require(z['neutral']==3 and z['radius']<1.00002 and z['slack']>0 and
                max(z['steady'],z['linear'])<1.e-8 and z['hedge']<1.e-7 and
                z['share_error']<1.e-11,'Policy')
        s = test['score']
        close(sum(s['price_terms']),s['rise'])
        close(sum(s['output_terms']),s['output'])
        require(s['relative_sd']>0 and s['sd_p']>0 and s['sd_q']>0,'Dispersion')
        if name.endswith('_all'):
            for k in ('pq','ps','sd_q','sd_p','lag'):
                close(s[k],v['cases']['same_all']['score'][k],1.e-10)
    return v


def run(base,e,out):
    private_directory(out)
    a = dj.validate(read(dj.OUT))
    market = a['market']
    data = dm.observed(base,e)
    tab = {v['month']:v for v in dm.sr.cost.panel(base)}
    seq = months('2023-01','2025-04')
    relative = np.diff(np.log([float(tab[t]['mica_t'])/float(tab[t]['sc_t']) for t in seq]))
    p,q = data[:,:2].T
    truth = dc.validate(read(dc.OUT))['results']['average_monthly_ordinary']['pairs']['sc-mica']
    close(np.corrcoef(relative,p)[0,1],-truth['p'])
    close(np.corrcoef(relative,q)[0,1],-truth['q'])
    counts = dict(both=int(sum((p>0)&(q>0))),higher=int(sum(relative>0)),
                  intersection=int(sum((p>0)&(q>0)&(relative>0))))
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={},
             market=dict(route=market['route'],rise=-truth['p'],output=-truth['q'],
                         relative_sd=float(relative.std(ddof=1)),events=counts,
                         chain=market['chain'],stocks=market['stocks']))
    details = []
    for name in PLAN['cases']:
        m = mr.Margins(mr.design(name))
        x,test = response(m)
        r = stats(m,x)
        v['cases'][name] = dict(quality=test,score=r,slopes=m.slopes.tolist(),
                                components=components(m).tolist())
        details.extend(dict(name=name,h=j,news=s,**{f'v{k}':v0 for k,v0 in enumerate(x[j,:,i])})
                       for j in range(len(x)) for i,s in enumerate(m.p.shock_names))
        print(name,*[round(r[k],4) for k in ['pq','rise','output','relative_sd']],
              round(r['chain']['now'],4),flush=True)
    return finish(out,validate(v),{'linear.csv':details})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','e','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,v)
