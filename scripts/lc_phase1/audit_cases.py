"""Second route through original budgets, transitions, all 16 pricing branches and new portfolio starts."""
from common import *
from model_tests import D,setup,cases
from dataclasses import replace
from model.dsge.linear_re import select_portfolio,solve_linear,portfolio_conditions
from model.dsge.local_projection import LocalProjection
from model.dsge.steady_state import solve_anchor
from model.dsge.state import effective_capacity,next_state
from model.dsge.economy import budgets
from scipy.optimize import least_squares
import itertools
def replay(policy):
    a=read('curvature_'+policy)
    out=[]
    for _,i in a[a.n==120].iterrows():
        p=replace(setup(dict(L=int(i.L),ramp=i.ramp,rho=.75,share=i.share,sigma=.001)),congestion=i.omega)
        v=solve_anchor(p);s=v['state'];x=v['choice']
        prior=s;f=read('deviation_'+i.case)
        bg=[];kg=[];cr=[]
        for row in f.itertuples():
            con=x.consumption.copy();con[1]=row.cons
            bond=x.next_bonds.copy();bond[1]=row.bond
            y=replace(x,q=row.Q,investment=row.J,next_bonds=bond,consumption=con)
            bg.append(abs(budgets(s,y,p)[1]))
            kg.append(abs(effective_capacity(s,p)-row.K))
            cr.append(abs(np.sum(s.construction)-row.X))
            assert min(y.q,row.slack,y.investment,y.consumption[1],y.next_bonds[1]-p.debt_floors[1])>0
            s=next_state(s,y,np.zeros(4),v['parameters'])
        terminal=max(abs(s.bonds[1]-prior.bonds[1]),abs(s.mature-prior.mature),abs(s.q_prev-prior.q_prev),
                     np.max(abs(np.r_[0,s.ramp-prior.ramp,s.construction-prior.construction])))
        gain=f.cons.iloc[-1]-x.consumption[1]
        assert np.max(abs(f.cons.values[:-1]-x.consumption[1]))<1e-14
        assert terminal<1e-12 and max(bg+kg+cr)<1e-12
        assert (gain>0)==i.negative_returning
        out.append(dict(case=i.case,max_E33_I=max(bg),max_K_gap=max(kg),max_X_gap=max(cr),terminal_gap=terminal,final_c_gain=gain,
                        better=gain>0))
    return out
def recheck(t,suf):
    z=read('irf'+suf)
    assert z.groupby('id').size().eq(4*D['T']).all()
    res=[]
    for k,g in t.groupby(['L','ramp','share','rho']):
        big,small=g.sort_values('sigma',ascending=False).itertuples()
        cols=[c for c in z if (c.endswith('_change') or c.endswith('_percent')) and c!='adjust_future_change']
        a,b=(z[z.id==i][cols].values for i in [big.id,small.id])
        assert np.all(np.isfinite(a+b))
        v=np.max(abs(a-2*b))
        res.append(dict(id=big.id,paired=True,ratio=big.max_raw/small.max_raw,order=np.log2(big.max_raw/small.max_raw),
                double_error=v,h_max=max(abs(getattr(big,h)-getattr(small,h)) for h in ['hI','hD','hF'])))
    write(pd.DataFrame(res).set_index('id').loc[read('halving'+suf).id].reset_index(),'halving'+suf)
    return res
def risk(g,suf):
    conf=next(c for c in cases() if c['id']==g.id)
    p=setup(conf)
    if suf:p=replace(p,congestion=.1/(p.construction_lag-1))
    m=LocalProjection(p)
    old=np.array([g.hI,g.hD,g.hF])
    def obj(h):return portfolio_conditions(m,solve_linear(m,h))['differences']/(m.risk_scale**2*m.c0.spot)
    candidate=least_squares(obj,[0.,0.],jac='3-point',diff_step=1e-4,ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=50)
    cv=np.r_[candidate.x,-candidate.x.sum()]
    sol=solve_linear(m,old[:2]);pricing=portfolio_conditions(m,sol)
    eps=np.array(list(itertools.product([-1.,1.],repeat=4)))
    spot=eps@pricing['spot_innovation_load'];dlogc=eps@pricing['consumption_log_innovation_load'].T
    component=np.array(p.gamma)*np.mean(dlogc*spot[:,None],axis=0)
    discrepancy=max(abs(component+pricing['covariances']))
    assert discrepancy<1e-16 and abs(np.mean(spot**2)-g.V_P)<1e-16
    assert max(abs(component[1:]-g.risk_component_F))<1e-13
    identity=(np.array([g.hI,g.hD,g.hF])[None,:]*spot[:,None]).sum(axis=1)
    assert max(abs(identity))<1e-13
    meta=dict(id=g.id,policy='mean' if suf else 'original',reported=g.optimizer,alt_method='TRF 3-point from h=(0,0)',
       alt_solver=candidate.success,alt_res=max(abs(obj(candidate.x))),max_position_diff=max(abs(cv-old)),
       alt_hI=cv[0],alt_hD=cv[1],alt_hF=cv[2],max_cov_gap=discrepancy,min_singular=np.linalg.svd(candidate.jac,compute_uv=False).min(),
       max_transfer_sum=max(abs(identity)))
    terms=[]
    if g.ramp=='base' and g.share==.4 and g.sigma==.001 and g.L in (3,12):
        for mode,pricing2 in [('selected',pricing),('zero_for_diagnosis',portfolio_conditions(m,solve_linear(m,np.zeros(2))))]:
            for k,name in enumerate(p.shock_names):
                r=pricing2['spot_innovation_load'][k];b=pricing2['consumption_log_innovation_load'][:,k]
                items={tag:val for i,who in enumerate(['W','I','D','F']) for tag,val in
                       [(who+'_logc',b[i]),(who+'_contribution',p.gamma[i]*b[i]*r)]}
                terms.append(dict(id=g.id,policy=meta['policy'],mode=mode,shock=name,price_load=r,var_contribution=r*r,**items))
    return meta,terms
def run():
    checks=[];terms=[];replayed=[]
    for pol,suf in [('original',''),('mean','_mean')]:
        tab=read('model_check'+suf)
        pairs=recheck(tab,suf)
        print(pol,'pairs',len(pairs),max(a['double_error'] for a in pairs),flush=True)
        replayed+=replay(pol)
        for _,g in tab.iterrows():
            if g.optimizer and not (g.L in [3,12] and g.ramp=='base' and g.share==.4 and g.sigma==.001):continue
            m,t=risk(g,suf);checks.append(m);terms+=t
            print(pol,g.id,m['alt_solver'],m['alt_res'],m['max_position_diff'],flush=True)
    write(checks,'portfolio_check');write(terms,'risk_terms');write(replayed,'replay_check')
if __name__=='__main__':run()
