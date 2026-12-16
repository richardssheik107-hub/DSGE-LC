"""Audit additional projects, risk mixtures, independent root checks, and their convergence rates."""
from common import *
from scipy.optimize import least_squares
from model.dsge.linear_re import solve_linear,portfolio_conditions,linear_irfs
from model.dsge.local_projection import LocalProjection
from model_tests import setup
from dataclasses import replace
def alternative(t,kind):
    out=[]
    for _,g in t.iterrows():
        base=setup(dict(L=g.L,ramp='base',share=.4,rho=g.rho if kind=='project' else .75,sigma=g.sigma if kind=='project' else g.max_sigma))
        if kind=='project':
            w=base.ramp_weights if g.R==2 else tuple(np.arange(1,g.R+1)/(g.R+1))
            p=replace(base,ramp_weights=w,congestion=.1/(g.L-1))
        else:
            v=np.array([g.omega_rel,1.,g.pj_rel,1.])
            p=replace(base,shock_scales=tuple(g.max_sigma*v/v.max()),congestion=.1/(g.L-1))
        m=LocalProjection(p)
        def fun(h):
            return portfolio_conditions(m,solve_linear(m,h))['differences']/(m.risk_scale**2*m.c0.spot)
        v=least_squares(fun,[0.,0.],jac='3-point',diff_step=1e-4,ftol=1.e-12,xtol=1.e-12,gtol=1.e-12,max_nfev=50)
        h=np.r_[v.x,-v.x.sum()]
        out.append(dict(group=kind,id=g.id,alt_solver=v.success,max_position_diff=max(abs(h-[g.hI,g.hD,g.hF])),
                   alt_res=max(abs(fun(v.x))),min_singular=np.linalg.svd(v.jac,compute_uv=False).min()))
        print(out[-1],flush=True)
    return out
def run():
    p=read('project_check');r=read('risk_cases');q=read('purchase_check')
    z=alternative(p[~p.optimizer],'project')+alternative(r[~r.success],'risk')
    write(z,'extra_roots')
    results=[]
    for name,tab,fields,amp,metric in [('purchase',q,['L','rho','adj_c'],'sigma','worst_raw'),
                                      ('risk',r,['L','omega_rel','pj_rel'],'max_sigma','raw_max'),
                                      ('project',p,['L','R','rho'],'sigma','max_raw')]:
        v=read(name+'_irf')
        cols=[x for x in v if x.endswith('_percent')]
        for _,u in tab.groupby(fields):
            a,b=u.sort_values(amp,ascending=False).to_dict('records')
            assert a[amp]==2*b[amp]
            hi,lo=[v[v.id==g['id']][cols].values for g in [a,b]]
            results.append(dict(group=name,id=a['id'],ratio=a[metric]/b[metric],order=np.log2(a[metric]/b[metric]),
                         double_error=np.max(abs(hi-2*lo)),h_max=max(abs(a[k]-b[k]) for k in ['hI','hD','hF'])))
    t=write(results,'extra_halving')
    print(t.groupby('group')['order'].agg(['min','max']))
if __name__=='__main__':run()
