"""Fixed-window derivative experiments. No parameter estimation, no changes to the repository."""
from cost_store import *
from model_tests import Parameters,LocalProjection,replace,select_portfolio,linear_irfs,audit_irfs,setup
from model.dsge.linear_re import solve_linear,portfolio_conditions
from scipy.optimize import least_squares
import traceback
PLAN=HERE/'辨识设计.json'
assert sha(PLAN)=='66a526c294158786407ea3c141322c6579d580c924469da8f275c05ac752a458'
SPEC=json.loads(PLAN.read_text(encoding='utf8'))
def knobs(L,name,eps):
    p=replace(setup(dict(L=L,ramp='base',rho=.75,share=.40,sigma=.001)),congestion=.10/(L-1))
    f=np.exp(eps)
    if name=='rho_m':
        r=np.array(p.shock_persistence)
        r[1]=r[1]*f/(1+r[1]*(f-1))
        p=replace(p,shock_persistence=tuple(r))
    if name.startswith('sigma_'):
        z=np.array(p.shock_scales)
        z[{'sigma_omega':0,'sigma_m':1,'sigma_pj':2}[name]]*=f
        p=replace(p,shock_scales=tuple(z))
    if name in ('alpha_q','nu_q','adjustment_q'):p=replace(p,**{name:getattr(p,name)*f})
    return p.validate()
def solve(L,name,eps):
    key=f'L{L}_{name}_{eps:+.4f}'
    p=knobs(L,name,eps)
    proj=LocalProjection(p)
    opt=select_portfolio(proj)
    sol=opt['solution']
    u=linear_irfs(proj,sol,SPEC['T']-1)
    z=pd.DataFrame(u['rows'])
    hdr=dict(id=key,L=L,term=name,step=eps,rho_m=p.shock_persistence[1],sigma_m=p.shock_scales[1],
        sigma_omega=p.shock_scales[0],sigma_pj=p.shock_scales[2],alpha_q=p.alpha_q,
        nu_q=p.nu_q,adjustment_q=p.adjustment_q)
    a,raw=audit_irfs(hdr,proj,opt,u)
    for k in ['Q','P','K_effective','F','J','C']:
        v=z[k+'_percent']/100.
        z[k]=v
    z['U']=z.Q-z.K_effective
    z['M']=np.where(z.shock=='z_m',p.shock_scales[1]*p.shock_persistence[1]**z.month,0.)
    z['B']=z.F-z.P
    z=z[['month','shock','P','Q','K_effective','M','U','B','F','J','C']]
    for k in ('id','L','term','step'):z[k]=hdr[k]
    roots=sol['closed_eigenvalues'];g=SPEC['gate']
    val=dict(**hdr,hI=sol['holdings'][0],hD=sol['holdings'][1],hF=sol['holdings'][2],
        root_report=bool(opt['portfolio_solver_success']),res_h=opt['portfolio_scaled_residual'],
        linear=sol['linear_equation_max_residual'],root_max=max(abs(roots)),neutral=int(sum(abs(roots-1)<2e-7)),
        states=a['count'],strict_fail=a['failed_count'],max_raw=a['max_original_residual'],
        domain=a['domain_error_count'],**a['minima'],**{'ss_'+k:u['baseline'][k] for k in ('P','Q','K_effective','J','C')})
    if not val['root_report']:
        def g0(h):
            sol2=solve_linear(proj,h)
            return portfolio_conditions(proj,sol2)['differences']/(proj.risk_scale**2*proj.c0.spot)
        re=least_squares(g0,[0.,0.],method='trf',jac='3-point',xtol=1e-12,ftol=1e-12,gtol=1e-12)
        val['alt_gap']=float(np.max(abs(re.x-sol['holdings'][:2])))
        val['alt_res']=float(max(abs(g0(re.x))))
        assert re.success and val['alt_gap']<g['portfolio'] and val['alt_res']<g['portfolio']
    assert val['linear']<g['linear'] and val['res_h']<g['portfolio'] and val['root_max']<=1+2e-7 and val['neutral']==3
    assert val['domain']==0 and min(a['minima'].values())>0
    if name=='center':
        old=read('irf_mean')
        old=old[(old.id==f'L{L}_base_75_C40_s1000')&(old.month<SPEC['T'])]
        assert (old.shock.to_numpy()==z.shock.to_numpy()).all()
        val['overlap_err']=np.max([max(abs((old[k+'_percent'].values/100)-z[k].values)) for k in ('P','F','J','Q','K_effective','C')])
        assert val['overlap_err']<1e-10
    return val,z,raw
def main():
    rows=[];parts=[];tr=[];problem={}
    for L in SPEC['L']:
        scenarios=[('center',0.)]+[(name,eps*s) for name in SPEC['parameters'] for eps in SPEC['steps'] for s in [-1,1]]
        for name,eps in scenarios:
            try:
                stats,z,raw=solve(L,name,eps)
                rows.append(stats);parts.append(z);tr.extend(raw)
                print(len(rows),stats['id'],stats['linear'],stats['strict_fail'],flush=True)
            except Exception:
                problem[str((L,name,eps))]=traceback.format_exc()
                print(problem[str((L,name,eps))],flush=True)
                save(problem,'局部扰动未解')
    if rows:
        emit(rows,'局部扰动配置')
        emit(pd.concat(parts,ignore_index=True),'局部扰动核')
        emit(tr,'局部扰动原式复核')
    if problem:raise ValueError(problem.keys())
    assert len(rows)==58 and len(parts)==58 and len(tr)==58*35*4
if __name__=='__main__':main()
