"""Eliminate procurement via E04/E23/E25; unfold E16 via the discounted RE transition."""
from common import *
from model_tests import cases,setup,D,audit_irfs
from model.dsge.local_projection import LocalProjection
from model.dsge.linear_re import linear_irfs,select_portfolio,solve_linear
from dataclasses import replace
def decomposition(m,sol,u,ident):
    p=m.p;L=p.construction_lag;R=p.ramp_length;b=u['baseline'];A=u['observable_derivative']
    G=sol['transition'];E=np.eye(m.ns)
    def row(k):return A[list(b).index(k)]/b[k]
    beta=p.beta;om=p.congestion;g=p.gamma[1];q=row('Q');j=row('J');k=row('K_effective');c=row('cI')
    vh=p.alpha_q*p.nu_q/(1+p.nu_q)*(b['Q']/b['K_effective'])**(p.nu_q+1)
    # Sum discounted marginal capacity rents from L forward; no terminal truncation.
    d=beta*(1-p.depreciation)
    Z=np.linalg.solve(E-d*G,E)
    Rsum=beta**L*np.linalg.matrix_power(G,L)@(Z+sum(((f-1)*d**i*np.linalg.matrix_power(G,i) for i,f in enumerate(p.ramp_weights)),np.zeros_like(G)))
    vtotal=beta**L*(1/(1-d)+sum((f-1)*d**i for i,f in enumerate(p.ramp_weights)))
    Bsum=sum((beta**i*np.linalg.matrix_power(G,i) for i in range(1,L)),np.zeros_like(G))
    bt=sum(beta**i for i in range(1,L))
    x=E[7:7+m.l].T@m.scale[7:7+m.l]
    terms={'install_cost':-p.pj_bar*E[2]*m.scale[2],
       'past_pipeline':-om*x,'next_pipeline':-om*b['J']*j@Bsum,
       'pipeline_discount':om*g*b['J']*c@(Bsum-bt*E),
       'capacity_rent':vh*(p.nu_q+1)*(q-k)@Rsum,
       'rent_discount':-vh*g*c@(Rsum-vtotal*E)}
    assert abs(vh*vtotal-p.pj_bar-b['J']*(p.chi_j+om*(L-1+bt)))<1e-10
    terms={k:100*v/(p.chi_j*b['J']) for k,v in terms.items()}
    s=b['C']/b['Q'];theta=s/(1-s)
    xi=(1-s)*p.adjustment_c*b['C']/(beta*b['P'])
    out=[]
    for r,(name,h,st) in zip(u['rows'],u['normalized_states'],strict=True):
        if h>36:continue
        parts={k:float(v@st) for k,v in terms.items()}
        future_q=100*q@G@st
        old_c=100*st[5]*m.scale[5]/b['C']
        future_c=100*row('C')@G@st
        cs=r['C_percent'];fg=theta*(cs-future_q)
        wage=100*(row('w')+row('ND'))@G@st
        lhs=cs+xi*((1+beta)*cs-old_c-beta*future_c)
        out.append(dict(id=ident,shock=name,t=h,L=L,rho=p.shock_persistence[1],adj_c=p.adjustment_c,s=s,xi=xi,sigma=p.shock_scales[0],
            J=r['J_percent'],P=r['P_percent'],F=r['F_percent'],Q=r['Q_percent'],C=cs,K=r['K_effective_percent'],**parts,
            J_gap=r['J_percent']-sum(parts.values()),C_gap=lhs-future_q,expected_Q=future_q,expected_wN=wage,
            timing_term=fg,F_gap=r['F_percent']-wage+future_q-fg,first_order_premium_change=r['first_order_premium_change']))
    return out
def run():
    x=read('model_check_mean').set_index('id')
    known=[];extra=[];check=[];samples=[];zrows=[];details={}
    for c in cases():
        p=setup(c);p=replace(p,congestion=.1/(p.construction_lag-1))
        m=LocalProjection(p)
        a=x.loc[c['id']]
        sol=solve_linear(m,[a.hI,a.hD]);u=linear_irfs(m,sol,37)
        known+=decomposition(m,sol,u,c['id'])
        if c['L'] not in (3,12) or c['ramp']!='base' or c['share']!=.4:continue
        for ac in [0.,.15,1.5]:
            label=c['id']+'_a'+str(ac)
            b=replace(p,adjustment_c=ac);v=LocalProjection(b);opt=select_portfolio(v);sol=opt['solution']
            u=linear_irfs(v,sol,68);rows=decomposition(v,sol,u,label);extra+=rows
            stats,points=audit_irfs(dict(id=label),v,opt,u)
            samples+=points;zrows+=[dict(id=label,**r) for r in u['rows']]
            details[label]=dict(adjustment_c=ac,omega=b.congestion,source_case=c['id'],original_equation_maxima=stats['largest_equations'])
            check.append(dict(id=label,L=c['L'],rho=c['rho'],adj_c=ac,sigma=c['sigma'],max_linear=sol['linear_equation_max_residual'],
               portfolio_res=opt['portfolio_scaled_residual'],success=opt['portfolio_solver_success'],root=max(abs(sol['closed_eigenvalues'])),
               n_wealth=sum(abs(sol['closed_eigenvalues']-1)<2e-7),worst_raw=stats['max_original_residual'],failed=stats['failed_count'],
               domain_error=stats['domain_error_count'],min_domain=min(stats['minima'].values()),hI=sol['holdings'][0],hD=sol['holdings'][1],hF=sol['holdings'][2]))
            print(label,check[-1]['success'],check[-1]['failed'],flush=True)
    for arr,name in [(known,'decomposition'),(extra,'purchase_test')]:
        t=write(arr,name)
        print(name,len(t),t[['J_gap','C_gap','F_gap']].abs().max().to_dict())
    write(check,'purchase_check');write(samples,'purchase_raw');write(zrows,'purchase_irf');put(details,'purchase_detail')
if __name__=='__main__':run()
