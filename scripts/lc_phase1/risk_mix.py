"""Risk composition scenarios and observation-load rank, synthetic and local."""
from common import *
from model_tests import setup,D,audit_irfs
from model.dsge.linear_re import linear_irfs,select_portfolio
from model.dsge.local_projection import LocalProjection
from dataclasses import replace
import itertools,traceback
def run():
    allcases=[];terms=[];ranks=[];checks=[];raw=[];errors={};rows=[]
    for L,a,b,sig in itertools.product([3,12],[.5,1.,2.,4.,8.],[.25,1.],[.001,.0005]):
        ratio=np.array([a,1,b,1.])
        tag=f'L{L}_omega{a}_pj{b}_max{sig}'
        base=setup(dict(L=L,ramp='base',share=.4,rho=.75,sigma=sig))
        p=replace(base,congestion=.1/(L-1),shock_scales=tuple(ratio*sig/ratio.max()))
        info=dict(id=tag,L=L,omega_rel=a,pj_rel=b,max_sigma=sig,sigma_m=p.shock_scales[1])
        try:
            m=LocalProjection(p);opt=select_portfolio(m);sol=opt['solution'];u=linear_irfs(m,sol,36)
            z=pd.DataFrame(u['rows']);impact=z[z.month==0].set_index('shock').loc[list(p.shock_names)]
            s=opt['pricing'];h=sol['holdings']
            audit,points=audit_irfs(dict(id=tag),m,opt,u);raw+=points
            rows+=[dict(id=tag,**r) for r in u['rows']]
            sh=s['spot_innovation_load']**2/s['conditional_spot_variance']
            for i,shock in enumerate(p.shock_names):
                r=dict(id=tag,shock=shock,price_impact=impact.loc[shock,'P_percent'],var_fraction=sh[i])
                for idx,n in enumerate('WIDF'):
                    r['cov_'+n]=p.gamma[idx]*s['consumption_log_innovation_load'][idx,i]*s['spot_innovation_load'][i]
                terms.append(r)
            for cols in [['P'],['P','F'],['P','F','Q'],['P','Q','J'],['P','F','Q','C','J'],['P','F','Q','K_effective']]:
                mat=impact[[k+'_percent' for k in cols]].values.T
                values=np.linalg.svd(mat,compute_uv=False)
                rank=int((values>1e-9*values.max()).sum())
                ranks.append(dict(id=tag,obs='+'.join(cols),rank=rank,smax=values[0],
                    s_active=values[rank-1],active_condition=values[0]/values[rank-1],max_abs_collateral=max(abs(mat[:,-1]))))
            maxroot=max(abs(sol['closed_eigenvalues']))
            allcases.append(dict(**info,solved=True,hI=h[0],hD=h[1],hF=h[2],hI_over_Q=h[0]/u['baseline']['Q'],
                hD_over_Q=h[1]/u['baseline']['Q'],var_omega=sh[0],var_m=sh[1],var_pj=sh[2],var_k=sh[3],
                max_linear=sol['linear_equation_max_residual'],portfolio_res=opt['portfolio_scaled_residual'],success=opt['portfolio_solver_success'],
                root=maxroot,wealth_roots=int((abs(sol['closed_eigenvalues']-1)<D['unit_root_tol']).sum()),
                linear_ok=sol['linear_equation_max_residual']<1e-9 and opt['portfolio_scaled_residual']<1e-7 and maxroot<=1+2e-7,
                V_P=s['conditional_spot_variance'],premium_lead=-s['covariances'][3],collateral_min=audit['minima']['collateral_slack'],
                var_err=abs(sh.sum()-1),domain_err=audit['domain_error_count'],raw_max=audit['max_original_residual'],failed=audit['failed_count'],
                min_all=min(audit['minima'].values()),max_premium=z.first_order_premium_change.abs().max(),
                worst_eq=next(iter(audit['largest_equations']))))
            print(tag,*[round(val,6) for val in h],opt['portfolio_solver_success'],audit['failed_count'],flush=True)
        except Exception as e:
            allcases.append(dict(**info,solved=False,reason=str(e)));errors[tag]=traceback.format_exc()
            print(tag,'NOT SOLVED',e,flush=True)
    t=write(allcases,'risk_cases');write(raw,'risk_raw');write(terms,'risk_contributions');write(ranks,'rank');write(rows,'risk_irf')
    put(errors,'risk_errors')
    print('solved',t.solved.sum(),'total',len(t))
if __name__=='__main__':run()
