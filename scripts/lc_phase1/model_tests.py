"""Re-solve the current first-order system; independently audit decisions, never modify model defaults."""
from common import *
from dataclasses import replace,asdict
from model.dsge import Parameters
from model.dsge.linear_re import linear_irfs,select_portfolio,futures_tangent_audit
from model.dsge.local_projection import LocalProjection
from model.dsge.economy import effective_capacity
from scripts.solve_stochastic import audit_states,jsonable
import traceback,itertools
D=CFG['design']
def cases():
    for L,r,rho,share in itertools.product(D['construction'],D['ramp'],D['rho_m'],D['purchase_shares']):
        if share!=.4 and (r!='base' or L not in (3,12)):continue
        for s in D['uniform_scales']:
            yield dict(id=f"L{L}_{r}_{int(100*rho)}_C{int(100*share)}_s{int(s*1e6)}",
                       L=L,ramp=r,rho=rho,share=share,sigma=s)
def setup(c):
    p=Parameters()
    rho=list(p.shock_persistence);rho[1]=c['rho']
    return replace(p,construction_lag=c['L'],ramp_weights=tuple(D['ramp'][c['ramp']]),
              shock_persistence=tuple(rho),shock_scales=(c['sigma'],)*4,alpha_c=D['total_alpha']*c['share'],
              alpha_s=D['total_alpha']*(1-c['share']))
def moment(z):
    P=z.pivot(index='month',columns='shock',values='P_percent').values/100
    F=z.pivot(index='month',columns='shock',values='F_percent').values/100
    assert np.max(np.abs(P[1:]-F[:-1]))<1e-11
    d=np.diff(P,axis=0,prepend=np.zeros_like(P[:1]))
    w=np.arange(len(d)-1,0,-1,dtype=float);w[0]-=1
    den=((d[:-1]**2)*w[:,None]).sum()
    num=(d[:-1]*d[1:]*w[:,None]).sum()
    num2=(d[:-1]*(F-P)[:-1]*w[:,None]).sum()
    assert abs(num-num2)<1e-9*den
    return num/den
def audit_irfs(c,m,sol,u):
    center=m.moving_center(sol['coefficients'])
    labels=[]; states=[]
    for shock,period,x in u['normalized_states']:
        if period>D['irf_audit_last']:continue
        states.append((f'{shock}_{period}',m.unpack_state(center+m.scale*x)))
        labels.append(dict(id=c['id'],shock=shock,month=period))
    a=audit_states(m,sol['coefficients'].ravel(),states,D['original_tol'])
    rows=[{**key,**row} for key,row in zip(labels,a['records'],strict=True)]
    return a,rows
def calc(c,p,ref):
    m=LocalProjection(p)
    opt=select_portfolio(m)
    sol=opt['solution']; a=m.c0
    u=linear_irfs(m,sol,D['T']-1);z=pd.DataFrame(u['rows'])
    z.insert(0,'id',c['id'])
    b=u['baseline']
    audit,rows=audit_irfs(c,m,opt,u)
    w=sol['closed_eigenvalues']
    h=sol['holdings']; prices=opt['pricing'];rc=prices['covariances']
    theta=b['C']/b['Ds']
    z['wage_part']=z.groupby('shock',sort=False)['w_percent'].shift(-1)
    z['labour_part']=z.groupby('shock',sort=False)['ND_percent'].shift(-1)
    z['production_part']=-(1+theta)*z.groupby('shock',sort=False)['Q_percent'].shift(-1)
    z['prior_order_part']=theta*z.C_percent
    z['F_identity_gap']=z.F_percent-(z.wage_part+z.labour_part+z.production_part+z.prior_order_part)
    z['wage_cost_change']=z.w_change/p.al
    z['input_change']=np.where(z.shock=='z_m',p.m_bar*c['sigma']*c['rho']**z.month,0.)
    z['load_cost_change']=p.nu_q*p.alpha_q*(b['Q']/b['K_effective'])**p.nu_q*(z.Q_percent-z.K_effective_percent)/100
    qminus=z.groupby('shock',sort=False).Q_change.shift(1,fill_value=0.)
    qplus=z.groupby('shock',sort=False).Q_change.shift(-1)
    z['adjust_now_change']=p.adjustment_q*(z.Q_change-qminus)
    z['adjust_future_change']=-p.beta*p.adjustment_q*(qplus-z.Q_change)
    z['P_identity_gap']=z.P_change-(z.wage_cost_change+z.input_change+z.load_cost_change+z.adjust_now_change+z.adjust_future_change)
    # Trace J cohorts into subsequent K. Dates before the first completion contribute zero.
    ages=np.arange(D['T']-p.construction_lag)
    kernel=np.r_[np.zeros(p.construction_lag),np.power(1-p.depreciation,ages)*np.r_[p.ramp_weights,np.ones(len(ages)-p.ramp_length)]]
    z['cohort_K']=z.groupby('shock',sort=False).J_change.transform(lambda x:np.convolve(x,kernel)[:len(x)])
    err_k=(z.cohort_K-z.K_effective_change).abs().max()
    err_f=z.F_identity_gap.abs().max();err_p=z.P_identity_gap.abs().max()
    orig_match=None
    if c['L']==3 and c['ramp']=='base' and c['share']==.4:
        r=ref[(ref.rho_m==c['rho'])&(ref.sigma==c['sigma'])].sort_values('month')
        o=z[(z.shock=='z_m')&(z.month<=36)]
        orig_match=max(np.max(abs(r[k].values-o[k].values)) for k in ['P_percent','F_percent','J_percent','K_effective_percent','Q_percent','C_percent'])
    line=(sol['linear_equation_max_residual']<D['linear_tol'] and opt['portfolio_scaled_residual']<D['portfolio_tol'] and max(abs(w))<=1+D['unit_root_tol'])
    minors=all(v is not None and v>0 for v in audit['minima'].values())
    rk=futures_tangent_audit(m)['rank']
    summary={**c,'solved':True,'linear_ok':bool(line),'domain_ok':audit['domain_error_count']==0 and minors,
       'states':sol['state_count'],'controls':sol['control_count'],'unit_roots':sum(np.abs(w-1.)<D['unit_root_tol']),
       'max_root':max(abs(w)),'graph_cond':sol['graph_condition_number'],'max_linear':sol['linear_equation_max_residual'],
       'portfolio_res':opt['portfolio_scaled_residual'],'optimizer':opt['portfolio_solver_success'],'hedge_foc_rank':rk,
       'audit_n':audit['count'],'failed':audit['failed_count'],'domain_errors':audit['domain_error_count'],
       'max_raw':audit['max_original_residual'],'worst_eq':next(iter(audit['largest_equations']),''),
       'repro_old':orig_match,'max_Fgap_pp':err_f,'max_Pgap':err_p,'max_Kgap':err_k,'b69':moment(z),
       'inventory_trigger':(b['P']+p.storage_linear)/(p.inventory_survival*p.beta*b['P'])-1,
       'collateral_break_even':p.beta*a.next_bonds[3]/(b['P']*abs(h[2])) if h[2]!=0 else None,
       'hI':h[0],'hD':h[1],'hF':h[2],'V_P':prices['conditional_spot_variance'],
       'risk_component_I':-rc[1],'risk_component_D':-rc[2],'risk_component_F':-rc[3],
       'c_share':b['C']/b['Q'],'theta':theta,'util':b['Q']/b['K_effective'],
       **{'anchor_'+k:val for k,val in b.items()},**{'min_'+k:v for k,v in audit['minima'].items()}}
    details=dict(parameters=asdict(p),audit_top=audit['largest_equations'],pricing=prices,roots=[[x.real,x.imag] for x in w])
    return summary,z,rows,details
def run(policy="original"):
    suffix='' if policy=='original' else '_'+policy
    record=[];allz=[];raw=[];det={}
    ref=pd.read_csv(REPO/'results/cost_sensitivity_20261210/cost_irfs.csv')
    for c in cases():
        p=setup(c)
        if policy=='mean':p=replace(p,congestion=.10/(p.construction_lag-1))
        try:
            d,z,r,dt=calc(c,p,ref)
            record.append(d);allz.append(z);raw+=r;det[c['id']]=dt
            print(c['id'],d['linear_ok'],d['domain_ok'],d['failed'],round(d['b69'],4),flush=True)
        except Exception as ex:
            record.append(dict(**c,solved=False,reason=str(ex)))
            det[c['id']]=dict(parameters=asdict(p),exception=traceback.format_exc())
            print(c['id'],'FAIL',ex,flush=True)
    t=write(record,'model_check'+suffix)
    put(det,'model_detail'+suffix)
    if not allz:return
    z=write(pd.concat(allz,ignore_index=True),'irf'+suffix);write(raw,'raw_audit'+suffix)
    pairs=[]
    for c in list(cases())[::2]:
        sid=c['id'];small=sid.replace('_s1000','_s500')
        x,y=[t[t.id==k].iloc[0] for k in [sid,small]]
        if not x.solved or not y.solved:
            pairs.append(dict(id=sid,paired=False));continue
        fields=[f for f in z if (f.endswith('_percent') or f.endswith('_change')) and f!='adjust_future_change']
        assert z[fields].notna().all().all()  # forward-looking factor at month 68 is outside the horizon
        err=np.max(np.abs(z[z.id==sid][fields].values-2*z[z.id==small][fields].values))
        pairs.append(dict(id=sid,paired=True,ratio=x.max_raw/y.max_raw,order=np.log2(x.max_raw/y.max_raw),double_error=err,
                          h_max=max(abs(x[f]-y[f]) for f in ['hI','hD','hF'])))
    write(pairs,'halving'+suffix)
    print('solved',sum(t.solved),'of',len(t),len(raw))
if __name__=='__main__':run('mean' if '--mean' in sys.argv else 'original')
