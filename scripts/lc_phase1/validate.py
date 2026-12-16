"""Tests for reported identities, sources, duplicate scenarios and explicit failures. A strict failure stays a failure."""
from common import *
from model_tests import setup,Parameters
from dataclasses import replace,asdict
import scipy,openpyxl
def params(g,kind):
    b=Parameters()
    if kind in ['original','mean','project']:
        return get_from_cache(kind,g.id)
    base=setup(dict(L=g.L,ramp='base',rho=(g.rho if kind=='purchase' else .75),
                    share=.4,sigma=(g.sigma if kind=='purchase' else g.max_sigma)))
    p=replace(base,congestion=.1/(g.L-1))
    if kind=='purchase':p=replace(p,adjustment_c=g.adj_c)
    else:
        v=np.array([g.omega_rel,1,g.pj_rel,1]);p=replace(p,shock_scales=tuple(g.max_sigma*v/v.max()))
    return asdict(p)
cache={}
def get_from_cache(kind,key):
    if kind not in cache:cache[kind]=get(dict(original='model_detail',mean='model_detail_mean',project='project_detail')[kind])
    return cache[kind][key]['parameters']
def key(p):
    def clean(a):
        if isinstance(a,(dict,)):return {k:clean(v) for k,v in a.items()}
        if isinstance(a,(tuple,list)):return [clean(v) for v in a]
        if isinstance(a,(int,float,np.floating,np.integer)):return f'{a:.13g}'
        return a
    return hashlib.sha256(json.dumps(clean(p),sort_keys=True).encode()).hexdigest()
def verify():
    x=read('months_local');t=read('cost_fits')
    assert len(x)==69 and x.month.is_unique and x.D_apparent.count()==26
    assert x.total.count()==28 and x.N.count()==66 and x.un_N.count()==60
    assert x.query('month>="2022-11"').sc_cost.count()==35
    assert max(abs(x.D_apparent-(x.Q+x.N-x.total.diff())).dropna())<1e-6
    assert abs(x.Q-x.lc_output_total_t).max()<1e-6
    for route,reg,m in [('SC6','sc6_cny','sc_cost'),('mica','mica_cny','mica_cost')]:
        sel=x.query('month>="2022-11"')
        a,b=[np.diff(np.log(sel[q].values)) for q in (reg,m)]
        regrow=t[(t.route==route)&(t.term=='ore')&(t.spec=='direct')&(t.deflator=='nominal')].iloc[0]
        assert abs(regrow.coef-np.cov(a,b)[0,1]/np.var(a,ddof=1))<1e-10 and abs(regrow.r2-np.corrcoef(a,b)[0,1]**2)<1e-10
        # Independent HAC using the full Bartlett weighting matrix and closed-form simple-regression influence.
        dx=a-a.mean();em=b-b.mean()-regrow.coef*dx
        delta=np.abs(np.subtract.outer(np.arange(len(a)),np.arange(len(a))))
        weights=np.maximum(1-delta/3,0)
        score=em*dx/sum(dx**2)
        se=np.sqrt(score@weights@score*len(a)/(len(a)-2))
        assert abs(se-regrow.se_HAC2)<1.e-10
    live=read('replay_check')
    assert len(live)==38 and live.better.sum()==14
    assert live[live.case.str.endswith('mean')].better.sum()==0
    assert live[['max_E33_I','max_K_gap','max_X_gap','terminal_gap']].max().max()<1.e-12
    for own in ['mean','original']:
        z=read('cash_check_'+own)
        for _,g in z.groupby('case'):
            v=g.pv_consumption_gain/g.fraction**2
            assert (v/v.iloc[0]-1).abs().max()<.0001
        if own=='mean':assert (read('curvature_mean').lower_bound>0).all()
    assert abs(read('WR_purchase').gap_cny_t).max()<.04
    stock=get('stock_use');assert stock['main']['n']==26
    assert read('firm_segment').reconciliation.iloc[-1]==0
    oo=[];dups=[];allrows={};mismatch=0;bad=[]
    for kind,source,raw,irf,n in [('original','model_check','raw_audit','irf',76),('mean','model_check_mean','raw_audit_mean','irf_mean',76),
           ('project','project_check','project_raw','project_irf',36),('purchase','purchase_check','purchase_raw','purchase_irf',24),
           ('risk','risk_cases','risk_raw','risk_irf',40)]:
        tab=read(source);w=read(raw);z=read(irf)
        assert len(tab)==n and tab.id.is_unique
        assert len(w)==148*n and len(w.drop_duplicates(['id','shock','month']))==148*n
        assert set(w.id)==set(tab.id)==set(z.id)
        assert (w.domain_errors=='[]').all() and (w.max_abs_residual>1.e-8).all() and not w.passed.any()
        assert (tab.failed==148).all() and tab.max_linear.max()<1e-9 and tab.portfolio_res.max()<1e-7
        if 'solved' in tab:assert tab.solved.all() and tab.linear_ok.all()
        if 'domain_ok' in tab:assert tab.domain_ok.all()
        if 'min_all' in tab:assert tab.min_all.min()>0
        if 'min_domain' in tab:assert tab.min_domain.min()>0
        col='optimizer' if 'optimizer' in tab else 'success'
        if 'unit_roots' in tab:uu=tab.unit_roots
        elif 'n_wealth' in tab:uu=tab.n_wealth
        else:uu=tab.wealth_roots
        assert (uu==3).all() and (tab['root' if 'root' in tab else 'max_root']<=1+2e-7).all()
        assert (abs(tab.hI+tab.hD+tab.hF)<1.e-10).all()
        assert np.max(abs(z.first_order_premium_change))<1e-10 and z[z.shock=='z_kappa'].P_percent.abs().max()<1e-9
        if 'max_Kgap' in tab:
            assert tab.max_Kgap.max()<1.e-12 and tab.max_Pgap.max()<1.e-9 and tab.max_Fgap_pp.max()<1.e-9
        if 'repro_old' in tab and kind in ('original','mean'):assert tab.repro_old.notna().sum()==4 and tab.repro_old.max()<1e-9
        for r in tab.itertuples():
            p=params(r,kind);finger=key(p)
            current=z[(z.id==r.id)&(z.month<=36)].sort_values(['shock','month'])[['P_percent','F_percent','Q_percent','J_percent','C_percent','K_effective_percent']].values
            assert current.shape==(148,6) and np.isfinite(current).all()
            if finger in allrows:
                prior=allrows[finger]
                diff=float(np.max(abs(prior[0]-current)))
                mismatch=max(mismatch,diff)
                dup=prior[1]
            else:
                dup='';diff=0.;allrows[finger]=(current,kind+'_'+r.id)
            dups.append(dict(kind=kind,id=r.id,param_sha256_norm13=finger,first=dup,repeated_max_error=diff,admissible_static_check=kind!='original' or r.L==3))
            if not getattr(r,col):bad.append((kind,r.id))
        oo.append(dict(kind=kind,n=n,linear_max=tab.max_linear.max(),portfolio_res_max=tab.portfolio_res.max(),
            root_reports_negative=int((~tab[col]).sum()),local_domain_errors=int((w.domain_errors!='[]').sum()),
            audits=len(w),strict_fail=int((~w.passed).sum()),raw_min=w.max_abs_residual.min(),raw_max=w.max_abs_residual.max()))
    assert len(allrows)==220 and mismatch<1e-8
    alt=read('portfolio_check').rename(columns={'policy':'group'});other=read('extra_roots')
    alt=pd.concat([alt[~alt.reported],other],ignore_index=True)
    assert set(bad)==set(zip(alt.group,alt.id)) and alt.alt_solver.all() and alt.max_position_diff.max()<1e-7 and (alt.alt_res<1.e-7).all()
    assert len(bad)==15
    rev=write(dups,'case_index')
    write(oo,'case_summary')
    order=pd.concat([read(t) for t in ['halving','halving_mean','extra_halving']])
    assert len(order)==126 and np.isfinite(order[['order','double_error','h_max']]).all().all()
    w=pd.concat([read(k) for k in ['decomposition','purchase_test','project_decision']])
    assert w.J_gap.abs().max()<1e-6 and w.C_gap.abs().max()<1e-8 and w.F_gap.abs().max()<1e-8
    pt=read('purchase_test')
    assert pt[pt.adj_c==0].timing_term.abs().max()<1e-8
    r=read('rank')
    assert r['rank'].max()==3 and r.max_abs_collateral.max()<1e-10
    f=read('matched_slopes').pivot(index='spec',columns='term',values='slope')
    assert abs(f.r_next-f.spread_log-f.error_log).max()<1e-10
    m=read('mc_moments')
    assert (m.n==12000).all() and len(m)==76
    u=read('matched_sim')
    assert len(u)==114 and u['T'].max()==69
    report=dict(git=CFG['git'],model_files_changed=False if (REPO/'.git').exists() else None,
        n_model_runs=len(rev),unique_parameters=len(allrows),repeated=len(dups)-len(allrows),duplicates_max_gap=mismatch,
        unique_after_removing_bad_anchor_cases=rev[rev.admissible_static_check].param_sha256_norm13.nunique(),
        alternative_checks=len(alt),alternative_max_position_diff=alt.max_position_diff.max(),
        alternative_max_residual=alt.alt_res.max(),linear_max=max(v['linear_max'] for v in oo),portfolio_res_max=max(v['portfolio_res_max'] for v in oo),
        raw_points=sum(v['audits'] for v in oo),raw_failed=sum(v['strict_fail'] for v in oo),original_gate_passed=False,
        raw_max=max(v['raw_max'] for v in oo),raw_min=min(v['raw_min'] for v in oo),
        halving_min=order.order.min(),halving_max=order.order.max(),scaling_error_max=order.double_error.max(),h_error_max=order.h_max.max(),
        equations=len(w),Jgap_pp=w.J_gap.abs().max(),Cgap_pp=w.C_gap.abs().max(),Fgap_pp=w.F_gap.abs().max(),
        named_scope='descriptive measurement and local synthetic first-order, no nonlinear or fitted claim')
    put(report,'audit')
    print(report)
if __name__=='__main__':verify()
