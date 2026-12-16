"""Known-coefficient finite-sample linear recovery test for E09. No real-data fit.
Only the dates of data availability are used. All numeric outcomes are synthetic.
The seven primitive inputs per month are 4 signed economic shocks plus 3 independent
standard normal observation errors for P, Q and M. Report the exact second moments of
the best *linear* predictor, not a posterior or a variance decomposition.
"""
from cost_store import *
from probe_runs import SPEC
from model.dsge import Parameters
T=35
N=12000
SEED=20261218
D=7*T
CUTOFF=1.e-10
# P and Q default to immediately available only for design comparison. Cost data
# use three real masks. delay=1 only with published complete material baskets.
# For the fixed L=3, sigma=.001, a 1 pp release contains no variation (proved elsewhere).
PLANS=[
 ('P','P',0,0,'none',0),('PQ','PQ',0,0,'none',0),('PQU','PQU',0,0,'none',0),
 ('PQM_zero','PQM',0,0,'all',0),('PQM_full','PQM',0,.001,'all',0),
 ('PQM_28','PQM',0,.001,'full',0),('PQM_lag','PQM',0,.001,'full',1),
 ('PQUM_28','PQUM',0,.001,'full',0),
 ('PQUM_lag','PQUM',0,.001,'full',1),
 ('PQ_1bp','PQ',.0001,0,'none',0),('PQ_10bp','PQ',.001,0,'none',0),
 ('PQU_10bp','PQU',.001,0,'none',0),
 ('PQM_1bp','PQM',.0001,.001,'full',1),('PQM_10bp','PQM',.001,.001,'full',1),
 ('PQUM_10bp','PQUM',.001,.001,'full',1),
 ('PQM_10bp_half','PQM',.001,.0005,'full',1),('PQM_10bp_double','PQM',.001,.002,'full',1)]
# The synthetic exercise conditions on earlier disturbances having zero realizations before t=0.
def waves(d,L):
    key='L'+str(L)+'_base_75_C40_s1000'
    g=d[d.id==key].sort_values(['month','shock'])
    p=Parameters()
    names=sorted(p.shock_names)
    assert g.shock.tolist()==names*69
    def signal(code):
        x=g[code].to_numpy().reshape(69,4)
        y=np.zeros((T+1,D))
        for i in range(T):
            y[i:,i*7:i*7+4]=x[:T-i+1]
        return y
    def to_rate(k):return signal(k+'_percent')[:T]/100
    P,Q,K=map(to_rate,('P','Q','K_effective'))
    U=Q-K
    def idx(v):
        h=np.zeros((T,D));h[:,v::7]=np.eye(T)
        return h
    innov=idx(names.index('z_m'))
    m=signal('input_change')[:T]/p.m_bar
    prev=lambda v:np.vstack((np.zeros_like(v[:1]),v[:-1]))
    assert np.max(abs(m-.75*prev(m)-.001*innov))<1.e-12
    v=signal('Q_change')
    next_q=v[1:].copy()
    for t in range(T-1):next_q[t,7*(t+1):]=0
    adj=p.adjustment_q*(v[:-1]-prev(v[:-1])-p.beta*(next_q-v[:-1]))
    stack=signal('adjust_now_change')[:T]+signal('adjust_future_change')[:T]
    assert np.max(abs(adj-stack))<1.e-13
    ss=take('局部扰动配置').query("term=='center' and L==@L").iloc[0]
    load=p.alpha_q*p.nu_q*(ss.ss_Q/ss.ss_K_effective)**p.nu_q*U
    wage=signal('w_change')[:T]/p.al
    price=signal('P_change')[:T]
    gap=price-(wage+p.m_bar*m+load+adj)
    assert np.max(abs(gap))<1.e-12 and np.max(abs(P*ss.ss_P-price))<1.e-12
    # Marginal derivatives of the five E09 components, in the same real unit.
    terms={'price':price,'wage':wage,'input':p.m_bar*m,'load':load,
           'adjust_now':signal('adjust_now_change')[:T],'adjust_future':signal('adjust_future_change')[:T],'gap':gap}
    de=[]
    for j,k in enumerate(names):
        for i in range(T):
            de.append(dict(L=L,month=i,shock=k,**{k1:v1[i,j] for k1,v1 in terms.items()}))
    return dict(P=P,Q=Q,U=U,M=m),dict(e_m=innov,z_m=m,adjust=adj,load=load),dict(P=idx(4),Q=idx(5),M=idx(6)),de
def prepare(signal,noise,v,qerr,merr,mask,delay,full):
    data=[];stamps=[];keys=[]
    for k in v:
        lv=signal[k]
        if k!='U':lv=lv+noise[k]*(merr if k=='M' else qerr)
        idx=np.arange(3 if k=='U' else 1,T)
        if k=='M' and mask=='full':idx=idx[full[idx]]
        assert k!='M' or len(idx)==(28 if mask=='full' else 34)
        data.extend(lv[idx]-lv[idx-1]);stamps.extend(idx+(delay if k=='M' else 0));keys.extend([k]*len(idx))
    return np.stack(data),np.array(stamps),np.array(keys)
def run(public_calendar=None):
    g=read('irf_mean')
    if public_calendar is None:
        date=take('干矿和两项辅料')
        assert len(date)==T and (date.loc[date.dekads==3,'release_delay_days']>0).all()
        full=date.partial_complete_dlog.notna().to_numpy()
    else:
        date=public_calendar
        full=date.complete_change.to_numpy()
        assert len(date)==T and full.sum()==28 and not full[0]
    rng=np.random.default_rng(SEED)
    draws=(2*rng.integers(0,2,(N,D),dtype=np.int8)-1).astype(float)
    for j in [4,5,6]:draws[:,j::7]=rng.normal(size=(N,T))
    decom=[];details=[];summary=[];mc=[]
    for L in SPEC['L']:
        sig,targets,noise,de=waves(g,L)
        decom+=de
        for name,v,qerr,merr,mask,delay in PLANS:
            A,avail,keys=prepare(sig,noise,v,qerr,merr,mask,delay,full)
            # Normalize observation rows before finding their span. This is not a likelihood.
            A=A/np.linalg.norm(A,axis=1)[:,None]
            for how in ['filter','full_sample']:
                err={k:[] for k in targets}
                sy={k:[] for k in targets}
                orth=[];weak=[];e0=[]
                for t in range(1,T):
                    use=(avail<=t) if how=='filter' else (avail<=T-1+delay)
                    if how=='filter':
                        assert np.all(A[use,7*(t+1):]==0)
                    if how=='filter' or t==1:
                        _,s,V=np.linalg.svd(A[use],full_matrices=False)
                        r=(s>CUTOFF*s[0]).sum()
                        V=V[:r]
                    X=np.stack([b[t] for b in targets.values()])
                    R=X-(X@V.T)@V
                    rem=np.linalg.norm(R,axis=1)/np.linalg.norm(X,axis=1)
                    orth.append(np.max(np.abs(R@A[use].T)/np.linalg.norm(X,axis=1)[:,None]))
                    weak.append(s[r-1]/s[0])
                    e0.append(np.max(abs((X-R)[:,7*(t+1):]),initial=0.))
                    for j,k in enumerate(targets):
                        err[k].append(R[j]);sy[k].append(X[j])
                        details.append(dict(L=L,plan=name,mode=how,t=t,date=date.month[t],target=k,
                             n_obs=use.sum(),n_q=sum(use&(keys=='Q')),n_u=sum(use&(keys=='U')),n_m=sum(use&(keys=='M')),
                             rank=r,min_singular_ratio=s[r-1]/s[0],unexplained=rem[j]**2,
                             linear_r2=1-rem[j]**2,target_sd=np.linalg.norm(X[j]),error_sd=np.linalg.norm(R[j])))
                assert max(orth)<1.e-8 and (how!='filter' or max(e0)<1.e-9)
                for k in targets:
                    E=np.stack(err[k]);B=np.stack(sy[k])
                    v0=np.sum(B*B);ve=np.sum(E*E)
                    # Confirm integration on independent draws, never used to choose any policy or fit coefficients.
                    yy=draws@B.T;ue=draws@E.T
                    discrepancy=np.mean(np.sum(ue**2,axis=1))-ve
                    se=np.std(np.sum(ue**2,axis=1),ddof=1)/np.sqrt(N)
                    checks=discrepancy/max(se,1.e-22)
                    assert abs(checks)<7
                    r2=1-ve/v0
                    assert -1e-10<=r2<=1+1e-12
                    row=dict(L=L,plan=name,mode=how,obs=v,noise_pq=qerr,noise_m=merr,mask=mask,
                            lag=delay,target=k,months=T-1,linear_r2=r2,
                            rms_error=np.sqrt(ve/(T-1)),rms_target=np.sqrt(v0/(T-1)),orthogonality=max(orth),min_ratio=min(weak))
                    summary.append(row)
                    mc.append(dict(L=L,plan=name,mode=how,target=k,draws=N,seed=SEED,
                             r2_mc=1-(ue**2).sum()/(yy**2).sum(),r2_theory=r2,mc_error_in_se=checks))
    f=emit(summary,'成本冲击分离')
    emit(details,'成本冲击分离逐月')
    z=emit(mc,'分离模拟检验')
    e=emit(decom,'原式成本五项')
    v=f.pivot(index=['L','plan','target'],columns='mode',values='linear_r2')
    assert (v.full_sample-v['filter']).min()>-1e-9
    b=f.query("mode=='filter'").pivot(index=['L','target'],columns='plan',values='linear_r2')
    for a,c in [('P','PQ'),('PQ','PQU'),('PQ','PQM_full'),('PQM_lag','PQM_28'),('PQM_28','PQM_full'),
                ('PQM_full','PQM_zero'),('PQ_10bp','PQ_1bp'),('PQ_1bp','PQ'),('PQM_10bp','PQUM_10bp'),
                ('PQM_10bp_double','PQM_10bp'),('PQM_10bp','PQM_10bp_half')]:
        assert (b[c]-b[a]).min()>-1.e-8,(a,c)
    print(b.loc[3].T.round(5).to_string())
    save(dict(seed=SEED,paths=N,histories=T,scenarios=len(PLANS),linear_r2_count=len(f),max_orth=f.orthogonality.max(),
      max_gap=e.gap.abs().max(),max_mc_z=z.mc_error_in_se.abs().max(),max_mc_r2_gap=(z.r2_mc-z.r2_theory).abs().max(),
      type='有限期最优线性投影，已知合成系数，观测差分，四个独立符号冲击，正态误差仅加于观测。P与Q可即时获得仅为设定。'),
      '分离核对')
if __name__=='__main__':run()
