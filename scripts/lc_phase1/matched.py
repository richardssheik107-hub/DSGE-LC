"""Timing-matched comparison. No high-frequency calls or unreported selection."""
from common import *
from scipy.linalg import toeplitz
from finite import vals
D=CFG['design']
def calc(x,y):
    xx=x*x;xy=x*y
    return xy.sum(-1)/xx.sum(-1)
def empirical():
    a=read('tenor_stock').query("method=='10th'").reset_index(drop=True)
    assert len(a)==21 and (a.t.values[1:]==a.end.values[:-1]).all() and (a.P.values[1:]==a.P_next.values[:-1]).all()
    a['r']=np.log(a.P).diff()
    a['r_next']=np.log(a.P_next/a.P);a['spread_log']=np.log(a.F/a.P);a['error_log']=np.log(a.P_next/a.F)
    assert np.max(abs(a.r_next-a.spread_log-a.error_log))<1.e-14
    a['prev_days']=a.days.shift()
    a=a.iloc[1:].copy()
    a['weight']=a.r**2/sum(a.r**2)
    summary=[]
    for tag,z in [('all',a),('target_days_27_33',a[a.days.between(27,33)]),('both_27_33',a[a.days.between(27,33)&a.prev_days.between(27,33)])]:
        x=z.r.to_numpy()
        for key in ['r_next','spread_log','error_log']:
            y=z[key].values;d=x@x;g=x@y
            leave=(g-x*y)/(d-x*x)
            if tag=='all': a[key+'_leave_one']=leave
            summary.append(dict(spec=tag,term=key,n=len(z),slope=g/d,equal_sign=int((x*y>0).sum()),
                     lo=leave.min(),hi=leave.max(),min_drop=z.iloc[np.argmin(leave)].code,max_drop=z.iloc[np.argmax(leave)].code))
    write(a,'matched_rows');tab=write(summary,'matched_slopes')
    x=read('months_local')
    other=[]
    for col in ['P','P_first','P_last']:
        for df in [x,x.iloc[:47],x.iloc[-22:]]:
            assert df[col].notna().all()
            other.append(dict(n=len(df),start=df.month.iloc[0],end=df.month.iloc[-1],measure=col,
               b=vals(np.log(df[col].values))[0]))
    write(other,'date_robustness')
    return tab.query("spec=='all'").set_index('term').slope.to_dict()
def simulations(emp):
    T=D['T'];n=D['finite_history_simulations']
    eps=(np.random.default_rng(D['seed']).integers(0,2,(n,T,4),dtype=np.int8)*2-1).reshape(n,-1).astype('float64')
    z=read('irf_mean');out=[]
    for r in read('model_check_mean').query('sigma==0.001').itertuples():
        def mat(key):
            q=z[z.id==r.id].pivot(index='month',columns='shock',values=key+'_percent')
            P=q[['z_omega','z_m','z_pj','z_kappa']].values/100
            return np.dstack([toeplitz(p,np.r_[p[0],np.zeros(T-1)]) for p in P.T]).reshape(T,-1)[-22:]
        A=mat('P');B=mat('F');dq=np.diff(A,axis=0)
        p=eps@A.T;f=eps@B.T
        d=np.diff(p,axis=1);v=d[:,:-1];w=d[:,1:];m=(f-p)[:,1:-1]
        b=calc(v,w);bs=calc(v,m);be=calc(v,w-m)
        assert np.max(abs(b-bs-be))<1e-12
        b0=calc(dq[:-1].ravel(),dq[1:].ravel())
        bf=calc(dq[:-1].ravel(),(B-A)[1:-1].ravel())
        assert abs(b0-bf)<1.e-8
        for tag,k,parameter in [('r_next',b,b0),('spread_log',bs,bf),('error_log',be,b0-bf)]:
            y=emp[tag];l,c,h=np.quantile(k,[.025,.5,.975])
            out.append(dict(id=r.id,term=tag,linear_ratio=parameter,N=n,T=T,last_T=22,empirical=y,
              q025=l,q50=c,q975=h,exceeds=np.sum(k>=y),central=l<=y<=h))
    tab=write(out,'matched_sim')
    print(tab[tab.id.isin(['L3_base_75_C40_s1000','L12_base_98_C40_s1000'])].round(5).to_string(index=False))
    print(tab.groupby('term').central.sum())
if __name__=='__main__':simulations(empirical())
