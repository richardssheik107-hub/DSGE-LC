"""Finite-history population moment and precision calculations with three wealth roots.
For a scalar z=x'Bx, B symmetric and independent standardized innovations, the variance is
2||B||_F² + sum_i (E x_i^4 - 3) B_ii². Four sign innovations have fourth moment 1.
The fifth is an independent Gaussian measurement error only in the observation equation.
No Gaussian approximation to the economic shocks or use of unconditional moments.
"""
from cost_store import *
from probe_runs import SPEC
T=SPEC['T'];Y='PQUMB';J=5*T
def series(data):
    z=data.sort_values(['month','shock'])
    ms=z.month.to_numpy();hs=z.shock.to_numpy()
    assert len(z)==4*T and len(set(hs))==4 and len(set(ms))==T
    assert (hs.reshape(T,4)==hs[:4]).all()
    pos=[np.arange(a,b+1) for a,b in SPEC['windows'].values()]
    assert list(SPEC['windows'])==list(Y)
    impulse=z[list(Y)].to_numpy().reshape(T,4,5)
    load=np.zeros((5,T,J))
    # At date t, the coefficient on innovation t-h equals IRF(h).
    for h in range(T):
        for i in range(T-h):load[:,i+h,5*i:5*i+4]=impulse[h].T
    # U and B were formed as Q-Ke and F-P in log deviations, not their ratio of responses.
    return load
def observed(signal,reg,name='',eps=0):
    v=signal.copy()
    if reg=='proxy':
        lam=SPEC['loading']*np.exp(eps if name=='loading' else 0)
        eta=SPEC['error_std']*np.exp(eps if name=='error_std' else 0)
        c=SPEC['price_feedback']+(eps if name=='price_feedback' else 0.)
        v[3]=v[3]*lam+c*v[0]
        v[3,:,4::5]=np.eye(T)*eta
    v[:4,1:]=np.diff(v[:4],axis=1)
    for k,(a,b) in enumerate(SPEC['windows'].values()):
        v[k,:a]=0;v[k,b+1:]=0
    return v
def pairs():
    for lag in SPEC['lags']:
        for i,c in enumerate(Y):
            for j,d in enumerate(Y):
                if lag==0 and j<i:continue
                a,b=SPEC['windows'][c]
                l,r=SPEC['windows'][d]
                s=max(a,l+lag);e=min(b,r+lag)
                assert s<=e
                yield (c+d+'_'+str(lag),i,j,lag,slice(s,e+1),slice(s-lag,e+1-lag))
MOM=list(pairs())
def val(v):
    return np.array([np.sum(v[i,s,:]*v[j,u,:])/(s.stop-s.start) for nm,i,j,h,s,u in MOM])
def details(v,L,reg,method=True):
    mean=val(v);sd=[];info=[]
    for (nm,i,j,h,s,u),avg in zip(MOM,mean,strict=True):
        n=s.stop-s.start
        B=v[i,s,:].T@v[j,u,:]/n
        B=.5*(B.T+B)
        assert abs(avg-np.trace(B))<1e-18
        # Compute the sum of squares of off-diagonal entries directly to avoid cancellation.
        diag=B.diagonal().copy()
        np.fill_diagonal(B,0.)
        var=2*(np.sum(B**2)+np.sum(diag[4::5]**2))
        sd.append(np.sqrt(var))
        assert var>0
        info.append(dict(L=L,regime=reg,moment=nm,y=Y[i],x=Y[j],lag=h,n_pairs=n,first=s.start,last=s.stop-1,
             mean=avg,sd=np.sqrt(var),ratio=avg/np.sqrt(var)))
    return info,mean,np.array(sd)
def simulate(v,obs):
    random=np.random.default_rng(SPEC['testseed'])
    N=SPEC['N_MC']
    # Reuse the identical history across both L's and the two proxy specifications.
    x=2*random.integers(0,2,size=(N,J),dtype=np.int8)-1
    x=x.astype(np.float64);x[:,4::5]=random.normal(size=(N,T))
    paths=(x@v.reshape(5*T,J).T).reshape(N,5,T)
    for k,(_,i,j,h,s,u) in enumerate(MOM):
        z=(paths[:,i,s]*paths[:,j,u]).mean(axis=1)
        t=obs[k];t['draws']=N;t['mean_mc']=z.mean();t['sd_mc']=z.std(ddof=1)
        t['mc_error_sd_units']=(t['mean_mc']-t['mean'])/t['sd']*np.sqrt(N)
        t['sd_diff_rel']=t['sd_mc']/t['sd']-1
        assert abs(t['mc_error_sd_units'])<7 and abs(t['sd_diff_rel'])<.08
def profile(a,cols):
    ix=np.setdiff1d(np.arange(a.shape[1]),cols)
    z=a[:,cols];alt=a[:,ix]
    if len(ix):z=z-alt@np.linalg.lstsq(alt,z,rcond=SPEC['main_cutoff'])[0]
    return z
def structure(jac):
    s=np.linalg.svd(jac,compute_uv=False)
    ncols=jac.shape[1]
    s=np.pad(s,(0,ncols-len(s)))
    r=[int((s>s[0]*cut).sum()) for cut in SPEC['cutoffs']]
    return dict(rank4=r[0],rank6=r[1],rank8=r[2],largest=s[0],smallest=s[-1],rcond=s[-1]/s[0]),s
def main():
    tab=take('局部扰动核');check=take('局部扰动配置')
    assert len(check)==58 and check.id.nunique()==58
    settings=SPEC['parameters'];eps1,eps2=SPEC['steps']
    weights=[];scores=[];ranked=[];means=[];diagnosis=[];pairwise=[];profiles=[];svds=[];rawJ=[]
    for L in SPEC['L']:
        q=tab[tab.L==L]
        signals={(a,round(e,6)):series(part) for (a,e),part in q.groupby(['term','step'])}
        zero=signals[('center',0.)]
        for reg in SPEC['measurement']:
            cols=settings+(SPEC['extra'] if reg=='proxy' else [])
            v=observed(zero,reg)
            details0,mu,sd=details(v,L,reg)
            simulate(v,details0);means.extend(details0)
            derivatives={}
            for h in [eps1,eps2]:
                dd=[]
                for par in cols:
                    def f(sign):
                        H=signals[(par,h*sign)] if par in settings else zero
                        return val(observed(H,reg,par,sign*h))
                    dd.append((f(1)-f(-1))/(2*h))
                derivatives[h]=np.array(dd).T/sd[:,None]
            fine=derivatives[eps2];coarse=derivatives[eps1]
            for k,par in enumerate(cols):
                err=np.linalg.norm(fine[:,k]-coarse[:,k])/np.linalg.norm(fine[:,k])
                diagnosis.append(dict(L=L,regime=reg,parameter=par,rel_diff=err,
                       fine_norm=np.linalg.norm(fine[:,k]),coarse_norm=np.linalg.norm(coarse[:,k])))
                for i,(nm,*_) in enumerate(MOM):
                    rawJ.append(dict(L=L,regime=reg,parameter=par,moment=nm,
                        raw_derivative=fine[i,k]*sd[i],by_sample_sd=fine[i,k],by_sample_sd_wide=coarse[i,k]))
            for group in SPEC['nested']:
                if reg=='proxy' and 'M' not in group:continue
                mask=np.array([(Y[i] in group and Y[j] in group) for _,i,j,*_ in MOM])
                names=np.array([v[0] for v in MOM])[mask]
                meta=dict(L=L,regime=(reg if 'M' in group else 'without_M'),obs=group,
                          n_moments=int(mask.sum()),n_parameters=len(cols))
                a=fine[mask,:]
                norms=np.linalg.norm(a,axis=0)
                assert (norms>0).all()
                normalized=a/norms
                for method,x in [('sd',a),('unit_columns',normalized)]:
                    rk,s=structure(x)
                    wide=coarse[mask,:]
                    if method=='unit_columns':wide=wide/np.linalg.norm(wide,axis=0)
                    rk_wide,_=structure(wide)
                    ranked.append(dict(**meta,method=method,**rk,wide_rank6=rk_wide['rank6'],wide_rcond=rk_wide['rcond']))
                    for dim,t in enumerate(s,1):svds.append(dict(**meta,method=method,order=dim,value=t,relative=t/s[0]))
                for k,p in enumerate(cols):
                    vec=profile(normalized,[k])[:,0]
                    dist=np.linalg.norm(vec)
                    w=int(np.argmax(abs(vec)))
                    scores.append(dict(**meta,parameter=p,col_length=norms[k],fraction_unique=dist,
                        unique_length=dist*norms[k],best_single_moment=names[w],abs_max=abs(vec[w])*norms[k]))
                    for j in range(k):
                        pairwise.append(dict(**meta,x=cols[j],y=p,cosine=normalized[:,j]@normalized[:,k]))
                    for ix,n in enumerate(names):
                        weights.append(dict(**meta,parameter=p,moment=n,component=vec[ix]*norms[k]))
                for block in [(0,1,2),(0,1,2,3,4)]:
                    t=profile(normalized,list(block))
                    sv=np.linalg.svd(t,compute_uv=False)
                    sv=np.pad(sv,(0,len(block)-len(sv)))
                    profiles.append(dict(**meta,interest=' '.join(cols[z] for z in block),largest=sv[0],smallest=sv[-1],
                         n_above_cutoff=int((sv>SPEC['main_cutoff']).sum())))
    m=emit(means,'理论矩与模拟核对')
    s=emit(scores,'参数独立方向')
    r=emit(ranked,'目标矩秩')
    emit(profiles,'成本与调产条件秩');emit(rawJ,'观测矩导数')
    emit(pairwise,'参数方向夹角');emit(weights,'剩余方向分解');emit(svds,'奇异值谱')
    t=emit(diagnosis,'双步长核对')
    metrics=dict(n_config=len(check),window=T,seed=SPEC['testseed'],n_sim=SPEC['N_MC'],moments_per_group=len(MOM),
        n_state=int(check.states.sum()),strict_fail=int(check.strict_fail.sum()),domain_errors=check.domain.sum(),
        max_linear=check.linear.max(),max_portfolio=check.res_h.max(),max_nonlinear=check.max_raw.max(),
        max_step_gap=t.rel_diff.max(),n_step_bad=int((t.rel_diff>SPEC['derivative_tolerance']).sum()),
        max_error_in_mc_se=m.mc_error_sd_units.abs().max(),max_sd_error=m.sd_diff_rel.abs().max(),
        n_rank_change=int((r.rank6!=r.wide_rank6).sum()),worst_old=check.overlap_err.max())
    save(metrics,'目标矩复核')
    print(metrics)
    print(s[(s.L==3)&s.parameter.isin(['rho_m','sigma_m','adjustment_q'])].pivot(index=['obs','regime'],columns='parameter',values='fraction_unique').round(6))
if __name__=='__main__':main()
