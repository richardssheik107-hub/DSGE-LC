"""Finite sample of a linear observation map. No claim of exact or ergodic paths."""
from common import *
from scipy.linalg import toeplitz
D=CFG['design']
def vals(p):
    d=np.diff(p,axis=-1)
    a=(d[...,:-1]*d[...,1:]).sum(-1);b=(d[...,:-1]**2).sum(-1)
    return a/b,a,b
def run():
    T=D['T'];x=read('months_local');n=D['finite_history_simulations']
    emp={}
    for price in ['P','P_last','P_first']:
        for num in ['nominal','cpi','ppi']:
            y=np.log((x[price]/(1 if num=='nominal' else x[num])).to_numpy())
            emp[price+'_'+num]=float(vals(y)[0])
    put(emp,'price_moments')
    e=np.random.default_rng(D['seed']).integers(0,2,(n,T,4),dtype=np.int8)*2-1
    eps=e.reshape(n,-1).astype('float64')
    rows=[];hist=[]
    for pol,suf in [('original',''),('mean','_mean')]:
        tab=read('model_check'+suf);z=read('irf'+suf)
        for r in tab[tab.sigma==.001].itertuples():
            q=z[z.id==r.id].pivot(index='month',columns='shock',values='P_percent')
            P=q[['z_omega','z_m','z_pj','z_kappa']].values/100.
            A=np.dstack([toeplitz(p,np.r_[p[0],np.zeros(T-1)]) for p in P.T]).reshape(T,-1)
            assert abs(vals_mat(A)-r.b69)<1.e-9
            simulated=eps@A.T
            test=np.sum([np.convolve(e[0,:,j],P[:,j])[:T] for j in range(4)],axis=0)
            assert max(abs(test-simulated[0]))<1.e-13
            v,num,den=vals(simulated)
            assert np.isfinite(v).all()
            b0,b1,b2,b3,b4=np.quantile(v,[.005,.025,.50,.975,.995])
            rows.append(dict(policy=pol,id=r.id,n=n,T=T,seed=D['seed'],b=r.b69,mc_ratio=num.sum()/den.sum(),
                 avg_individual_ratio=v.mean(),mc_se=v.std(ddof=1)/np.sqrt(n),q005=b0,q025=b1,q50=b2,q975=b3,q995=b4,
                 n_ge_avg=int(np.sum(v>=emp['P_nominal'])),n_ge_end=int(np.sum(v>=emp['P_last_nominal'])),vmax=v.max(),
                 sign='unreliable anchor' if pol=='original' and r.L>3 else 'conditional only'))
            if pol=='mean' and r.L in [3,12] and r.ramp=='base' and r.share==.4:
                hist.append(pd.DataFrame(dict(id=r.id,b=v,draw=np.arange(n)+1)))
    d=write(rows,'mc_moments');write(pd.concat(hist),'mc_draws')
    print(emp)
    print(d[d.id.str.contains('^L(?:3|12)_base_.{2}_C40',regex=True) & (d.policy=='mean')].iloc[:,[1,5,6,10,11,12,14,15]].round(4).to_string(index=False))
    print('max',d[d.policy=='mean'][['q975','n_ge_avg','n_ge_end','vmax']].max())
def vals_mat(A):
    q=np.diff(A,axis=0)
    return (q[1:]*q[:-1]).sum()/(q[:-1]**2).sum()
if __name__=='__main__':run()
