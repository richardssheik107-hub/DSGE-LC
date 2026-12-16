"""Deterministic price-taking, finite returning deviations of producer I. No re-optimization of prices.
For the hard test let Q/K stay fixed; this eliminates nonlinear load curvature exactly, even in levels.
All borrowing, payouts, queues, cashflows and terminal conditions are verified in levels.
"""
from common import *
from model_tests import setup,D
from model.dsge.steady_state import solve_anchor
from model.dsge.economy import effective_capacity
from scipy.linalg import null_space,eigh, toeplitz
from scipy.optimize import minimize_scalar
from dataclasses import replace
def spectrum(p,n=240):
    a=np.arange(1,p.construction_lag)
    z=np.power(p.beta,.5*a)
    grid=np.arange(0,np.pi+.00005,.0001)
    def f(x):return p.chi_j+2*p.congestion*np.sum(z*np.cos(a*x))
    y=p.chi_j+2*p.congestion*(np.cos(grid[:,None]*a)@z)
    j=np.argmin(y)
    ss=minimize_scalar(f,bounds=(max(0,grid[j]-.0002),min(np.pi,grid[j]+.0002)),method='bounded')
    return min(ss.fun,f(np.pi),f(0)),ss.x
def makepath(n,p,u):
    L=p.construction_lag;R=p.ramp_length
    nt=n+L+R+3
    tau=np.arange(nt);t=np.arange(n)
    # Finite support J_0,...,J_{n-1}, weighted x_t=beta^(t/2) dJ_t
    lag=tau[:,None]-t-L
    g=np.r_[p.ramp_weights,np.ones(nt+1)]
    kd=np.where(lag>=0,g[np.maximum(lag,0)]*(1-p.depreciation)**np.maximum(lag,0),0)
    factor=p.beta**(.5*(tau[:,None]-t))
    fd=kd*factor
    ad=u*(kd-np.vstack([np.zeros(n),kd[:-1]]))*factor
    h=toeplitz(np.r_[p.chi_j,p.congestion*p.beta**(.5*np.arange(1,L)),np.zeros(n-L)])
    # Once all cohorts are mature, one scalar terminal K restriction kills the entire tail.
    N=null_space(fd[-1][None,:])
    assert N.shape==(n,n-1)
    H=h+p.adjustment_q*(ad.T@ad)
    val,vec=eigh(N.T@H@N,subset_by_index=[0,0])
    direction=(N@vec[:,0])*p.beta**(-.5*t)
    direction/=np.max(abs(direction))
    if direction[np.argmax(abs(direction))]<0:direction*=-1
    return eigmin(h),eigmin(H),val[0],np.r_[direction,np.zeros(nt-n)],kd@direction
def eigmin(a):return float(eigh(a,subset_by_index=[0,0],eigvals_only=True)[0])
def deviation(c,p,a,d,k,frac,save):
    # Independently reconstruct physical queues from levels and solve the owner's bond budget.
    from collections import deque
    s,x=a['state'],a['choice'];K=effective_capacity(s,p);u=x.q/K
    beta=p.beta;L=p.construction_lag;R=p.ramp_length;d0=p.depreciation
    j0=x.investment;q0=x.q;b0=x.next_bonds[1];c0=x.consumption[1]
    B=deque(s.construction);Z=np.array(s.ramp);M=s.mature
    oldq=q0;debt=b0;series=[];discrep=[];identity=[]
    for t,j in enumerate(j0*(1+frac*d)):
        ke=M+np.dot(Z,p.ramp_weights);q=u*ke;xi=sum(B)
        cq=p.m_bar*q+p.alpha_q/(1+p.nu_q)*q**(1+p.nu_q)/ke**p.nu_q+p.adjustment_q/2*(q-oldq)**2
        cj=p.pj_bar*j+p.chi_j/2*j*j+p.congestion*j*xi
        earned=x.spot*q-x.wage*q/p.al-cq-cj
        if t<len(d)-1:
            cons=c0;newb=(debt+earned-cons)/beta
        else:
            newb=b0;cons=debt+earned-beta*newb
        budget=(debt+earned)-(cons+beta*newb)
        # exact profit loss, computed a second way without subtracting almost equal utilities
        delta=j-j0;db=xi-(L-1)*j0
        quad=.5*p.chi_j*delta**2+p.congestion*delta*db+.5*p.adjustment_q*(q-oldq)**2
        v=p.alpha_q*p.nu_q/(1+p.nu_q)*u**(1+p.nu_q)
        lin=v*(ke-K)-(p.pj_bar+p.chi_j*j0+p.congestion*(L-1)*j0)*delta-p.congestion*j0*db
        identity.append((beta**t*lin,beta**t*quad))
        discrep.append(abs(ke-K-j0*frac*k[t]))
        series.append(dict(case=c,frac=frac,t=t,J=j,X=xi,K=ke,Q=q,slack=ke-q,bond=newb,cons=cons,
                         change_J=delta,change_K=ke-K,change_c=cons-c0,profit=earned,budget_gap=budget,
                         linear_pv=beta**t*lin,quadratic_pv=beta**t*quad))
        coming=B.popleft() if L>1 else j
        if L>1:B.append(j)
        M=(1-d0)*(M+Z[-1]) if R else (1-d0)*M+coming
        if R:Z=np.r_[coming,(1-d0)*Z[:-1]]
        debt=newb;oldq=q
    final=max(abs(oldq-q0),abs(M-s.mature),abs(debt-b0),np.max(np.abs(np.r_[0,np.array(B)-s.construction,Z-s.ramp])))
    df=pd.DataFrame(series)
    linear,quad=np.sum(identity,axis=0)
    truePV=beta**(len(d)-1)*(cons-c0)
    assert max(discrep)<2e-13 and final<1e-12
    assert max(abs(linear),abs(truePV+quad),abs(df.budget_gap).max())<1e-12
    assert df.J.min()>0 and df.Q.min()>0 and df.slack.min()>0 and df.bond.min()>p.debt_floors[1] and df.cons.min()>0
    if save:write(df,'deviation_'+c)
    return dict(case=c,n_return=len(d),fraction=frac,anchor_j=j0,anchor_c=c0,terminal_delta=cons-c0,
          pv_consumption_gain=truePV,independent_pv=-quad,pv_linear=linear,terminal_err=final,
          budget_err=abs(df.budget_gap).max(),min_bond=df.bond.min(),min_slack=df.slack.min(),min_c=df.cons.min(),
          min_j=df.J.min(),min_q=df.Q.min(),min_bond_slack=df.bond.min()-p.debt_floors[1],K_err=max(discrep))
def run(policy='original',lags=None,ramps=None,shares=None):
    results=[];paths=[]
    for L in lags or D['construction']:
        for r in ramps or D['ramp']:
            for sh in shares or D['purchase_shares']:
                if sh!=.4 and (L not in [3,12] or r!='base'):continue
                p=setup(dict(L=L,ramp=r,rho=.75,share=sh,sigma=.001))
                if policy=='mean':p=replace(p,congestion=.05*2/(L-1))
                label=f"L{L}_{r}_C{int(sh*100)}_{policy}"
                try:
                    a=solve_anchor(p);x=a['choice'];K=effective_capacity(a['state'],p);u=x.q/K
                except Exception as e:
                    results.append(dict(case=label,L=L,ramp=r,share=sh,reason=str(e))); continue
                sym_min,freq=spectrum(p)
                for n in D['curvature_lengths']:
                    v,v2,val,d,k=makepath(n,p,u)
                    results.append(dict(case=label,L=L,ramp=r,share=sh,omega=p.congestion,n=n,anchor_K=K,utilization=u,
                       primitive_min=v,joint_unrestricted=v2,returning_min=val,spectral_min_approx=sym_min,frequency=freq,
                       lower_bound=p.chi_j-2*p.congestion*sum(p.beta**(.5*np.arange(1,L))),negative_returning=val<-1.e-8))
                    if n==120:
                        for f in [.01,-.01,.005,.0025]:
                            out=deviation(label,p,a,d,k,f,f==.01)
                            paths.append(out)
    table=write(results,'curvature_'+policy)
    write(paths,'cash_check_'+policy)
    print(table[(table.n==120)&(table.share==.4)][['case','primitive_min','returning_min','lower_bound']].round(6).to_string(index=False))
if __name__=='__main__':run()
