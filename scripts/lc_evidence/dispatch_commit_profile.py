"""#797. Construct actual, positive conditional price and shipment histories."""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from . import (dispatch_commit_markets as market, dispatch_commit_labor as labor,
               dispatch_commit_outlays as audit)
from .record import ROOT,read,require


REG = ROOT/'references/lc_evidence_dispatch_commit_profiler_20261229.json'
run = market.run
core = run.core
old = run.old
FILES = list(dict.fromkeys([*market.FILES,market.PUBLIC,*labor.FILES,*audit.FILES,
                            REG,Path(__file__).resolve()]))
T = 1.e-8
D = 34
B = np.eye(D)
E = B[-1]
RESERVE = B[-2]


def make(entry,r,ab,i,s,t):
    b = core.construct(entry,r,ab,i,s,t)
    require(b['interior'],'Positive I implied on all #796 survivors')
    z = b['z']
    raw,panel,box,quotes,obs,known = entry
    first,second = (old.item(panel[k],i) for k in ('first','second'))
    a,d,u,k,q = (z[h] for h in ('loss','share','u','k_stock','Q'))
    f2 = core.prev.flows(first,second,s,t)[1]
    # Eliminate the selected shipment identity. Its slot holds the first plan.
    trans = np.zeros((50,D))
    trans[:32] = B[:32]
    trans[-1] = E
    trans[14+t] = q*(f2@trans[[*range(14),-1]])
    P = np.vstack((core.P,core.LATER))@trans
    f = np.vstack((b['first'],core.FLEX))@trans
    I = np.vstack((b['I'],b['J']))@trans
    Q = q*B[5:14]
    plan = np.vstack((B[14+t],second['w'][s]@Q[1:]))
    lo,hi = old.pair.first_range(first,'installed',True)
    anchor = first['w'][s]*Q[0]
    L = np.vstack((box[0][6]*q*B[0],anchor+lo[s]*q*E))
    R = np.vstack((box[1][6]*q*B[0],anchor+hi[s]*q*E))
    hard = np.vstack((b['blocks'][0]@trans,L-plan[0],plan[0]-R))
    # The 33 revenue supports guide the LP, exact spending is used in the
    # search. Verify every support on the result. Keep the other rows.
    prior_rows = len(hard)-4-12-9*len(core.planes.COEF)
    require(prior_rows>0 and np.max(abs(hard[-16:-14]))<1.e-12,'Selected flow eliminated')
    linear = np.vstack((hard[:prior_rows],hard[-14:],
                        2.*T*E-P,2.*T*E-f,2.*T*E-Q))
    wt = r['prob2'][s]*r['M2'][s,:,3]
    value = wt@P[1:]/wt.sum()-B[23]
    params = core.prev.ces.parameters(r,first,second)
    ix = [s,*range(8+s*8,16+s*8)]
    p = {j:v[ix] if np.shape(v)==(72,) else v for j,v in params.items()}
    def line(h):
        return np.r_[r[h+'1'][s],r[h+'2'][s]]
    entering = np.vstack((z['free']*E,np.tile(I[0],(8,1))))
    previous = np.vstack((q*E,np.tile(Q[0],(8,1))))
    cost = np.vstack((Q-previous,Q-np.repeat(plan,[1,8],axis=0),I,I-entering,
                      line('toll')[:,None]*E-r['theta']*Q))
    rate = np.repeat([r[j] for j in
           ('adjustment_q','k_plan','storage_quadratic','k_stock','xi')],9)
    urgent = d*(f+line('q_point')[:,None]*E)-a*entering
    fee = line('charge')-.5*line('material')
    coefficients = core.direct.children.changes(z)
    ell,e = z['late'],z['advance_share']
    w = z['prob1'][s]*z['M_D1'][s]
    m = z['prob1'][s]*z['M_I1'][s]
    # G and H are affine in U and V. Evaluate both at the same receipts.
    g = (P[0]+r['storage_linear']*E+r['storage_quadratic']*I[0]+k*(I[0]-z['free']*E)
          -m@(a*P[1:]+k*(I[1:]-I[0])))
    U0 = line('U')
    GU = np.r_[-d,-a*(1.-d)*m]
    HU = np.r_[coefficients['U1'][s],coefficients['U2'][s]]
    HV = coefficients['V2'][s]
    V0 = core.mod.base.order._value(z,z['flex2'],'2')[s]
    h = ((coefficients['constant'][s]-HU@U0-HV@V0)*E+
         (1.-ell)*e/a*(P[0]-z['P1'][s]*E)+
         ((1.-ell)*(1.-e)+ell*e/a)*(w@(P[1:]-z['P2'][s,:,None]*E)))
    scale = z['alpha_c']/z['alpha_s']/z['picked2'][s]
    return dict(b=b,r=r,s=s,t=t,P=P,f=f,Q=Q,I=I,H=plan,L=L,R=R,W=value,p=p,
                linear=linear,hard=hard,trans=trans,cost=cost,rate=rate,urgent=urgent,
                fee=fee,GU=GU,HU=HU,HV=HV,g=g,h=h,scale=scale,coeff=coefficients)


def initial(c,w):
    x = np.r_[w[:32],0.,1.]
    x[14+c['t']] = .5*((c['L']@x).max()+(c['R']@x).min())
    return x


def residual(c,x):
    # Use model levels. All nonlinear outputs have hand-coded derivatives.
    p,r = c['p'],c['r']
    P,F,Q = [c[key] for key in ('P','f','Q')]
    price,f,q = (v@x for v in (P,F,Q))
    # Out-of-domain iterates are never accepted. Static extension here is
    # used only for a finite objective if the line search crosses zero.
    pp,ff,qq = (np.maximum(y,1.e-10) for y in (price,f,q))
    level,dP,df,dQ = labor.labor(p,pp,ff,qq)
    slope = (dP*(price>1.e-10))[:,None]*P+(df*(f>1.e-10))[:,None]*F+(dQ*(q>1.e-10))[:,None]*Q
    rush = np.maximum(c['urgent']@x,0.)
    U = r['u']*rush
    du = (r['u']*(rush>0.))[:,None]*c['urgent']
    over = np.maximum(f-p['star'],0.)
    price_f = price+p['k']*over
    V = c['scale']*price_f[1:]*f[1:]
    dv = c['scale'][:,None]*(f[1:,None]*P[1:]+
         (price_f[1:]+p['k']*(over[1:]>0.)*f[1:])[:,None]*F[1:])
    A = c['cost']
    gap = A@x
    cost = .5*(c['rate']*gap**2).reshape(5,9).sum(0)+r['storage_linear']*(c['I']@x)
    dm = ((c['rate']*gap)[:,None]*A).reshape(5,9,D).sum(0)+r['storage_linear']*c['I']
    net = level-p['per']*q-p['base']-.5*p['k']*over**2-.5*r['u']*rush**2-cost
    dn = slope-p['per'][:,None]*Q-p['k']*over[:,None]*F-U[:,None]*c['urgent']-dm
    eq = np.array([c['g']@x+c['GU']@U,c['h']@x+c['HU']@U+c['HV']@V,c['W']@x])
    de = np.vstack((c['g']+c['GU']@du,c['h']+c['HU']@du+c['HV']@dv,c['W']))
    spot = price-r['share']*U
    fee = spot+c['fee']
    ds = P-r['share']*du
    bound = np.concatenate((net-x[-2],spot-2.*T,fee-2.*T))
    return eq,de,bound,np.vstack((dn-RESERVE,ds,ds)),net


def optimize(c,x):
    x = x.copy()
    x[-2] = residual(c,x)[-1].min()
    A = c['linear']
    A = A[np.any(abs(A[:,:-1])>1.e-13,axis=1)]
    state = {}
    def calc(y):
        if 'y' not in state or not np.array_equal(y,state['y']):
            state.update(y=y.copy(),data=residual(c,np.r_[y,1.]))
        return state['data']
    guards = [dict(type='eq',fun=lambda y:calc(y)[0],jac=lambda y:calc(y)[1][:,:-1]),
              dict(type='ineq',fun=lambda y:np.r_[calc(y)[2],-A[:,:-1]@y-A[:,-1]],
                   jac=lambda y:np.vstack((calc(y)[3][:,:-1],-A[:,:-1])))]
    result = minimize(lambda y:-y[-1],x[:-1],method='SLSQP',jac=lambda y:-RESERVE[:-1],
                      constraints=guards,options=dict(ftol=1.e-11,maxiter=120))
    return np.r_[result.x,1.],dict(status=int(result.status),success=bool(result.success),
                       message=str(result.message),nit=int(result.nit),nfev=int(result.nfev))
