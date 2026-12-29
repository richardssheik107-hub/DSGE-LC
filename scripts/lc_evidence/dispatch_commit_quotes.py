"""#796. One common realized first branch and all eight one-month successors."""
from pathlib import Path

import numpy as np

from . import dispatch_commit_planes as planes, dispatch_commit_quote_order as direct
from .record import require


old = planes.old
prev = planes.prior.check
mod = prev.floor.mod
FILES = list(dict.fromkeys([*planes.FILES,*direct.FILES,Path(__file__).resolve()]))
D = 50
BASIS = np.eye(D)
C = BASIS[-1]
HEAD = BASIS[[*range(14),D-1]]
FLEX = BASIS[14:22]
P,FORWARD = BASIS[22:24]
LATER = BASIS[24:32]
U = BASIS[32:41]
V = BASIS[41:49]
T = 1.e-8
NAMES = ('market','holding','order','investor')


def prices(z,r,s,t,truth):
    lo,hi,_,_ = old.cap.market._log_band(truth)
    pmin,pmax = z['P']*np.exp([lo[0,0],hi[0,0]])
    bmin,bmax = np.exp([lo[0,3],hi[0,3]])
    l,h = np.exp([lo[1,0],hi[1,0]])
    hI,hD,hF = r['h1'][s]
    require(r['volume']-hI>T and r['volume']+hD>T and r['volume']-abs(hF)>T,
            'I can buy, D can sell, investor interior')
    mass = r['prob2'][s,:,None]*r['M2'][s,:,1:]
    require((mass>0.).all() and
        np.max(abs(mass[:,0]-z['prob1'][s]*z['M_I1'][s]))<1.e-12 and
        np.max(abs(mass[:,1]-z['prob1'][s]*z['M_D1'][s]))<1.e-12,'Signs and successor kernels')
    I,Dw,Fin = (mass/mass.sum(0)).T
    rows = np.vstack((pmin*C-P,P-pmax*C,bmin*P-FORWARD,FORWARD-bmax*P,
                      l*P-LATER[t],LATER[t]-h*P,-LATER,
                      I@LATER-FORWARD-T*C,FORWARD-Dw@LATER-T*C))
    final = np.vstack((Fin@LATER-FORWARD-T*C,FORWARD-Fin@LATER-T*C))
    # Even a counterfactual branch is subject to the producer's mean
    # valuation. Set all other prices to zero for this generous upper bound.
    ph = (pmax*bmax+T)/I
    ph[t] = min(ph[t],h*pmax)
    pl = np.zeros(8)
    pl[t] = l*pmin
    return rows,final,lo,hi,pl,ph


def hinges(X,low,high):
    require((high>low).all(),'Positive hinge domains')
    return mod.positive(U,X,low,high)


def revenue(z,s,pl,ph,fl,fh):
    """Product rectangle inequalities, plus supports and upper secant of the fee."""
    k,star = z['flex_k'],z['flex_star']
    require((fh>=fl).all() and (ph>=pl).all() and min(fl.min(),pl.min(),k,star)>=0.,
            'Closed revenue rectangles')
    def bottom(p,f):
        return p[:,None]*FLEX+f[:,None]*(LATER-p[:,None]*C)
    scale = z['alpha_c']/z['alpha_s']/z['picked2'][s]
    value = V/scale[:,None]
    fixed = z['flex2'][s]
    out = []
    for side in (bottom(pl,fl),bottom(ph,fh)):
        out.append(side-value)
        for u in (np.maximum(star,fixed),np.maximum(star,fh),np.full(8,star)):
            out.append(side+k*((2.*u-star)[:,None]*FLEX-(u*u)[:,None]*C)-value)
    top = k*np.maximum(fh-star,0.)[:,None]*FLEX
    for cap in (bottom(ph,fl),bottom(pl,fh)):
        out.append(value-cap-top)
    return np.vstack(out)


def construct(entry,r,ab,i,s,t):
    (raw,panel,box,quotes,truth,_) = entry
    z = old.item(raw,i)
    first,second = (old.item(panel[k],i) for k in ('first','second'))
    physical = old.pair.system(first,second,box,'installed',True,s)(t)@HEAD
    actual = old.cap.box_rows(old.item(quotes,i*8+s),truth,t)@HEAD
    p,final,lo,hi,pl,ph = prices(z,r,s,t,truth)
    scale = z['Q']
    flow = scale*(prev.flows(first,second,s,t)@HEAD)
    f = flow[0]
    a,d,u,k = (z[b] for b in ('loss','share','u','k_stock'))
    I = z['free1'][s]*C+scale*HEAD[1]
    J = a*I+scale*HEAD[6:14]-z['batch2'][s,:,None]*C-FLEX
    floor = z['free2'][s]-scale*second['free_floor'][s]
    require(floor.min()>-1.e-10,'Protected second inventory')
    ids = [s,*range(8+s*8,16+s*8)]
    intercept,slope = [v[:,ids] for v in ab]
    receipts = np.vstack((f,FLEX))
    price = np.vstack((P,LATER))
    needed = (intercept[:,:,None]*C-slope[:,:,None]*price-receipts).reshape(-1,D)
    # Use the same opening S and both physical log closure bounds for the first stock.
    fixed = z['held1'][s]+z['reserve1'][s]
    start = z['stock']
    il = max(0.,start*np.exp(lo[0,2])-fixed-1.e-10)
    ih = start*np.exp(hi[0,2])-fixed+1.e-10
    require(ih>=il and ph[t]>=pl[t],'A surviving physical log history')
    # Upper and lower boxes are outer analytic implications only.
    f1h = a*z['free']+scale*np.exp(hi[0,1])-z['batch1'][s]-il+1.e-10
    fh = a*ih+scale*(second['installed'][s].sum(1)+second['toll'][s])-z['batch2'][s]-floor+1.e-10
    fh[t] = min(fh[t],a*ih+scale*np.exp(hi[0,1]+hi[1,1])-z['batch2'][s,t]-floor[t]+1.e-10)
    require(min(fh.min(),f1h)>=0.,'Original shipment support')
    # At some price bounds the implied lower receipt itself is infeasible.
    # Use zero for all product rectangles; the market rows enforce actual support.
    H = np.r_[f1h,fh]
    match = flow[1]-FLEX[t]
    market = np.vstack((physical,actual,p,-receipts,receipts-H[:,None]*C,needed,
                        match,-match,floor[:,None]*C-J,il*C-I,I-ih*C))
    lots = np.r_[z['q_point1'][s],z['q_point2'][s]]
    X = u*(d*(receipts+lots[:,None]*C)-a*np.vstack((z['free']*C,np.tile(I,(8,1)))))
    low = u*(d*lots-a*np.r_[z['free'],np.full(8,ih)])-1.e-10
    high = u*(d*(lots+H)-a*np.r_[z['free'],np.full(8,il)])+1.e-10
    fee = np.r_[z['charge1'][s]-.5*r['material1'][s],z['charge2'][s]-.5*r['material2'][s]]
    positive = np.vstack((d*U-price,d*U-price-fee[:,None]*C))
    m = z['prob1'][s]*z['M_I1'][s]
    g = P-d*U[0]+z['storage_linear']*C+z['storage_quadratic']*I+k*(I-z['free']*C)
    g -= m@(a*(LATER+(1.-d)*U[1:])+k*(J-I))
    tol = T*min(1.,z['pref'])
    interior = bool(il>T*max(1.,z['qref']))
    owner = np.vstack((hinges(X,low,high),positive,-g-tol*C))
    if interior:
        owner = np.vstack((owner,g-tol*C))
    ell,e = z['late'],z['advance_share']
    w = z['prob1'][s]*z['M_D1'][s]
    cost = direct.children.changes(z)
    base = mod.base.order._value(z,z['flex2'],'2')[s]
    h = cost['constant'][s]*C+cost['U1'][s]*(U[0]-z['U1'][s]*C)
    h += cost['U2'][s]@(U[1:]-z['U2'][s,:,None]*C)+cost['V2'][s]@(V-base[:,None]*C)
    h += (1.-ell)*e/a*(P-z['P1'][s]*C)
    h += ((1.-ell)*(1.-e)+ell*e/a)*(w@(LATER-z['P2'][s,:,None]*C))
    buyer = np.vstack((revenue(z,s,pl,ph,np.zeros(8),fh),
                        h-cost['tol'][s]*C,-h-cost['tol'][s]*C))
    return dict(blocks=(market,owner,buyer,final),first=f,I=I,J=J,z=z,s=s,t=t,g=g,H=h,
                truth=truth,interior=interior)


def exact(b,x):
    z,s = b['z'],b['s']
    p1,p2 = P@x,LATER@x
    f1,f2 = b['first']@x,FLEX@x
    I,J = b['I']@x,b['J']@x
    true = direct.replay(z,s,p1,p2,f1,f2,I,J)
    y = x.copy()
    y[32:41] = np.r_[true['U1'],true['U2']]
    y[41:49] = true['V2']
    err = max(abs(b[k]@y-true[k]) for k in ('g','H'))
    require(err<1.e-9,'Independent seller and order repricing')
    return dict(difference=float(err),owner=float(true['g']),order=float(true['H']),
                excess=float(np.max(np.vstack(b['blocks'])@y)),min_flow=float(min(f1,f2.min())))
