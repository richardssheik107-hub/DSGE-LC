"""Conditional activation and production-price tests on #1003's matched first pair."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import dispatch_common_gate as gate
from .record import ROOT, VERIFY, read, require, digest, fingerprints, write_json

RUN, matched, ARMS, close = gate.RUN, gate.matched, gate.ARMS, gate.close
REG = ROOT / "references/lc_evidence_dispatch_restart_supply_20261231.json"
PUBLIC = VERIFY / REG.name
TEST = ROOT / "tests/test_lc_dispatch_restart_supply.py"
FILES = list(dict.fromkeys([*gate.FILES, gate.PUBLIC, REG, Path(__file__).resolve(), TEST]))
HOURS = [[1., 28/31], [1., 31/28]]
TOL, EPS = 1.e-8, 1.e-10


def signature():
    spec = read(REG)
    require(spec["id"] == 1008 and spec["root"] == RUN.D and spec["pair"] == 0 and
            tuple(spec["arms"]) == ARMS and tuple(spec["months"]) == gate.paths.TREE and
            spec["counts"] == [8, 64] and spec["hours"] == HOURS and
            (spec["band"], spec["residual"], spec["identity"]) == (gate.B, TOL, EPS),
            "Unchanged histories and thresholds")
    gate.verify(read(gate.PUBLIC))
    return RUN.canonical(fingerprints(FILES))


lines = ("sc", "mica", "salt")


def collect(t,x,v,targets,obs):
    m=t.m
    p=m.p
    a=[t.allocation(s,u) for s,u in zip(x[:4],v[:4],strict=True)]
    params={k:getattr(m,k) for k in ('k','kB','kR','b','feed0','chi','other','ded','eta','mix','shares','xi','theta','share','u','usable','cscale','slopes')}
    for k in ('alpha_q','adjustment_q','al'):
        params[k]=getattr(p,k)
    params.update(r0=m.c0.q/m.A)
    require(m.loss==.99 and m.k>0 and m.kB>0 and m.kR>0 and m.chi>0 and m.eta>1, 'Positive curvatures')
    res={}
    for j in (1,2):
        y,z,f=a[j-1:j+2]
        c=z['consumption'][:,1]
        M=p.beta/8*(c[:,None]/f['consumption'][:,1].reshape(-1,8))**p.gamma[1]
        pi=(y['consumption'][:,1].repeat(8)/c)**p.gamma[1]
        pi/=pi.reshape(-1,8).sum(1).repeat(8)
        h=x[j][:,17]
        close(np.sum((h*pi-z['q']*pi).reshape(-1,8),axis=1))
        Af=np.column_stack([f['a_'+k] for k in lines])
        A=np.column_stack([z['a_'+k] for k in lines])
        cap=lambda s:s[:,6]+s[:,9:11]@p.ramp_weights
        mf=M/cap(x[j+1]).reshape(-1,8)
        exp=lambda w,c:np.einsum('ni,nik->nk',w,c.reshape(len(w),8,-1))
        frame=dict(q=z['q'],P=z['spot'],S=z['plant_stock'],P0=y['spot'].repeat(8),q0=x[j][:,4],T=z['toll'],
           H=h,A=A,A0=x[j][:,20:23],K=cap(x[j]),cost=p.m_bar*np.exp(x[j][:,1]),
           wage=z['w'],origin=z['raw_start'],stock=z['physical'],free0=x[j][:,18],ore=z['raw_rho'],
           prob=pi,fwd=M.sum(1),E_Q=exp(M,f['q'])[:,0],E_R=exp(M,f['raw_rho']),
           E_A=exp(mf,Af),E_K=mf.sum(1),r=z['raw_rate'],dual=z['mult'],
           qband=targets[j-1,:,0],sband=targets[j-1,:,1],market=obs[j-1],S0=y['plant_stock'].repeat(8),
           X=z['picked'],out=z['gate_out'],Hplus=z['planned'],I=z['inv'])
        close(frame['E_Q']-z['planned']*M.sum(1),frame['q0']-y['q'].repeat(8),z['raw_loss'])
        for k,w in frame.items():res[str(j)+'_'+k]=w
    return {**params,**res}

def extract(lab,edition):
    _, _, display, _, _ = gate.levels(lab,edition)
    zeta = matched.pilot.quotes.archive(lab,edition)[1]
    truth = np.array([zeta[day]['close'][0][:4] for day in gate.paths.TREE])
    close(truth[:,:3]-np.array([zeta[day]['settle'][0][:3] for day in gate.paths.TREE]))
    cert = read(matched.PUBLIC)
    matched.verify(cert)
    old_path = RUN.frozen.folder(lab,RUN.D)/'verify.json'
    new_path = RUN.folder(lab)/'verify.json'
    prior = read(matched.pilot.PUBLIC)
    require(RUN.canonical([digest(RUN.frozen.folder(lab,d)/'verify.json') for d in RUN.frozen.DAYS])
            ==prior['private'] and digest(new_path)==cert['private'],'No changed address')
    old,new = read(old_path),read(new_path)
    t,x,v,key,info = RUN.frozen.inputs(lab,RUN.D,edition)
    other,X,V,key2,stamp = RUN.inputs(lab,edition)
    require(stamp==new['input'] and old['input']==info and
            np.array_equal(X[0],x[0]) and key2['layer']==key['layer']==2,'Pre-state and dates')
    _,joint = RUN.step.load(RUN.folder(lab),stamp)
    _,ded = RUN.step.load(RUN.frozen.folder(lab,RUN.D),info)
    require(joint[1]==cert['policy'] and ded[1]==old['policy'] and
            stamp['original']==cert['old'],'Same four sealed policies')
    data = {}
    with RUN.step.pre.base.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        mixed = RUN.model.Common(t)
        dual = RUN.frozen.model.Dual(t)
        frames = [(t,(x,v),old),(dual,RUN.step.read_policy(*ded),old),
                  (mixed.pool,(X,V),new),(mixed,RUN.step.read_policy(*joint),new)]
        for arm,(tree,(states,controls),entry) in zip(ARMS,frames,strict=True):
            close(states[0][:,:27]-x[0],states[1][:,:4]-x[1][:,:4],states[2][:,:4]-x[2][:,:4])
            data[arm]=collect(tree,states,controls,display,truth)
    return {arm+'_'+k:np.asarray(w) for arm,values in data.items() for k,w in values.items()}

def read_case(data,arm,j):
    return SimpleNamespace(**{key[len(arm)+1:].removeprefix(str(j)+'_'):val for key,val in data.items()
               if key.startswith(arm+'_') and not key[len(arm)+1:].startswith(str(3-j)+'_')})

def curve(a,inc,h=1.):
    """inc = delivered own marginal cost less the common material and reference processing cost."""
    K=a.K[:,None]
    v=a.other
    require(np.isfinite(h).all() and np.min(h)>0,"Positive hours")
    h=np.broadcast_to(h,a.A.shape)
    toll=a.ded*a.mix
    t=a.T[:,None]/a.ded
    upper=K+np.zeros_like(h)
    lower=t/(h*a.usable)
    if np.min(h)<=0 or np.min(upper-lower)<0:raise ValueError('Insufficient toll slots')
    mu=a.alpha_q*a.r0**a.b
    st=mu*a.b/a.r0
    fixed=mu*a.r0/(1+a.b)-mu*a.r0
    # ore Euler + net flow, unconstrained buy and positive stocks checked ex post
    intercept=np.column_stack(((a.E_R-a.kB*(a.origin+1.))/(1+a.kB/a.kR),np.zeros(len(t))))
    fee=np.r_[a.kB/(1+a.kB/a.kR)*v[:2]/a.feed0,0.]
    cost=inc[:,None]-intercept+a.slopes*a.r0
    def entry(A):
        slope=a.slopes+fee*h*A
        r=np.minimum(np.maximum(cost/slope,0.),a.usable)
        mult=np.maximum(cost-slope*a.usable,0.)
        u=t/(h*A)
        own=h*(fixed+.5*a.slopes*(a.r0**2-r*r))-h*a.usable*mult
        other=h*(fixed+.5*st*(a.r0**2-u*u))
        delta=(v*own+toll*other)/a.shares+a.cscale*(A/K)**(a.eta-1.)+a.chi*((A-a.A0)/K-a.E_A+A*a.E_K[:,None])
        return delta,r,mult
    for _ in range(47):
        A=(lower+upper)*.5
        active=entry(A)[0] < 0.
        lower=np.where(active,A,lower)
        upper=np.where(active,upper,A)
    A=.5*(lower+upper)
    f,r,mult=entry(A)
    u=A*h*v*r
    return SimpleNamespace(Q=u.sum(1)+a.T,own=u,A=A,r=r,mult=mult,f=f)

def price(a,inc,q,H):
    cost=a.alpha_q*a.r0**a.b+a.cost+inc
    rush=np.maximum(a.share*(q-a.stock)-(1.-a.share)*.99*a.free0,0.)
    dispatch=a.u*a.share*rush
    mix=-a.theta*a.xi*(a.T-a.theta*q)
    adjust=a.adjustment_q*((1.+a.fwd)*q-a.q0-a.E_Q)
    return cost+dispatch+mix+a.wage/a.al+adjust+a.k*(q-H)

def inverse(a,q,h=1.):
    lo,hi=np.full_like(q,-3.),np.full_like(q,5.)
    for _ in range(48):
        inc=(lo+hi)*.5
        low=curve(a,inc,h).Q<q
        lo=np.where(low,inc,lo)
        hi=np.where(low,hi,inc)
    inc=.5*(lo+hi)
    result=curve(a,inc,h)
    close(result.Q-q)
    require(np.min(result.A)>0,"Strictly positive operation")
    result.price=price(a,inc,q,a.H)
    result.flex=price(a,inc,q,q)
    result.buy=1+(a.E_R-a.kB*(a.origin+1-result.own[:,:2]/a.feed0))/(a.kR+a.kB)
    result.store=1+a.origin+result.buy-result.own[:,:2]/a.feed0
    if min(result.buy.min(),result.store.min(),result.r.min())<=0:raise ValueError('Restricted ore or process')
    result.inc=inc
    return result

def group(a):
    return a.reshape(-1,8)


def range_pair(x):
    require(np.isfinite(x).all(), "Non-finite margin")
    return [float(np.min(x)),float(np.max(x))]


def time_certificate(a, h):
    """For e=h*activity, F'(e/h)/h is decreasing in h on this domain."""
    floor=a.T/(a.ded*a.usable*max(1.,h))
    v=2*floor[:,None]*(1/a.K+a.E_K)[:,None]-a.A0/a.K[:,None]-a.E_A
    require(np.min(v)>0, "Time order not established")
    return float(np.min(v))


def family(a,j,p,q,h,cost):
    # Necessary bounds only. Never require siblings to match the observed history.
    high = j==2
    envelope=np.maximum if high else np.minimum
    edge=np.max if high else np.min
    easiest=np.min if high else np.max
    cap=envelope(p,edge(group(a.P),axis=1).repeat(8))
    req=a.H+(cost.price-p)/a.k
    goal=easiest(group(req),axis=1).repeat(8)
    require(np.min(goal)>0,'Positive candidate plan boundary')
    # At least one child has Q>=plan (March) or Q<=plan (February).
    # Use respectively a zero rush cost or an upper bound on this marginal charge.
    rush=0. if high else a.u*a.share**2*goal
    inc=(cap-a.alpha_q*a.r0**a.b-a.cost-rush+a.theta*a.xi*(a.T-a.theta*goal)
         -a.wage/a.al-a.adjustment_q*((1.+a.fwd)*goal-a.q0-a.E_Q))
    z=curve(a,inc,h)
    gap=(goal-z.Q if high else z.Q-goal)/a.q0
    return dict(plan_per_previous=range_pair(goal/a.q0), relaxed_gap=range_pair(gap),
                parents_rejected=int((group(gap)>TOL).all(1).sum()))


def at_hours(a,j,h):
    """February: largest target Q and smallest price. March: opposite corner."""
    time_order=time_certificate(a,h)
    q=a.q0*a.qband[2-j]
    p=a.P0*np.exp(a.market[0]+(gate.B if j==2 else -gate.B))
    s=a.S0*a.sband[j-1]
    require(np.min(s-a.S+a.I)>0 and np.min(q+.99*a.S0-s-a.X)>0,
            'Fixed paid and reserved batches; positive flexible shipments')
    b=SimpleNamespace(**dict(vars(a),stock=s-(a.S-a.stock)))
    r=inverse(b,q,h)
    # Interior activity at the diagnostic endpoint. Own volume can bind.
    close(r.f)
    require(np.max(r.A-b.K[:,None])<0 and np.min(r.A*h*b.usable*b.ded-b.T[:,None])>0,
            'Check interior activation and dedicated slots')
    sign=1 if j==2 else -1
    margin=sign*(r.price-p)/b.P0
    zero=sign*(r.flex-p)/b.P0
    return dict(hours=h, order_floor=time_order, fixed_gap=range_pair(margin),
                fixed_rejected=int((margin>TOL).sum()), no_deviation_gap=range_pair(zero),
                no_deviation_rejected=int((zero>TOL).sum()),
                all_three_own_binding=int((r.mult>TOL).all(1).sum()),
                plan=family(b,j,p,q,h,r))


def report(inputs):
    out={}
    for arm in ARMS:
        reports=[]
        for j in (1,2):
            a=read_case(inputs,arm,j)
            orig=inverse(a,a.q)
            peak=max(float(abs(z).max()) for z in
                     (orig.price-a.P,orig.A-a.A,orig.r-a.r,orig.mult-a.dual[:,:3],
                      a.kR*(orig.buy-1)-a.ore))
            close(peak, np.ptp(group(a.H),axis=1), np.ptp(group(a.P0),axis=1),
                  np.ptp(group(a.q0),axis=1))
            require(np.min(a.prob)>0 and np.all(a.free0>=-EPS),'Positive producer weights')
            reports.append(dict(n=len(a.P),origin=peak,
                                time=[at_hours(a,j,h) for h in HOURS[j-1]]))
        out[arm]=reports
    return out


def publication(out):
    # Keep even the two hours cases from jointly identifying a survey endpoint.
    groups={}
    for arm,rows in out["arms"].items():
        public=[]
        for row in rows:
            cases=[]
            for t in row["time"]:
                case={k:t[k] for k in ("hours","fixed_rejected","no_deviation_rejected",
                                        "all_three_own_binding")}
                case["plan"]={"parents_rejected":t["plan"]["parents_rejected"]}
                case["ordered"]=bool(t["order_floor"]>0)
                lo,hi=t["plan"]["plan_per_previous"]
                require(0<lo<=hi and np.isfinite(hi),"Positive plan range")
                for k in ("fixed","no_deviation"):
                    p,q=t[k+"_gap"]
                    count=t[k+"_rejected"]
                    require(p<=q and (p>TOL)==(count==row["n"]) and (q>TOL)==(count>0),
                            "Sign count")
                p,q=t["plan"]["relaxed_gap"]
                require(p<=q and (p>TOL)==(case["plan"]["parents_rejected"]==row["n"]//8),
                        "Parent exclusion")
                cases.append(case)
            public.append(dict(n=row["n"],origin=row["origin"],time=cases))
        groups[arm]=public
    return dict(id=out["id"],code=out["code"],arms=groups)


def examine(lab,ed):
    mark=signature()
    data=extract(lab,ed)
    answer=report(data)
    require(signature()==mark,'Unchanged code')
    return dict(id=1008,code=mark,arms=answer)

def verify(o):
    require(o['id']==1008 and o['code']==signature() and tuple(o['arms'])==ARMS,
            'Signed policies in original order')
    for arm,rows in o['arms'].items():
        require(len(rows)==2,'Two diagnostic months')
        for j,row in enumerate(rows):
            n=8**(j+1)
            require(row['n']==n and 0<=row['origin']<=EPS and len(row['time'])==2,'Coverage')
            for k,t in enumerate(row['time']):
                require(set(t)=={"hours","fixed_rejected","no_deviation_rejected",
                                 "all_three_own_binding","plan","ordered"} and
                        t["hours"]==HOURS[j][k] and t["ordered"] is True,"Time order")
                for name in ('fixed','no_deviation'):
                    require(0<=t[name+"_rejected"]<=n, "Slot count")
                plan=t["plan"]
                require(set(plan)=={"parents_rejected"} and
                        0<=plan["parents_rejected"]<=n//8,"Shared plan count")
                require(0<=t['all_three_own_binding']<=n,'Operating slots')
                if j==1:
                    require(plan['parents_rejected']==n//8 and t['fixed_rejected']==t['no_deviation_rejected']==n,
                            'March conditional exclusions')
                    if k==0:
                        require(t['all_three_own_binding']==64,'March target slot switch')
                elif k==0:
                    require(t['fixed_rejected']==8 and
                            (t['no_deviation_rejected']==8)==(arm in ('original','dual')),
                            'February partial counterexample')
    return True


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    if args.lab:
        output=examine(args.lab,'A')
        require(output==examine(args.lab,'B'),'Both input archives')
        output=publication(output)
    else:
        output=read(PUBLIC)
    verify(output)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'Only newly verified summaries')
        write_json(PUBLIC,output)
    require(output==read(PUBLIC),'Frozen summary')
    print('1008 verified',tuple(output['arms']))
