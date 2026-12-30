"""Fixed-price-sign histories, ordered receipts and conditional seller flows in #1002."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from . import (dispatch_common_trial as matched, dispatch_support_endpoints as source,
               dispatch_support_february as paths)
from .record import ROOT,VERIFY,digest,require,read,write_json,fingerprints

REG = ROOT/'references/lc_evidence_dispatch_common_gate_20261230.json'
PUBLIC = VERIFY/REG.name
RUN = matched.run
ARMS = matched.ARMS
FILES = list(dict.fromkeys([*matched.FILES,matched.PUBLIC,*source.FILES,*paths.FILES,REG,
                            Path(__file__).resolve()]))
A,B,T,E = .99,.01,1.e-8,1.e-10


def signature():
    o = read(REG)
    require((o['id'],o['pilot'],o['paired'],o['root'],o['pair'],o['addresses'],
             o['band'],o['identity'],o['price_sign'],o['survival'])==
            (1003,1002,997,RUN.D,0,64,B,E,0,A),'Same matched histories')
    return RUN.canonical(fingerprints(FILES))


def extrema(v):
    require(np.isfinite(v).all() and np.size(v)>0,'Nonempty finite comparison')
    return [float(np.min(v)),float(np.max(v))]


def close(*args):
    require(max(float(np.max(np.abs(x))) for x in args)<=E,'Reconciliation of the two stock accounts')


def calendar(r_range,bands):
    """S_Jan/Q_Jan and Feb-Mar ratios. Linear-fractional in each argument separately."""
    b = np.array(bands)
    require(b.shape==(2,2,2) and np.isfinite(b).all() and
            0<r_range[0]<=r_range[1] and (b>0).all() and (b[:,0]<=b[:,1]).all(),
            'Positive ratios in chronological order')
    v = []
    for r,u,t,q,h in product(r_range,b[0,:,0],b[0,:,1],b[1,:,0],b[1,:,1]):
        feb = u+(A-t)*r
        march = q*u+(A-h)*t*r
        require(min(feb,march)>0.,'Physical flows positive at every endpoint')
        v.append(march/feb)
    return extrema(v)


def direct(p):
    # A single February observation is reused in both flows, even at rounding endpoints.
    def endpoints(z):
        return z[0]-z[1],z[0]+z[1]
    ratio = []
    for s1,s2,s3,q2,q3 in product(*map(endpoints,[p[0,1,0],p[0,1,1],p[1,1,1],p[0,0,1],p[1,0,1]])):
        denominator = q2+A*s1-s2
        require(denominator>0.,'Positive February flow at each printed endpoint')
        ratio.append((q3+A*s2-s3)/denominator)
    return extrema(ratio)


def levels(lab,ed):
    signed = paths.home(lab)/'inputs.npz'
    receipt = read(signed.with_suffix('.json'))
    require(receipt['code']==paths.signature() and receipt['archive']==digest(signed),
            'Prior input seal')
    with np.load(signed,allow_pickle=False) as a:
        display = a['display'][:2].copy()
    data = source.printed.levels(lab.parent.parent,ed,source.DAYS)
    p = np.array([data[d] for d in paths.TREE]).reshape(2,2,2,2)
    close(p[0,:,1]-p[1,:,0])
    centers = p[:,:,1,0]/p[:,:,0,0]
    open_levels = p[0,:,0,0,None]+np.array([-1.,1.])*p[0,:,0,1,None]
    ratio = open_levels[1]/open_levels[0,::-1]
    low = (p[:,:,1,0]-p[:,:,1,1])/(p[:,:,0,0]+p[:,:,0,1])
    high = (p[:,:,1,0]+p[:,:,1,1])/(p[:,:,0,0]-p[:,:,0,1])
    round_only = np.stack((low,high),axis=1)
    close(display-round_only*np.exp(np.array([-B,B]))[None,:,None])
    _,obs,_ = matched.pilot.quotes.archive(lab,ed)
    for mark in matched.support.MARKS:
        for j,d in enumerate(paths.TREE):
            t = np.array(obs[d][mark][0])
            close(np.exp(t[1:3])-centers[j])
            if j==1:
                require((t[:3]>0.).all(),'Dated steel-series P,Q,S all rising')
    return calendar(ratio,display),calendar(ratio,round_only),display,centers[1],direct(p)


def shifts(q,s,Q,S,G,f,previous,gate_prev,targets):
    """Given the same X, which f movements are consistent with both growth measurements?"""
    Ql,Qh = q*targets[0]*np.exp(-B),q*targets[0]*np.exp(B)
    Sl,Sh = s*targets[1]*np.exp(-B),s*targets[1]*np.exp(B)
    # Q and S without subscripts are realized March decisions at the fixed address.
    lo = Ql+A*s-Sh-G
    hi = Qh+A*s-Sl-G
    close((Q-Ql)+(Sh-S)+lo, (Q-Qh)+(Sl-S)+hi)
    require(np.min(f+lo)>0. and (lo<=hi).all(),'Positive flex and ordered outer interval')
    return dict(fixed_q_required_cut=extrema((Sl-S)/q),
                both_min_add=extrema(lo/q),both_max_add=extrema(hi/q),
                compared_to_feb=extrema((lo+f-previous)/q),
                growth_low=extrema((lo+G)/gate_prev),
                output_short=extrema((Ql-Q)/q))


def account(t,x,v,tab,labels,display,targets):
    z = [t.allocation(s,u) for s,u in zip(x[:3],v[:3],strict=True)]
    m,p = t.m,t.m.p
    require((m.e,m.late,m.pickup_r,m.loss,m.tau)==(.25,.25,.09375,A,.5),'Original receipt terms')
    for j in (1,2):
        data = np.asarray(tab[str(j)]['material'])
        for key,name in [('q','q'),('plant_stock','plant_stock'),('ds','ds'),('picked','picked'),
                         ('gate_out','gate_out'),('c','new_orders'),('held','paid'),('inv','free')]:
            close(data[:,labels.index(name)]-z[j][key])
        close(z[j]['physical']-z[j]['inv']-data[:,labels.index('reserved')])
    m2,m3 = z[1:]
    prior = lambda k:m2[k].repeat(8)
    q,s = prior('q'),prior('plant_stock')
    Q,S,G = m3['q'],m3['plant_stock'],m3['gate_out']
    close(Q+A*s-G-S,G-m3['ds']-m3['picked'])
    first,C = z[0]['c'][0],prior('c')
    R,W = m3['physical']-m3['inv'],m3['held']
    X = (1.-m.late-m.pickup_r)*C+(m.late+A*m.pickup_r)*first
    close(X-m3['picked'],W-m.pickup_r*C,R-m.e*((1.-m.late)*m3['c']+m.late*C)/A,
          G-prior('gate_out')-(X-prior('picked'))-(m3['ds']-prior('ds')))
    for key in ('picked','held'):
        close(np.ptp(m3[key].reshape(8,8),axis=1))
    K = x[2][:,6]+x[2][:,9:11]@p.ramp_weights
    act = np.column_stack([m3['a_'+k] for k in ('sc','mica','salt')])
    require(np.min(K[:,None]-act)>=-T and np.min(m3['space'])>=-T,'Inherited common capacity')
    T0 = m3['toll']
    active_max = m.usable*(act@m.other)+T0
    installed_own = m.usable*K*m.other.sum()
    installed = installed_own+T0
    close(active_max-Q-m3['space'][:,:3].sum(1),Q+m3['space'].sum(1)-m.usable*(act@m.shares),
          T0-m.tau*((1.-m.e)*m3['due']+R))
    log_p = np.asarray(tab['2']['rows'])[:,0]
    close(log_p-np.log(m3['spot']/prior('spot')))
    pair = np.arange(64).reshape(8,8)
    hi,lo = pair[:,4:].ravel(),pair[:,:4].ravel()
    up = np.flatnonzero(log_p>0.)
    require(np.array_equal(hi,up) and np.min(abs(log_p))>T,'Rising addresses')
    diff = x[2][hi]-x[2][lo]
    require((diff[:,0]>0.).all(),'Demand-state increase at same parent')
    close(diff[:,1:])
    def count(mask):
        return int(mask[up].sum())
    cap = m.usable*K
    Qlo = q*targets[0]*np.exp(-B)
    Qhi = q*targets[0]*np.exp(B)
    # Freeze the same feed receipts, but allow own line activation up to installed capacity.
    own = m.usable*K[:,None]*m.other
    own[:,:2] = np.minimum(own[:,:2],(1.+m3['raw_start']+m3['raw_buy'])*m.feed0)
    max_supply = own.sum(1)+T0
    require(np.min(max_supply-Q)>=-T,'Raw-unit outer room')
    def screen(sel):
        return shifts(q[sel],s[sel],Q[sel],S[sel],G[sel],m3['ds'][sel],prior('ds')[sel],
                      prior('gate_out')[sel],targets)
    r = z[0]['plant_stock'][0]/z[0]['q'][0]
    ref = calendar([r,r],display)
    return dict(full=screen(np.arange(len(Q))),rising=screen(up),n=len(up),
                P_positive_floor=float(np.min(abs(log_p))),
                Q_up=count(Q>q),S_up=count(S>s),both=count((Q>q)&(S>s)),
                over=count(G>Q),shrinkage=count((G<=Q)&(S<=s)),
                free_down=count(m3['inv']<prior('inv')),paid_up=count(W>prior('held')),
                reserved_up=count(R>prior('physical')-prior('inv')),
                flex_up=count(m3['ds']>prior('ds')),contract_up=count(X>prior('picked')),
                sibling_Q_up=int(np.sum(Q[hi]>Q[lo])),
                cap_min_slack=float(m3['space'][up].min()),cap_dual=float(abs(m3['mult'][up]).max()),
                hold_line_short=float(np.min((Qlo-active_max)[up]/q[up])),
                hold_line_possible=count(active_max>=Qlo),
                installed_fits=count(installed>=Qhi),supply_fits=count(max_supply>=Qhi),
                Q_growth=extrema(Q/q),daily_log=extrema(100.*np.log(Q/q*28./31.)),
                actual_installed_max=extrema(cap[up]/q[up]),
                flow_growth=extrema(G/prior('gate_out')),implied_flow=ref)


def examine(lab,edition):
    broad,tight,display,targets,linked = levels(lab,edition)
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
            data[arm] = account(tree,states,controls,entry[arm],entry['material'],display,targets)
    return dict(id=1003,code=signature(),measure=broad,round_only=tight,linked=linked,
                daily_log_floor=float(100.*np.log(display[1,0,0]*28./31.)+100.*B),arms=data)


def verify(z):
    require(z['id']==1003 and z['code']==signature() and tuple(z['arms'])==ARMS and
            0<z['measure'][0]<=z['round_only'][0]<=z['linked'][0]<=z['linked'][1]<=z['round_only'][1]<=z['measure'][1]
            and z['daily_log_floor']>0.,'Fixed display inputs and two date bounds')
    for r in z['arms'].values():
        require(0<r['hold_line_short'] and r['installed_fits']==32 and r['supply_fits']==32 and
                r['rising']['fixed_q_required_cut'][0]>0. and r['rising']['both_min_add'][0]>0.
                and r['rising']['compared_to_feb'][0]>0.,'Two different conditional comparisons')
        require(r['n']==32 and 0<=r['Q_up']<=r['n'] and r['P_positive_floor']>T and
                r['over']+r['shrinkage']+r['S_up']==r['n'] and
                0<=r['both']<=min(r['S_up'],r['Q_up']) and r['sibling_Q_up']<=32,
                'No duplicate or missing signed histories')
        require(r['cap_min_slack']>T and r['cap_dual']<=T and
                (r['hold_line_possible']>0)==(r['hold_line_short']<=0.) and
                0<=r['supply_fits']<=r['installed_fits']<=32,'Conditional operating bounds')
        for k in ('full','rising'):
            v = r[k]
            for x in v.values():
                require(len(x)==2 and np.isfinite(x).all() and x[0]<=x[1],'Finite analytical interval')
            require(all(a<=b for a,b in zip(v['both_min_add'],v['both_max_add'],strict=True)),
                    'Feasible transfer band')
        require(r['flow_growth'][1]<z['measure'][0] and r['daily_log'][1]<0.,
                'Direct daily production and conditional stock accounting')
    return True


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda t:Path(t).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.lab:
        out = examine(args.lab,'A')
        require(out==examine(args.lab,'B'),'Reproduced ordered economic histories')
    else:
        out = read(PUBLIC)
    verify(out)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'A/B signed aggregate only')
        write_json(PUBLIC,out)
    require(read(PUBLIC)==out,'Frozen public comparison')
    print(out['id'],out['measure'],out['round_only'],out['daily_log_floor'])
