"""Eliminate a priced intra-month schedule only when output is known at that date."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import root

from . import line_review as lr
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

lead = lr.rev.lead
OUT = VERIFY/'lc_evidence_revision_identity_20261220.json'
FILES = [*lr.FILES,Path(lr.__file__).resolve(),Path(__file__).resolve()]
PLAN = dict(ids=dict(starts=[116,287],revision=[303,305,573,575]),
            demand_offset=dict(starts=1,revision=3),months=69,tol=1.e-9,
            note='All first-order impulse columns from the anchor. Compare each to an '
                 'independent no-revision solve with only schedule curvature changed. '
                 'A matched demand-only information set is the negative control. '
                 'Holdings are leading levels selected by pricing covariances.')
peak = lr.peak


def breakdown(k,h,q,r,s):
    """Pointwise square completion. q,r,s may be levels or tangent displacements."""
    require(k>0 and h>0,'Positive curvatures')
    effective = k*h/(1+h)
    diff = r-(q+h*s)/(1+h)
    first = k*((q-r)**2+h*(r-s)**2)/2
    last = effective*(q-s)**2/2
    return first,last,k*(1+h)*diff**2/2


def project(q,s,h,known,mu=None):
    """Choose R by groups, without observing the other signs. mu is the owner's price of wealth."""
    w = np.ones(16) if mu is None else np.asarray(mu)
    require(h>0 and np.all(w>0) and len(q)==16 and np.ndim(s)==0,'Interim information')
    labels = lr.SIGNS[:,known]
    forecast = np.empty(16)
    for group in np.unique(labels,axis=0):
        pick = (labels==group).all(1)
        forecast[pick] = np.average(q[pick],weights=w[pick])
    return (forecast+h*s)/(1+h)


def covariance(m,g):
    """Independent enumeration of the 16 possible spot and consumption innovations."""
    dy = lr.SIGNS@g['B'].T@g['H'].T
    dp = m.c0.spot*dy[:,4]
    u = -dy[:,8:11]*np.array(m.p.gamma[1:])
    cov = (dp-dp.mean())@u/len(dp)
    return (cov[1:]-cov[0])/(m.risk_scale**2*m.c0.spot),float(np.var(dp))


def reduced(kind,case):
    # Solve the unaugmented schedule problem from primitive costs, without R columns.
    m = (lr.starts.Starts if kind=='starts' else lr.lines.Lines)(case)
    h = case['ratio']
    m.k = m.k*h/(1+h)
    q = lr.rev.news.queue(m,case)
    def trial(v):
        s = lead.solve_linear(m,v)
        g = lead.augment(s,q)
        error,var = covariance(m,g)
        return error,var,s,g
    sol = root(lambda v:trial(v)[0],[-.1,.05],tol=1.e-9)
    error,var,s,g = trial(sol.x)
    eig = np.linalg.eigvals(g['A'])
    score = dict(optimizer=bool(sol.success),hedge=peak(error),variance=var,linear=g['gap'],
                 qz=lead.schur(g),radius=float(max(abs(eig))),neutral=int(sum(abs(eig-1)<2e-7)),
                 margin=float(m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(s['holdings'][2])))
    gate(score)
    return m,q,s,g,score


def gate(score):
    require(score['hedge']<1.e-7 and max(score['linear'],score['qz'])<1.e-8 and
            score['neutral']==3 and score['radius']<1.00002 and
            min(score['variance'],score['margin'])>0,'Local tangent or portfolio')


def paths(m,s,g):
    """Physical Jacobians derived by hand, including three physically separate inventory categories."""
    require(m.origin==17 and np.array_equal(m.eps,lr.SIGNS) and np.all(m.prob==1/16),'Kernel')
    v = g['B']
    traj = []
    for _ in range(PLAN['months']):
        traj.append(v)
        v = g['A']@v
    v = np.stack(traj)
    u = g['H']@v
    x = m.scale[None,:,None]*v[:,:m.ns]
    y = m.positive_anchor[None,:,None]*u
    dQ,dJ,dC,dP,dI = [y[:,i] for i in (0,1,2,4,17)]
    dS,dL = x[:,17],x[:,19]
    dR = dS+m.c0.q*(g['r']@v[:,m.ns:]) if 'r' in g else dS
    dE = m.e*((1-m.late)*dC+m.late*x[:,5])/m.loss
    dX = (1-m.e)*dL+dE
    dV = dQ+m.loss*x[:,18]-dI
    dT = m.tau*dX
    dU = m.share*(dV-dE)-m.loss*x[:,18]
    dfee = dP-.5*m.p.m_bar*x[:,1]+m.xi*(dT-m.theta*dQ)
    dK = x[:,6]+np.asarray(m.p.ramp_weights)@x[:,9:11]
    dA = x[:,20] if m.delayed else y[:,19]
    c = m.c0
    E = m.e*c.commitment/m.loss
    T = m.tau*((1-m.e)*c.commitment+E)
    flow = np.stack([u[:,4],u[:,0],u[:,2],dL/c.commitment,u[:,16],dT/T,
         (dQ-dT)/(c.q-T),(dI+dE)/(c.inventory+E),dI,dU,
         (1-m.share)*(dV-dE)-m.tau*(1-m.e)*dL,dQ-(1-m.tau)*dE-dT,
         dK-dQ,dV-dX,dfee-m.share*m.u*dU,dK/m.K,dA/m.A-dK/m.K,
         u[:,0]-dA/m.A,dA-dQ,dK-dA,dJ],axis=1)
    physical = np.stack([dV,dI,(1-m.tau)*dE,m.tau*dE,dT,dQ-dT,dV-dX,dL,dK,dA,dJ],axis=1)
    # Slack computed from owner F's budget, at fixed leading holdings only.
    hF = s['holdings'][2]
    slack = -x[:,11:14].sum(axis=1)+hF*(dP-x[:,16])-y[:,10]
    slack -= m.p.collateral_bar*abs(hF)*(dP+c.spot*x[:,3])
    base = m.p.beta*c.next_bonds[3]-m.p.collateral_bar*c.spot*abs(hF)
    return dict(x=x,y=u,Q=dQ,S=dS,R=dR,flow=flow,physical=physical,
                slack_floor=float(base-abs(slack).sum()),slack_impact=float(slack[0,3]))


def original_information(m,s,g,hist,case):
    h,k = case['ratio'],m.k
    q,r = (lr.SIGNS@hist[name][0] for name in ('Q','R'))
    target = project(q,0.,h,case['known'])
    prediction = (1+h)*target
    a,b,c = breakdown(k,h,q,r,0.)
    variance = float(np.mean((q-prediction)**2))
    penalty = k*variance/(2*(1+h))
    # An exponentiated linear rule and affine R are not an exact high-order solution.
    _,z = lr.rev.ed.revised(m,s,g,case,lr.SIGNS@g['B'].T)
    aff = z['revision']-(z['q']+h*m.c0.q)/(1+h)
    return dict(interim_gap=peak(r-target),past_plan_gap=peak(hist['Q'][1:]-hist['S'][1:]),
                square_gap=peak(a-b-c,c.mean()-penalty),unknown_variance=variance,
                cost_loss=float(c.mean()),marginal_gap=peak(k*(q-r)-k*h*q/(1+h)),
                level_rule_gap=peak(aff),R_gap=peak(hist['R']-(hist['Q']+h*hist['S'])/(1+h)))


def compare(root,kind,i,small):
    case,row,load,sha = lr.checkpoint(root,kind,i)
    m,q,s,g,test = lr.MOD[kind].solve(case)
    m1,q1,s1,g1,t1 = small
    a,b = paths(m,s,g),paths(m1,s1,g1)
    require(g['n']==g1['n']+4 and m.p==m1.p and m.origin==m1.origin,'Model nesting')
    h = case['ratio']
    close(m1.k,m.k*h/(1+h),1.e-14)
    anchor = peak(m.center-m1.center,m.positive_anchor-m1.positive_anchor,q['B']-q1['B'],
                  q['S']-q1['S'] if q['S'].size else 0.,q['R']-q1['R'] if q['R'].size else 0.)
    gap,var = covariance(m,g)
    close(var,row['test']['variance'],1.e-14)
    checked = original_information(m,s,g,a,case)
    # A shock to inherited S alone, in state-coordinate units. Not reached under rational plans.
    isolated = float(abs(g['H'][0,m.origin]-g1['H'][0,m.origin]))
    collateral = max(peak(z['y'][:,:,3],z['flow'][:,:,3],z['physical'][:,:,3],z['R'][:,3])
                     for z in (a,b))
    original_raw = lr.rev.raw(m,q,s,g,case,1.)
    raw = dict(peak=peak(original_raw),failed=int((abs(original_raw).max(1)>1.e-8).sum()))
    close(raw['peak'],row['raw']['peak'],1.e-11)
    require(raw['failed']==row['raw']['failed'],'Frozen level test')
    result = dict(family=kind,index=i,case=case,source_sha256=sha,source_load_sha256=row['pulse'],
               original=test,reduced=t1,k=float(m.k),effective=float(m1.k),raw=raw,
               reduced_raw=lr.rev.news.direct(m1,q1,s1,g1),
               holdings=s['holdings'].tolist(),reduced_holdings=s1['holdings'].tolist(),
               cov_gap=peak(gap),anchor=anchor,source_error=peak(load-a['flow']),
               slack_floor=min(a['slack_floor'],b['slack_floor']),slack_impact=a['slack_impact'],
               collateral=collateral,isolated_plan=isolated,controls=peak(a['y']-b['y']),
               states=peak(a['x']-b['x']),position=peak(s['holdings']-s1['holdings']),
               goods=peak(a['physical']-b['physical']),observations=peak(a['flow']-b['flow']),
               Q=peak(a['y'][:,0]-b['y'][:,0]),P=peak(a['y'][:,4]-b['y'][:,4]),
               F=peak(a['y'][:,5]-b['y'][:,5]),**checked)
    details = []
    for t in range(PLAN['months']):
        for j in range(4):
            values = dict(family=kind,index=i,t=t,shock=j,Q=a['Q'][t,j],R=a['R'][t,j],S=a['S'][t,j],
                          raw_P=a['y'][t,4,j],raw_F=a['y'][t,5,j],reduced_Q=b['Q'][t,j],
                          reduced_P=b['y'][t,4,j],reduced_F=b['y'][t,5,j])
            for name in ('x','y','physical','flow'):
                values['gap_'+name] = peak(a[name][t,:,j]-b[name][t,:,j])
            details.append(values)
    return result,details


def pairs():
    for family,lst in PLAN['ids'].items():
        for i in lst:
            yield family,i,i-PLAN['demand_offset'][family]


def validate(v):
    check_hashes(v,FILES)
    ids = [(kind,i) for kind,a,b in pairs() for i in (a,b)]
    require(v['plan']==PLAN and [(r['family'],r['index']) for r in v['cases']]==ids,'Cases')
    for r in v['cases']:
        require(list(lr.MOD[r['family']].designs())[r['index']]==r['case'],'Parameters')
        gate(r['original'])
        gate(r['reduced'])
        h = r['case']['ratio']
        close(r['effective'],r['k']*h/(1+h),1.e-13)
        close(r['cost_loss'],r['k']*r['unknown_variance']/(2*(1+h)),1.e-15)
        close(peak(np.subtract(r['holdings'],r['reduced_holdings'])),r['position'],1.e-13)
        require(max(r['source_error'],r['anchor'],r['collateral'],r['interim_gap'],r['square_gap'],
                    r['past_plan_gap'])<PLAN['tol'] and r['cov_gap']<1.e-7,'Accounting or information')
        require(r['slack_floor']>0 and r['slack_impact']<0,'Collateral movement')
        known = r['case']['known']
        if known==[0,1,2]:
            require(max(r['controls'],r['states'],r['position'],r['goods'],r['observations'],
                        r['P'],r['Q'],r['F'],r['R_gap'],r['marginal_gap'])<PLAN['tol'],
                    'Reachable tangent equivalence')
        else:
            require(known==[0] and min(r['Q'],r['P'],r['R_gap'],r['marginal_gap'])>PLAN['tol']
                    and r['cost_loss']>0,'Demand-only negative control')
    return v


def run(root,out):
    location = private_directory(out)
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=[])
    pulses = []
    for kind,i,j in pairs():
        a,b = [list(lr.MOD[kind].designs())[n] for n in (i,j)]
        require(a['known']==[0,1,2] and b==dict(a,known=[0]),'Unmatched comparison')
        small = reduced(kind,a)
        for n in (i,j):
            row,details = compare(root,kind,n,small)
            result['cases'].append(row)
            pulses.extend(details)
            print(kind,n,row['controls'],row['position'],row['source_error'],row['R_gap'],
                  row['slack_floor'],flush=True)
    return finish(location,validate(result),{'pulses.csv':pulses})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',required=True,type=Path)
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    record = run(args.root,args.out)
    if args.publish:
        write_json(OUT,record)
