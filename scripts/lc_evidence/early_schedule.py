"""Industry scheduling after early monthly news. A separate local equilibrium screen."""
import argparse
from itertools import product
from pathlib import Path
import json

import numpy as np
from scipy.optimize import root

from . import schedule_inertia as si
from .record import (VERIFY,read,require,close,check_hashes,fingerprints,finish,
                     private_directory,write_json)

pi = si.pi
news = pi.news
lead = news.lead
grid = news.grid
FILES = [*si.FILES,si.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_early_schedule_20261220.json'
PLAN = dict(seed=202612204805,paths=512,months=69,kernel=16,advance=[0,.25],
            ratios=[.25,1,4],sources=['demand','material','construction'],tangent=1e-8,
            window=pi.PLAN['window'],limit=1e-8,anchor=grid.SCOPE['chosen'],
            note='Predetermined sequence. All subsets of the three real signs, observed before '
                 'final quantities. Remaining signs, including collateral, are revealed at execution. '
                 'Pay revision expense and execution expense once, in the same month. '
                 'No information about the next fresh signs. Retain failures.')


def cases():
    for e in PLAN['advance']:
        yield dict(advance=e,known=[],ratio=None)
        for early,ratio in product(range(1,8),PLAN['ratios']):
            yield dict(advance=e,known=[k for k in range(3) if early>>k&1],ratio=ratio)


def augment(m,s,case):
    """x includes current shocks. Include labels eps_t as iid transitory state controls can use."""
    d = s['derivatives']
    fx,fy,fxp,fyp,tx,ty = (d[k] for k in ('fx','fy','fxp','fyp','tx','ty'))
    H = s['policy']
    B = np.zeros((m.ns,4))
    B[:4] = np.diag(np.asarray(m.p.shock_scales)/m.scale[:4])
    a = np.zeros(4)
    if case['known']:
        a[case['known']] = 1/(1+case['ratio'])
    b = np.zeros(len(H))
    b[3] = m.k*m.c0.q/m.c0.spot
    D = fy+(fxp+fyp@H)@ty
    v = np.linalg.solve(D,-b)
    denom = 1-a*v[0]
    require(denom.min()>0,'Revision branch')
    r = a*(H@B)[0]/denom
    G = np.column_stack((H,np.outer(v,r)))
    W = np.vstack((B,np.eye(4)))
    n = m.ns+4
    TX = np.zeros((n,n))
    TX[:m.ns,:m.ns] = tx
    TY = np.vstack((ty,np.zeros((4,len(H)))))
    A = TX+TY@G
    FX = np.column_stack((fx,np.outer(b,r)))
    FXP = np.column_stack((fxp,np.zeros((len(H),4))))
    gap = np.max(abs(FX+fy@G+(FXP+fyp@G)@A))
    require(np.max(abs(r-a*(G@W)[0]))<1e-12,'Interim best response')
    return dict(H=G,A=A,B=W,n=n,gap=float(gap),r=r,multiplier=float(v[0]),
                pencil_a=np.block([[np.eye(n),np.zeros((n,len(H)))],[-FXP,-fyp]]),
                pencil_b=np.block([[TX,TY],[FX,fy]]))


def solve(case):
    design = dict(PLAN['anchor'],advance=case['advance'])
    m = grid.rv.Reserved(**design)
    require(m.interior and not m.notice and m.k>0,'Wrong branch')
    def at(h):
        s = lead.solve_linear(m,h)
        g = augment(m,s,case)
        a,var = lead.leading(m,g)
        return a,var,s,g
    opt = root(lambda h:at(h)[0],[-.1,.05],tol=1e-9)
    err,var,s,g = at(opt.x)
    z = s['closed_eigenvalues']
    score = dict(portfolio=float(max(abs(err))),holdings=s['holdings'].tolist(),variance=var,
                 optimizer=bool(opt.success),linear=g['gap'],qz=lead.schur(g),
                 feedback=g['multiplier'],neutral=int(sum(abs(z-1)<2e-7)),
                 margin=float(m.p.beta*m.c0.next_bonds[3]-
                    m.p.collateral_bar*m.c0.spot*abs(s['holdings'][2])),
                 radius=float(max(abs(z))))
    if not case['known']:
        prior = grid.solve(design)[1]['solution']
        score['nested'] = float(max(abs(s['holdings']-prior['holdings']).max(),
                                    abs(s['policy']-prior['policy']).max()))
        require(score['nested']<1e-9,'Baseline portfolio')
    require(max(g['gap'],score['qz'])<1e-8 and score['portfolio']<1e-7 and
            score['neutral']==3 and score['radius']<1.00002 and min(score['margin'],var)>0,'Local gate')
    return m,s,g,score


def groups(m,known):
    same = np.all(m.eps[:,None,known]==m.eps[None,:,known],axis=2)
    p = same*m.prob[None,:]
    p /= p.sum(axis=1,keepdims=True)
    require(np.max(abs(p@p-p))<1e-15 and np.max(abs(m.prob@p-m.prob))<1e-15,'Conditioning')
    return p


def revised(m,s,g,case,v):
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    x = center+m.scale*v[:,:m.ns]
    y = m.positive_anchor*np.exp(v@g['H'].T)
    z = m.recover(x,y,np.tile(s['holdings'],(len(x),1)))
    old = x[:,m.origin]
    R = old+m.c0.q*(v[:,m.ns:]@g['r'])
    h = case['ratio'] or 0.
    diff = z['q']-R
    cost = m.k*.5*(diff**2+h*(R-old)**2-z['deviation']**2)
    z['deviation'] = diff
    z['extra'] += cost
    z['next_bonds'][:,1] -= cost/z['bond_price']
    z['next_bonds'][:,3] += cost/z['bond_price']
    z['raw_bond_sum'] -= cost/z['bond_price']
    z.update(revision=R,interim=R-old)
    return x,z


def raw(m,s,g,case,step):
    """Direct level residuals including KKT in every early information set, at t and t+1."""
    eps = step*(m.eps@g['B'].T)
    x,z = revised(m,s,g,case,eps)
    mean = np.einsum('k,bkj->bj',m.prob,m.successors(x,z))
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    nxt = np.column_stack(((mean-center)/m.scale,np.zeros((16,4))))
    y = (nxt[:,None,:]+eps[None,:,:]).reshape(-1,g['n'])
    _,f = revised(m,s,g,case,y)
    f = {k:v.reshape(16,16,*v.shape[1:]) for k,v in f.items()}
    r = m.conditions(x,z,f,False).reshape(16,-1)
    df = m.p.beta*(f['consumption']/z['consumption'][:,None,:])**-np.array(m.p.gamma)
    e = np.einsum('k,nks,nk->ns',m.prob,df,f['spot']-z['forward'][:,None])[:,1:]
    r[:,10:13] = e
    if case['known']:
        h = case['ratio']
        P = groups(m,case['known'])
        def check(a):
            rhs = (h*a['interim']-a['deviation'])
            mu = (a['consumption'][...,1]/m.c0.consumption[1])**(-m.p.gamma[1])
            return (mu*rhs)@P.T
        r[:,18] = np.sum(m.prob*df[:,:,1]*(z['planned'][:,None]-f['revision']),axis=1)
        return np.column_stack((r,check(z),check(f)))
    return r


def statistics(ir,r,obs):
    (x,lag,q,before,u),gap = pi.expose(ir)
    shift = np.zeros_like(u)
    shift[np.arange(pi.END-pi.START),np.arange(pi.START,pi.END)] = r[:3]
    updated = before+shift
    out = dict(tracking=si.agreement(q,updated,x),pre=si.agreement(q,before,x),target_error=gap)
    for name,v in [('now',x),('lag',lag)]:
        scale = np.sqrt(pi.gram(v,v).trace()*pi.gram(q,q).trace())
        def comp(y):
            return float(pi.gram(v,y).trace()/scale)
        indiv = np.sqrt(pi.gram(v,v).diagonal()*pi.gram(q,q).diagonal())
        by = np.stack([pi.gram(v,y).diagonal()/indiv for y in (q,before,shift,updated,q-updated)])
        # Toll and seller-assigned volumes are two distinct parts of scheduled throughput.
        tick = np.arange(pi.START,pi.END)[:,None]-np.arange(pi.END)
        def diff(y):
            def at(t):
                return np.where((t>=0)[:,:,None],y[t,:3],0.)
            return at(tick)-at(tick-1)
        assigned = diff(obs)
        out[name] = dict(total=comp(q),initial=comp(before),revision=comp(shift),
                         updated=comp(updated),miss=comp(q-updated),sources=by.tolist(),
                         assigned=comp(assigned),other=comp(q-assigned))
    return out


def run_one(case,tape):
    m,s,g,test = solve(case)
    support,physical = news.observations(m,s,g,tape)
    ir = physical[:,[0,1,4]].transpose(0,2,1)
    assigned = physical[:,5]*((1-m.e)*m.center[19]+m.e*m.c0.commitment/m.loss)/m.c0.q
    stats = statistics(ir,g['r'],assigned)
    for clock in ['now','lag']:
        t = stats[clock]
        t['toll'] = t['assigned']*m.tau
        t['seller_commitment'] = t['assigned']*(1-m.tau)
    level = abs(raw(m,s,g,case,1.))
    small = 1e-3
    slope = abs((raw(m,s,g,case,small)-raw(m,s,g,case,-small))/(2*small))
    checks = dict(peak=float(level.max()),failed=int(sum(level.max(1)>PLAN['limit'])),
                  slope=float(slope.max()),conditional=int(level.size))
    require(checks['slope']<PLAN['tangent'],'Full law derivative')
    return dict(test=test,support=support,raw=checks,**stats),np.column_stack((
        physical.reshape(69,-1),np.vstack((g['r'],np.zeros((68,4))))))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['market']==pi.target() and
            [z['case'] for z in v['cases']]==list(cases()),'Design')
    require(v['tracking']==read(si.OUT)['observed'],'Comparison')
    for z in v['cases']:
        if 'error' in z:
            require(bool(z['error']),'Silent exclusion')
            continue
        d = z['test']
        require(d['qz']<1e-8 and d['portfolio']<1e-7 and d['linear']<1e-8 and
                d['margin']>0 and d['variance']>0 and d['neutral']==3 and d['radius']<1.00002 and
                z['raw']['slope']<PLAN['tangent'] and z['target_error']<1e-10,'Local solution')
        for name in ['now','lag']:
            t = z[name]
            close(t['initial']+t['revision'],t['updated'])
            close(t['updated']+t['miss'],t['total'])
            close(t['assigned']+t['other'],t['total'])
            close(t['toll']+t['seller_commitment'],t['assigned'])
            by = np.array(t['sources'])
            require(abs(by[0]-by[3]-by[4]).max()<1e-9 and abs(by[1]+by[2]-by[3]).max()<1e-9,
                    'Sources')
        for label in ['pre','tracking']:
            t = z[label]
            close(t['miss']**2,1+t['predicted']**2-2*t['correlation']*t['predicted'])
    return v


def run(base,out):
    private_directory(out)
    sig = fingerprints(FILES)
    rng = np.random.default_rng(PLAN['seed'])
    tape = rng.integers(16,size=(PLAN['paths'],PLAN['months']))
    rows = []
    tables = []
    for j,case in enumerate(cases()):
        try:
            result,pulse = run_one(case,tape)
            tables.append(dict(id=j,impulse=json.dumps(pulse.tolist())))
            rows.append(dict(case=case,**result))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            rows.append(dict(case=case,error=str(exc)))
        print(j,rows[-1].get('error',rows[-1].get('now',{}).get('total')),flush=True)
    require(sig==fingerprints(FILES),'Source changed')
    report = validate(dict(sha256_lf=sig,plan=PLAN,market=pi.target(),tracking=si.market(base),cases=rows))
    return finish(out,report,{'ir.csv':tables})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    r = run(a.base,a.out)
    if a.publish:
        write_json(OUT,r)
