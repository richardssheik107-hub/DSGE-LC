"""One-month material and equipment reallocations at the deterministic anchor.

No industry series, fitted amplitude or new curvature. Both net balance rows
are in physical units. Commodity prices, conditional wealth and first-order
controls are checked separately from route-specific quantities and shadows.
"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_response as fr
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_neutral_routing_20261223.json'
FILES = [*fr.FILES, fr.OUT, Path(__file__).resolve()]
PLAN = dict(cases=fr.CASES, horizon=69, date=0, step=1.e-23, rank_threshold=1.e-9,
            columns=['equipment_sc','equipment_mica','equipment_salt','ore_sc','ore_mica'],
            observable=['spot','q','forward'], finite=[.005,.01], ledger=fr.fa.LABELS,
            scope='One-month joint loss at arrival. Tangent allocation only. Existing portfolio '
                  'held at its leading value. The finite allocation is not a new optimum.')
CHANGING = ('q_sc','q_mica','raw_use','raw_loss','raw_buy','raw_rho','raw_rate')


def gap(x):
    return float(np.max(np.abs(x)))


def primitives(a):
    m = a.m
    # The common curvature in the equal-cost design, also used in the fixed
    # signal comparison for the other designs. Do not change their true slopes.
    slope = m.p.alpha_q*m.b*m.r0**(m.b-1.)
    d = np.array([1., -m.feed0[0]/m.feed0[1], 0.])
    dr = -m.kR*m.r0*d/(slope*m.r0+m.kR)
    ak = m.A/float(a.anchor['capacity'][0])
    v = m.cscale*(ak**(m.eta-1.))*(m.eta-1.)
    h = m.other/m.shares*slope*m.r0*dr/v
    close(m.shares@h,0.,1.e-13)
    close(m.feed0@d[:2],0.,1.e-13)
    close(m.other@dr,0.,1.e-13)
    return np.r_[h,d[:2]], dr, slope


def mode(a):
    """Direction in the columns of feed_response.forcing(); unit is d_sc."""
    return primitives(a)[0]


def basis(a):
    m = a.m
    b = np.zeros((3,5))
    b[0,3:] = [1.,-m.feed0[0]/m.feed0[1]]
    b[1,0:2] = [1.,-m.shares[0]/m.shares[1]]
    b[2,[0,2]] = [1.,-m.shares[0]/m.shares[2]]
    return b


def panel(a):
    # feed_response.solve reserves columns 0:4 for native innovations.
    d = np.zeros((69,8,5))
    d[0,4:7] = basis(a)
    d[0,7] = mode(a)
    j = fr.derivatives(a)
    v,y = fr.solve(a,j,d)
    return j,d[:,4:],v[:,4:],y[:,4:]


def response(a):
    """69 rows of normalized state/controls and observables for unit d_sc."""
    _,_,v,y = panel(a)
    return v[:,-1],y[:,-1]


def diagnostics(a,j,d,v,y):
    m = a.m
    # Stack all original conditions at once, including shock effects on
    # next-period allocations and the full transition to the terminal date.
    step = PLAN['step']
    x,z = fr.decode(a,1j*step*v.reshape(-1,a.width),1j*step*d.reshape(-1,5))
    now = {k:p[:-4] for k,p in z.items()}
    future = {k:p[4:,None] for k,p in z.items()}
    raw = m.conditions(x[:-4],now,future,False,np.ones(1))
    trans = a.transition(x[:-4],now)
    rhs = np.zeros_like(v)
    rhs[1:,:,:m.ns] = d[:-1]@j['td'].T
    rhs[:-1,:,m.ns:] = -d[:-1]@j['fd'].T-d[1:]@j['fdp'].T
    solved = a.factor(68).solve(rhs.transpose(0,2,1).reshape(-1,4))
    mix = np.array([1.,mode(a)[0],0.])
    errors = dict(raw=gap(raw.imag/step),
                  transition=gap(trans.imag/step-v[1:,:,:m.ns].reshape(-1,m.ns)),
                  labels=gap(fr.fa.observables(z).imag/step-y.reshape(-1,y.shape[2])),
                  stack=gap(solved.reshape(69,a.width,4).transpose(0,2,1)-v),
                  linearity=gap(np.einsum('tij,i->tj',y[:,:3],mix)-y[:,-1]),
                  repricing=gap(y[:-1,:,4]-y[1:,:,0]),
                  feed=gap((z['raw_start']+z['raw_buy']-z['raw_use']-z['raw_end']).imag/step),
                  aggregate=gap((z['q']-sum(z['q_'+r] for r in fr.on.ROUTES)).imag/step))
    # Check every field, not just the 13 outputs used to construct moments.
    fields = {k:gap(p[3::4].imag/step) for k,p in z.items()}
    controls = v[:,-1,m.ns:]
    derivative = dict(states=gap(v[:,-1,:m.ns]), controls=gap(controls[:,:22]),
                      input_controls=gap(controls[:,22:]), fields=fields)
    return errors,derivative


def finite(a):
    """Only the first-order allocation is imposed, holding non-feed choices fixed.

    Convert the equipment impulse to exact net-zero available tonnes and keep
    procurement FOCs exact. The resulting resource and opening costs need not vanish.
    """
    m = a.m
    signal,dr,slope = primitives(a)
    out = []
    for eps in PLAN['finite']:
        v = np.zeros((1,a.width))
        v[0,-2:] = -eps*slope*dr[:2]/m.kR
        d = signal[None]*eps
        d[:,:3] = -np.log1p(-d[:,:3])
        _,z = fr.decode(a,v,d)
        close(float(m.shares@np.expm1(-d[0,:3])),0.,1.e-12)
        close(gap(z['raw_rate'][0]-m.r0-dr*eps),0.,1.e-12)
        close(gap(z['raw_rho']/m.kR-z['raw_use']+1.-z['raw_loss']),0.,1.e-12)
        bill = float((z['line_expense'][0]-a.anchor['line_expense'][0])/a.anchor['q'][0])
        activation = max(abs(float(z['entry_'+k][0]-a.anchor['entry_'+k][0])) for k in fr.on.ROUTES)
        out.append(dict(size=eps,extra_cost_per_unit=bill,opening_gap=activation))
    return out

def case(key):
    a = fr.fa.Access(*fr.CASES[key])
    signal,dr,slope = primitives(a)
    j,d,v,y = panel(a)
    errors, derivative = diagnostics(a,j,d,v,y)
    observed = y[:,:3,[fr.fa.LABELS.index(k) for k in PLAN['observable']]]
    Y = observed.transpose(0,2,1).reshape(-1,3)
    sv = np.linalg.svd(Y,compute_uv=False)
    rank = int(sum(sv>PLAN['rank_threshold']))
    x = y[:,-1]
    info = dict(signal=signal.tolist(), rate=dr.tolist(), common_slope=float(slope),
                singular=sv.tolist(), rank=rank, errors=errors, derivative=derivative,
                initial=x[0].tolist(), peak=np.max(abs(x),axis=0).tolist(),
                later_peak=gap(x[1:]), holdings=a.hedge.tolist(),
                basis_peak=gap(x[:,4]-x[:,0]), sample_price=risk(a,v,y))
    if rank==2:
        m = a.m
        close(gap(x[0,10:13]-m.other/m.shares*dr/m.r0),0.,1.e-10)
        close(gap(v[0,-1,-2:]+slope*dr[:2]/m.kR),0.,1.e-10)
        info['finite'] = finite(a)
    return info


def risk(a,v,y):
    """Leading covariance inputs only. No normalization by the mode's own variance."""
    m = a.m
    P = y[0,-1,0]*m.c0.spot
    k = -np.asarray(m.p.gamma[1:])*v[0,-1,m.ns+8:m.ns+11]
    return dict(price_variance=float(P*P), covariance=(k*P).tolist())


def validate(r):
    check_hashes(r,FILES)
    require(r['plan']==PLAN and list(r['cases'])==list(fr.CASES),'Scope')
    prior = read(fr.OUT)
    check_hashes(prior,fr.FILES)
    for key,s in r['cases'].items():
        exact = key.startswith('same_all_') and not fr.CASES[key][2]
        require(max(s['errors'].values())<1.e-8 and s['rank']==(2 if exact else 3),'Audit')
        require(len(s['initial'])==len(s['peak'])==len(PLAN['ledger']) and
                s['rank']==sum(x>PLAN['rank_threshold'] for x in s['singular']), 'Rank')
        close(gap(np.asarray(s['holdings'])-prior['cases'][key]['portfolio']),0.,1.e-9)
        z = s['derivative']
        if exact:
            require(max(z['states'],z['controls'],s['later_peak'],s['basis_peak'])<1.e-9 and
                    z['input_controls']>0. and s['initial'][10]<0.<s['initial'][11], 'Real controls')
            for k,value in z['fields'].items():
                require(value>1.e-6 if k in CHANGING else value<1.e-9, 'Derivative '+k)
            require(s['sample_price']['price_variance']<1.e-22 and
                    gap(s['sample_price']['covariance'])<1.e-22, 'Pricing exposure')
            require(all(t['extra_cost_per_unit']>0. and t['opening_gap']>0. for t in s['finite']),
                    'Finite changes do affect costs')
        else:
            require(s['singular'][-1]>1.e-6 and max(s['peak'][0:2])>1.e-6, 'Non-neutral')
    return r


def study(out):
    private_directory(out)
    r = dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases={})
    table = []
    for key in fr.CASES:
        s = r['cases'][key] = case(key)
        print(key,s['rank'],s['singular'][-1],max(s['errors'].values()),flush=True)
        table.append(dict(key=key,rank=s['rank'],smaller=s['singular'][-1],
                          p=s['peak'][0],q=s['peak'][1],basis=s['basis_peak']))
    return finish(out,validate(r),{'summary.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    r = study(opt.out)
    if opt.publish:
        write_json(OUT,r)
