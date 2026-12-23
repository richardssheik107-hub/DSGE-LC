"""Physical recourse with original first-order quantities, no policy re-optimization."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import feed_routing as rt
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

fw, ff, sc = rt.fw, rt.ff, rt.sc
OUT = VERIFY / 'lc_evidence_line_recourse_20261223.json'
FILES = [*rt.FILES, rt.OUT, Path(__file__).resolve()]
ROUTES = rt.ROUTES


def plus(*pairs):
    return sum(p[0] for p in pairs), sum(p[1] for p in pairs)


def times(p, a):
    return p[0]*a, p[1]*a


def width(p):
    return np.abs(p[1]).sum(axis=0)


def margin(p):
    return float(p[0]-np.abs(p[1]).sum())


def needed(p, room):
    """Minimal fraction of room covering p's deficit in every history."""
    require(margin(room) > 0., 'Positive spare resource on the entire box')
    if margin(p) >= 0.:
        return 0.
    lo, hi = 0., 1.
    require(margin(plus(p, room)) >= 0., 'Even full reallocation fails')
    for _ in range(55):
        mid = (lo+hi)/2
        if margin(plus(p, times(room, mid))) >= 0.:
            hi = mid
        else:
            lo = mid
    return float(hi)


def accounts(key, n, norm, source):
    tech, delta, y = rt.linear(key)
    require(tech == source['technology'], 'Same technology')
    a = rt.fr.fa.Access(*rt.fr.CASES[key])
    m = a.m
    def flow(k):
        b = float(a.anchor[k][0])
        return b, b*y[:n,:,rt.fr.fa.LABELS.index(k)]*norm
    out = {}
    for k, u in delta.items():
        b = tech['anchor'][k]
        out[k] = b, b*u[:n]*norm
        np.testing.assert_allclose(np.square(width(out[k])/b), norm**2*source['terms'][k],
                                   rtol=1.e-9, atol=1.e-12)
    out['toll'] = flow('toll')
    for j, tag in enumerate(ROUTES):
        def put(name, amount):
            out[name+'_'+tag] = amount
        active = flow('a_'+tag)
        own = plus(flow('q_'+tag), times(out['toll'], -m.mix[j]))
        total = plus(out['own_'+tag], out['toll_'+tag])
        check = plus(times(active, m.usable*m.shares[j]), times(flow('q_'+tag), -1.))
        close(total[0], check[0], 1.e-12)
        close(abs(total[1]-check[1]).max(), 0., 1.e-11)
        put('shared', total)
        put('activity', active)
        put('own_volume', own)
        put('after_own', plus(total, times(out['toll'], m.mix[j])))
        for regime, share in [('shared', m.shares[j]), ('own', m.other[j]), ('toll', m.ded*m.mix[j])]:
            put('idle_'+regime, times(out['idle_'+tag], m.usable*share))
    for regime in ('shared','toll'):
        out[regime+'_all'] = plus(*(out[regime+'_'+tag] for tag in ROUTES))
    return out


def evaluate(cells, x):
    """Fix one feasible mixture. All information-date signs can change independently."""
    z = {k:(a,b*np.sqrt(x)) for k,(a,b) in cells.items()}
    keep = ['inventory', 'toll'] + [k+'_'+tag for k in ['own_volume','activity','idle'] for tag in ROUTES]
    require(all(margin(z[k])>0. for k in keep), 'Nonnegative stocks, hours and volumes')
    levels = {k:float(np.abs(p[1]).sum()/p[0]) for k,p in z.items()}
    share, separate = {}, {}
    for tag in ROUTES:
        def extra(k):
            return needed(z[k+'_'+tag], z['idle_'+k+'_'+tag])
        share[tag] = extra('shared')
        separate[tag] = max(extra('own'), extra('toll'))
    # Reassign only toll volumes, leaving each line's own throughput fixed.
    require(all(margin(z['after_own_'+tag])>0. for tag in ROUTES) and
            margin(z['shared_all'])>0., 'Cross-routing infeasible')
    shifts = {}
    for size in range(1,4):
        for subset in combinations(ROUTES, size):
            slack = plus(*(z['shared_'+tag] for tag in subset))
            shifts['+'.join(subset)] = needed(slack, z['toll'])
    return dict(ratios=levels, dedicated_extra=separate, shared_extra=share,
                moved_toll=shifts, adjusted_share=max(shifts.values()))

PLAN = dict(target='short', tolerance=.05, ceiling='median', idle_fraction=.009,
            stages=7, line_columns={'55':.0979, '71':.3957, '87':.5064},
            scope='Signed independent linear histories at observed price scale, two surviving designs. '
                  'Unchanged physical volumes except explicitly labelled cross-route diagnostic. '
                  'Three-column witness selected in feasibility search, not an estimate or an optimum.')


def tighten(D, A, b, caps):
    """Outer-approximation certificate. Every feasible x survives each successive cut."""
    eye = np.eye(D.shape[1])
    def upper(c, h, duals):
        return np.array([min(1., -fw.support(-e, c, h, y))
                         for e, y in zip(eye, duals, strict=True)])
    U = upper(A, b, caps)
    out = []
    for _ in range(PLAN['stages']):
        require((U>0.).all(), 'Positive outer coordinate bounds')
        W = D/np.sqrt(U)
        p = (np.r_[np.zeros(len(U)), 1.],
             np.vstack([np.c_[A, np.zeros(len(b))], np.c_[W, -np.ones(len(W))]]),
             np.r_[b, np.zeros(len(W))], np.r_[np.ones(len(U)), 0.][None], np.ones(1))
        sol = ff.result(*p)
        _, gap = ff.assess(sol, *p)
        # Project the numerical dual to a valid combination of chord rows.
        y = np.minimum(np.asarray(sol['u']), 0.)
        mix = -y[len(b):]
        require(mix.sum() > 0., 'Dual mass')
        c = (mix/mix.sum())@W
        lower = fw.support(c, A, b, ff.sparse(y[:len(b)]/mix.sum()))
        close(lower, sol['value'], 2.e-7)
        out.append(float(lower))
        if lower > 1. + 1.e-7:
            break
        outer, rhs = np.vstack([A,W]), np.r_[b,np.ones(len(W))]
        duals = [fw.solve(-e, outer, rhs)[1] for e in eye]
        U = np.minimum(U,upper(outer,rhs,duals))
    return out


def screen(cells, A, b, caps, fraction):
    pairs = [cells['inventory']] + [plus(cells['shared_'+k],
             times(cells['idle_shared_'+k], fraction)) for k in ROUTES]
    D = np.stack([width(p)/p[0] for p in pairs])
    return tighten(D, A, b, caps)


def study():
    width_data, routing, scale, gains, stage = map(read, [fw.OUT,rt.OUT,sc.OUT,ff.OUT,rt.st.OUT])
    for rec, mod in [(width_data,fw),(routing,rt),(scale,sc),(gains,ff),(stage,rt.st)]:
        check_hashes(rec,mod.FILES)
    market, src, limits = ff.sources()
    ref = dict(plan=PLAN,sha256_lf=fingerprints(FILES),limits=limits,cases={})
    log = []
    for cell, book in width_data['cases'].items():
        key, w, label = cell.split('/')
        require(w==PLAN['target'] and float(label)==PLAN['tolerance'], 'Coverage')
        g, target = sc.data(key,w,stage,market,src)
        norm = np.sqrt(scale['price_variance'][w]/g[:,0])
        n = sc.qa.PERIODS[w][1]
        cells = accounts(key, n, norm, routing['cases'][cell])
        A,b,E,z = sc.constraints(g,target,float(label))
        J,K = gains['cases'][key],stage['cases'][key]
        C,r = ff.compile_window(dict(H=np.column_stack([J['H'],K['H']]),r=J['r']+K['r']),g)
        cap = limits[PLAN['ceiling']]
        M = np.vstack([A,C-cap*r,-C-cap*r])
        h = np.r_[b,np.zeros(6)]
        cert = book[PLAN['ceiling']]['caps']
        toll = np.square(width(cells['toll_all'])/cells['toll_all'][0])
        sol = ff.result(toll,A,b,E,z)
        ff.assess(sol,toll,A,b,E,z)
        lower = fw.support(toll,A,b,ff.sparse(np.minimum(sol['u'],0.)))
        result = ref['cases'][cell] = dict(toll_bound=float(np.sqrt(lower)),
                 no_extra=screen(cells,M,h,cert,0.),
                 extra=screen(cells,M,h,cert,PLAN['idle_fraction']),examples={})
        print(cell, result['toll_bound'],result['no_extra'],result['extra'],flush=True)
        for k in [*book,'shared']:
            x = fw.dense(PLAN['line_columns'] if k=='shared' else book[k]['witness'],len(g))
            limit = limits['max' if k=='shared' else k]
            close(x.sum(),1.,1.e-10)
            require(min(x)>=0. and (A@x-b).max()<=1.e-9 and r@x>0., 'Same moment targets')
            position = float(abs(C@x).max()/(r@x))
            require(limit is None or position<=limit+1.e-8,'Position')
            case = evaluate(cells,x)
            if k != 'shared':
                for name,value in routing['cases'][cell]['witnesses'][k].items():
                    close(value,case['ratios'][name],1.e-8)
            case.update(position=position, errors=(A[:3]@x).tolist(),
                        signals={sc.PLAN['labels'][j]:float(norm[j]*np.sqrt(x[j])) for j in np.flatnonzero(x)})
            result['examples'][k] = case
            row = dict(model=key, mix=k, position=position, shift=case['adjusted_share'],
                       dedicated=max(case['dedicated_extra'].values()),shared=max(case['shared_extra'].values()))
            log.append(row)
            print(row,flush=True)
    return ref,log


def validate(ref):
    check_hashes(ref,FILES)
    old = read(rt.OUT)
    require(ref['plan']==PLAN and list(ref['cases'])==list(old['cases']), 'Cases')
    for key,u in ref['cases'].items():
        require(u['toll_bound']>1. and min(u['no_extra'][-1],u['extra'][-1])>1., 'Rejection checks')
        require(list(u['examples'])==[*fw.PLAN['caps'],'shared'], 'Mixtures')
        for tag,v in u['examples'].items():
            ratio = v['ratios']
            require(max(abs(i) for i in v['errors'])<=PLAN['tolerance']+1.e-9 and
                    max(ratio['shared_all'],ratio['inventory'])<1. and ratio['toll_all']>1.,
                    'Aggregate checks')
            close(v['adjusted_share'],max(v['moved_toll'].values()),1.e-12)
            for line in ROUTES:
                require(0.<=v['shared_extra'][line]<=v['dedicated_extra'][line]+1.e-12<=1.+1.e-12,
                        'More flexible set')
                require((ratio['shared_'+line]>1.)==(v['shared_extra'][line]>0.),'Line reach')
            if tag=='shared':
                require(v['adjusted_share']==0. and ref['limits']['median']<v['position']<=ref['limits']['max'],
                        'Unconstrained example')
            else:
                require(v['adjusted_share']>0., 'Route reassignment')
    return ref


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    private_directory(args.out)
    record,table = study()
    final = finish(args.out,validate(record),{'physical.csv':table})
    if args.publish:
        write_json(OUT,final)
