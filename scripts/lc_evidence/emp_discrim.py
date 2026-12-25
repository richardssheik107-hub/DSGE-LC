"""Value of additional plant surveys for 37 fixed local rules (#332).

Only synthetic comparisons. Policies, signs and historical denominators are
frozen before the exercise. No actual shipments are inferred from imports.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from . import emp_shape as sh
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_emp_discrim_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*sh.FILES, sh.OUT, DOC, Path(__file__).resolve()]))
es = sh.sc.sp
FAM = np.asarray(sh.sc.KEYS)
PURE = np.flatnonzero(np.isin(FAM, ('slots', 'arrivals')))
L, N, B, H = sh.L, sh.N, sh.B, PLAN['extended_output_only']
COL = PLAN['channels']
VIEWS = {k: [0, 1, 2] + v for k, v in PLAN['views'].items()}
LEVELS = [*PLAN['levels'], H]
NOISE = [(k, a) for k, values in PLAN['noise'].items() for a in values]
RULE = PLAN['cutoff']*N


def inputs(folder, shape):
    require(digest(sh.OUT, True)==PLAN['shape_lf'] and
            digest(sh.sc.OUT, True)==PLAN['screen_lf'], 'Pre-existing certificates')
    prev = sh.sc.validate(read(sh.sc.OUT))
    old = sh.validate(read(sh.OUT))
    require((PLAN['replications'], PLAN['start'], PLAN['seed'], PLAN['levels'])==
            (N, B, sh.PLAN['seed'], list(sh.HORIZONS)) and L==37 and
            len(PURE)==24, 'Unchanged paired design')
    expected = {}
    for r in rows(shape/'confusion.csv', old['local_sha256']['confusion.csv']):
        if r['view']=='routes' and float(r['noise'])>0.:
            key = (int(r['levels']), float(r['noise']), int(r['i']))
            expected[key] = [int(r['as_'+str(i)]) for i in range(L)]
    require(len(expected)==6*L, 'Original 329 classifications')
    loaded = [es.load(folder, i) for i in range(L)]
    require([r['artifact'] for r, _ in loaded]==[r['artifact'] for r in prev['records']],
            'Exactly the same local artifacts as 324/329')
    return expected, [z for _, z in loaded]


def measurements(i, z):
    """Map scaled states to log-level deviations, including the actual receipt choice."""
    m = es.Local(i)
    G, T = z['G'], z['T']
    d = np.zeros((4, m.ns))
    d[m.active, es.D:] = np.diag(m.scale[es.D:])
    active = G[19:21]
    # At the anchor raw_buy=1, end=0 and the physical reserve is 1+end.
    # The opening balance next period receives NO fresh innovation directly.
    buy = G[22:24]+d[2:]
    end = T[25:27]*m.scale[25:27, None]
    require(not z['W'][25:27].any() and
            np.max(abs(buy-z['M'][15:17])) < 1.e-11, 'Input receipt / balance timing')
    A = np.vstack((z['M'][:3], buy, end, active+d[:2], active))
    require(A.shape==(len(COL), m.ns) and np.isfinite(A).all(), 'Survey maps')

    def direct(direction):
        _, a = es.evaluate(m, dict(holdings=z['h'], policy=G), direction)
        hours = np.column_stack([a['a_sc'], a['a_mica']])
        # Take the operating capability left after removing client slots
        # from the route total. Do not use output / production as capacity.
        total = np.column_stack([a['feed_sc'], a['feed_mica']])
        own = total - m.usable*m.ded*m.mix[:2]*hours
        y = np.column_stack([a['q_sc'], a['q_mica'], a['q_salt'], a['raw_buy'],
                             1.+a['raw_end'], own, hours])
        require(y.min()>0., 'Positive level denominators')
        return np.log(y[0])

    step = PLAN['step']
    direct_map = np.array([(direct(e)-direct(-e))/(2*step)
                           for e in step*np.eye(m.ns)]).T
    error = float(np.max(abs(direct_map-A)))
    require(error < PLAN['derivative_gate'], 'Survey finite differences')
    return A, error


def draws():
    n = max(sh.HORIZONS)
    gen = np.random.default_rng(PLAN['seed'])
    old = gen.choice([-1., 1.], size=(N, B+n, 8))
    out = gen.choice([-1., 1.], size=(N, n, 3))
    gen = np.random.default_rng(PLAN['extra_seed'])
    tail = gen.choice([-1., 1.], size=(N, H-n, 8))
    tail_err = gen.choice([-1., 1.], size=(N, H-n, 3))
    extra = gen.choice([-1., 1.], size=(N, H, len(COL)-3))
    return np.concatenate([old, tail], axis=1), np.concatenate(
        [np.concatenate([out, tail_err], axis=1), extra], axis=2)


def covariance(z, D):
    """All dated responses; preserve nonstationary directions and the 20-period burn."""
    n = D.shape[1]
    k = len(z['M'])
    W = z['W']
    resp = []
    for _ in range(n+B):
        resp.append(z['M']@W)
        W = z['T']@W
    lag = np.arange(B, n+B)[:, None]-np.arange(n+B)
    weights = np.where((lag>=0)[:, :, None, None], np.stack(resp)[lag], 0.)
    weights = weights.transpose(0, 2, 1, 3).reshape(n, -1)
    exposure = (D@weights).reshape(k*len(D), -1)
    V = exposure@exposure.T
    signal = np.sqrt(np.diag(V).reshape(-1, k).mean(axis=0))
    pooled = float(np.sqrt(np.mean(signal[:3]**2)))
    require(np.isfinite(signal).all() and pooled>0., 'Positive pooled production dispersion')
    return V, signal, pooled


def noise_sd(regime, value, pooled):
    """Per observation log-level SD, before first differencing."""
    require(regime in PLAN['noise'] and value>0. and pooled>0., 'Fixed errors')
    return float(value*pooled/np.sqrt(2.) if regime=='relative' else value)


def window(n, models, tape, err):
    D = sh.contrast(n)
    k = 3 if n==H else len(COL)
    X = np.empty((L, N, n-2, k))
    blocks = []
    for i, model in enumerate(models):
        z = dict(model, M=model['M'][:k])
        X[i] = D@sh.sc.simulate(z, i, tape[:, :n+B])
        blocks.append(covariance(z, D))
    return D, X, blocks, D@err[:, :n, :k]


def kernel(V, noise, sd):
    A = V + (sd*sd)*noise
    eig = np.linalg.eigvalsh(A)
    cond = float(eig[-1]/eig[0]) if eig[0]>0 else None
    if cond is None or cond>PLAN['cond_max']:
        return None, cond
    R = np.linalg.cholesky(A)
    W = solve_triangular(R, np.eye(len(R)), lower=True)
    return (W, float(2.*np.log(np.diag(R)).sum()), sd), cond


def classify(X, err, kernels):
    """Same observations scored by all 37 rules. Conditional pair scores use known rho,sigma."""
    hits = np.empty((L, N), dtype=np.int16)
    binary = np.full(L, -1, dtype=int)
    paired = np.full(L, -1, dtype=int)
    for i in range(L):
        v = X[i] + kernels[i][2]*err
        scores = sh.scores(v, kernels)
        hits[i] = scores.argmin(1)
        if i in PURE:
            best = PURE[scores[:, PURE].argmin(1)]
            binary[i] = np.sum(FAM[best]==FAM[i])
            pair = [j for j in PURE if es.CASES[i][1:]==es.CASES[j][1:]]
            require(len(pair)==2 and FAM[pair[0]]!=FAM[pair[1]], 'Same rho, sigma')
            paired[i] = np.sum(np.array(pair)[scores[:, pair].argmin(1)]==i)
    return hits, binary, paired


def stats(primary, pair, binary, exact):
    fine = pair[PURE]
    simple = binary[PURE]
    unrestricted = primary[PURE]
    s = {}
    for key, counts in [('family', primary), ('joint', exact), ('pure', unrestricted),
                        ('binary', simple), ('pair', fine)]:
        s['min_'+key] = int(counts.min())
        s['pass_'+key] = int((counts>=RULE).sum())
        s['mean_'+key] = float(counts.mean()/N)
    for j in (9, 21):
        require(es.CASES[j][1:]==(.8, .005) and j in PURE, 'Reference alternatives')
        for label, counts in [('family', primary), ('joint', exact), ('pair', pair),
                              ('binary', binary)]:
            s[label+'_'+str(j)] = int(counts[j])
    s['pass_all'] = bool(s['min_joint']>=RULE and s['min_family']>=RULE)
    return s

def run_view(data, desc):
    D, raw, blocks, errors = data
    cols = VIEWS[desc['view']]
    k = len(cols)
    J = np.arange(raw.shape[-1]*len(D)).reshape(len(D), -1)[:, cols].ravel()
    scale = np.kron(D@D.T, np.eye(k))
    sd = [noise_sd(desc['regime'], desc['noise'], pooled) for _, _, pooled in blocks]
    kernels, cond = zip(*(kernel(v[np.ix_(J, J)], scale, a)
                          for (v, _, _), a in zip(blocks, sd, strict=True)), strict=True)
    bad = [int(i) for i, v in enumerate(kernels) if v is None]
    row = dict(desc, bad=bad, max_condition=max((c for c in cond if c is not None), default=None),
               level_noise_min=min(sd), level_noise_max=max(sd))
    if bad:
        return row, None, []
    y = np.take(raw, cols, axis=3).reshape(L, N, -1)
    err = np.take(errors, cols, axis=2).reshape(N, -1)
    hits, binary, pair = classify(y, err, kernels)
    counts = np.stack([np.bincount(x, minlength=L) for x in hits])
    family = np.sum(FAM[hits]==FAM[:, None], axis=1)
    joint = counts.diagonal()
    row.update(stats(family, pair, binary, joint))
    details = [dict(desc, i=i, level_sd=sd[i], condition=cond[i], family=family[i],
                    joint=joint[i], binary=binary[i], pair=pair[i],
                    **{'as_'+str(j):v for j, v in enumerate(counts[i])}) for i in range(L)]
    return row, hits, details


def keys():
    return [(n, r, a, view) for n in LEVELS for r, a in NOISE for view in VIEWS
            if n!=H or view=='production']


def matched(designs):
    """Paired changes in accuracy. Repetitions are shared across truths and windows."""
    table = []
    truth = np.arange(L)[:, None]
    for (n, r, a, view), out in designs.items():
        for pre in dict.fromkeys((n, 42, H)):
            base = designs[(pre, r, a, 'production')]
            if out is None or base is None:
                continue
            for key, theta, z, b in (('family', FAM[truth], FAM[out], FAM[base]),
                                     ('joint', truth, out, base)):
                hit, old = z==theta, b==theta
                plus = (hit & ~old).sum(1)
                minus = (~hit & old).sum(1)
                for i in range(L):
                    # Paired simulation SE of the difference in hit rates.
                    v = (plus[i]+minus[i]-(plus[i]-minus[i])**2/N)/(N*(N-1))
                    table.append(dict(levels=n, regime=r, noise=a, view=view, vs=pre, kind=key,
                                      i=i, won=plus[i], lost=minus[i], delta=(plus[i]-minus[i])/N,
                                      mcse=np.sqrt(v)))
    return table


def audit(folder, shape):
    old, rules = inputs(folder, shape)
    tape, err = draws()
    models, checks = [], []
    for i, z in enumerate(rules):
        A, error = measurements(i, z)
        models.append(dict(z, M=A))
        checks.append(error)
    print('All survey maps verified', max(checks), flush=True)
    designs, reports, confusion, signals = {}, [], [], []
    replay = 0
    for n in LEVELS:
        data = window(n, models, tape, err)
        for i, (_, signal, pooled) in enumerate(data[2]):
            signals.append(dict(levels=n, i=i, pooled=pooled,
                                **{c:(signal[j] if j<len(signal) else '')
                                   for j, c in enumerate(COL)}))
        for key in keys():
            if key[0]!=n:
                continue
            _, r, a, view = key
            desc = dict(levels=n, regime=r, noise=a, view=view)
            row, hits, detail = run_view(data, desc)
            if n!=H and view=='production' and r=='relative':
                require(hits is not None and all(np.array_equal(np.bincount(hits[i], minlength=L),
                        old[n, a, i]) for i in range(L)), 'Exactly reproduce 329 noisy classifications')
                replay += 1
            designs[key] = hits
            reports.append(row)
            confusion.extend(detail)
            print(n, r, a, view, 'family', row.get('pass_family'), 'joint', row.get('pass_joint'),
                  'pair', row.get('pass_pair'), 'bad', row['bad'], flush=True)
        del data
    matched_rows = matched(designs)
    info = dict(plan=PLAN, sha256_lf=fingerprints(FILES), maps=checks, replay=replay,
                candidates=L, designs=reports, synthetic_only=True, retrospective=True,
                estimation=False, rows=[len(signals), len(confusion), len(matched_rows)])
    return info, {'signal.csv':signals, 'confusion.csv':confusion, 'paired.csv':matched_rows}


def validate(v):
    check_hashes(v, FILES)
    require(v['plan']==PLAN and v['synthetic_only'] and v['retrospective'] and not v['estimation']
            and v['replay']==6 and v['candidates']==L and len(v['maps'])==L
            and 0<=min(v['maps'])<=max(v['maps'])<PLAN['derivative_gate'], 'Locked rule / maps')
    require([(s['levels'], s['regime'], s['noise'], s['view']) for s in v['designs']]==keys(),
            'All prespecified views')
    ok = set()
    for k, s in zip(keys(), v['designs'], strict=True):
        require(0.<s['level_noise_min']<=s['level_noise_max'], 'Positive error')
        if s['regime']=='level':
            require(s['level_noise_min']==s['level_noise_max']==s['noise'], 'Common log-level SD')
        if s['bad']:
            require(all(0<=i<L for i in s['bad']) and 'pass_all' not in s, 'Rejected whole design')
            continue
        ok.add(k)
        require(1.<=s['max_condition']<=PLAN['cond_max'], 'Condition cutoff')
        for name, count in [('family', L), ('joint', L), ('pure', len(PURE)),
                            ('binary', len(PURE)), ('pair', len(PURE))]:
            m, n = s['min_'+name], s['pass_'+name]
            require(0<=m<=N and 0<=n<=count and (m>=RULE)==(n==count) and
                    m/N<=s['mean_'+name]<=1., 'Accuracy bounds')
        require(s['pass_all']==(s['pass_joint']==L) and s['pass_joint']<=s['pass_family']
                and s['mean_joint']<=s['mean_family'] and s['min_joint']<=s['min_family'],
                'Family, exact and eligibility')
        for j in ('9', '21'):
            require(0<=s['joint_'+j]<=s['family_'+j]<=N and
                    0<=min(s['pair_'+j], s['binary_'+j])<=max(s['pair_'+j], s['binary_'+j])<=N,
                    'Matched comparison')
    count = sum((b, r, a, 'production') in ok for n, r, a, _ in ok for b in {n, 42, H})
    require(v['rows']==[L*len(LEVELS), L*len(ok), 2*L*count]
            and set(v['local_sha256'])=={'confusion.csv','signal.csv','paired.csv'}, 'All rows')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('folder', 'shape', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    dst = private_directory(args.out)
    certificate, tables = audit(args.folder, args.shape)
    validate(finish(dst, certificate, tables))
    if args.publish:
        write_json(OUT, certificate)
    else:
        require(certificate==read(OUT), 'Exact replication')
