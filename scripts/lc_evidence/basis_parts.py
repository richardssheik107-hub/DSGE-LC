"""Frozen G6 pricing and inventory accounting, on the original paired quote histories."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import inspect
from pathlib import Path

import numpy as np

from . import main_candidate as mc, market_joint as joint
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

wr, fa = mc.pc.wr, mc.fa
OUT = VERIFY/'lc_evidence_basis_parts_20261223.json'
CORE = list(dict.fromkeys([*mc.FILES, mc.OUT, *wr.FILES, wr.OUT]))
FILES = list(dict.fromkeys([*CORE, *joint.FILES, joint.OUT, Path(__file__).resolve()]))
RUN = dict(roles=mc.ROLES, tape=wr.wr.PLAN, start=53, stop=69, limits=mc.PLAN['limits'],
           branches=16, replay_atol=1.e-11, rule='Every second path starting at zero within '
           'each batch. Optional full replay includes odd paths as well. No screening.')


def signature(stride):
    require(stride in (1, 2), 'Prescribed subsample or complete replay')
    code = '\n'.join(inspect.getsource(f) for f in (signature, price_terms, replay, archive))
    return dict(run=RUN, stride=stride, sha256_lf=fingerprints(CORE),
                simulation_sha256=sha256(code.encode('utf8')).hexdigest())


def price_terms(m, z, future, cur, child, inventory_error):
    """Compute conditional means, marginal-utility prices, and the inventory FOC terms."""
    p, s, h = m.p, m.p.inventory_survival, m.share
    P, F = z['spot'], z['forward']
    nxt = future['spot'].reshape(len(P), -1)
    forecast = nxt @ m.prob
    cc = future['consumption'].reshape(len(P), -1, 4)/z['consumption'][:, None, :]
    w = m.prob[None, :, None]*p.beta*cc[:, :, 1:]**(-np.array(p.gamma[1:]))
    prices = (w*nxt[:, :, None]).sum(1)/w.sum(1)
    wi = w[:, :, 0]
    sw = s*wi.sum(1)

    def weighted(key):
        return (wi*child[key].reshape(nxt.shape)).sum(1)

    # Each term is in price levels. They add to Q_I-P, where Q_I is the
    # producer's normalized marginal-utility-weighted expected next price.
    terms = dict(discount=P*(1.-sw)/sw, storage=(p.storage_linear+p.storage_quadratic*z['inv'])/sw,
                 rush_now=-h*cur['U']/sw, rush_next=-s*(1.-h)*weighted('U')/sw,
                 adjust_now=cur['adjust_i']/sw, adjust_next=-weighted('adjust_i')/sw,
                 inventory_error=-inventory_error/sw)
    np.testing.assert_allclose(sum(terms.values()), prices[:, 0]-P, atol=5.e-15, rtol=0.)
    return dict(forecast=forecast, price_I=prices[:, 0], price_D=prices[:, 1], price_F=prices[:, 2],
                premium=forecast-F, **terms)


def replay(base, role, stride):
    root = base/'夜间推进_20261223'
    key = RUN['roles'][role]
    ref = mc.fw.inputs()[key][0]
    info, old = wr.repack(root/'双窗实物B'/key, key, ref)
    require(info['valid'] and info['rows']==read(wr.OUT)['cases'][key]['rows'], 'Original archive')
    with mc.tr.settings() if key in mc.tr.KEYS else nullcontext():
        m, rule, meta = mc.tr.pr.load_rule(key, root/'原料投影政策', root/'原料随机')
    require(m.storage and meta['policy']==ref['policy'] and meta['correction']==ref['frozen'],
            'Frozen policy and correction')
    fa.check_model(m)
    indices = np.arange(0, len(old), stride)
    tape = wr.wr.tape().reshape(-1, 69)[indices]
    state = np.tile(m.base, (len(indices), 1))
    state[:, :4] += m.eps[tape[:, 0]]*m.p.shock_scales
    records = []
    error = 0.
    for t in range(RUN['stop']):
        z = rule(state)
        current = np.column_stack([z[k] for k in wr.fo.pc.KEYS])
        error = max(error, float(np.max(np.abs(current-old[indices, t]))))
        require(error < RUN['replay_atol'], 'Different decision history')
        y = m.successors(state, z)
        if t % 10 == 0 or t >= RUN['start']:
            print(role, t, 'max replay gap', error, flush=True)
        if t >= RUN['start']:
            flat = y.reshape(-1, m.ns)
            future = rule(flat)
            cur, child = fa.detail(m, state, z), fa.detail(m, flat, future)
            checks = list(fa.branches(m, state, z, y, future, cur, child))
            terms = price_terms(m, z, future, cur, child, np.array([r['inventory'] for r in checks]))
            np.testing.assert_allclose(terms['forecast'], [r['forecast'] for r in checks],
                                       rtol=0., atol=1.e-15)
            for j, (i, check) in enumerate(zip(indices, checks, strict=True)):
                records.append(dict(path=int(i), t=t, peak=check['peak'], floor=check['floor'],
                                    settlement=check['settlement'], binding=check['binding'],
                                    **{k:float(v[j]) for k, v in terms.items()}))
        if t+1 < RUN['stop']:
            state = y[np.arange(len(indices)), tape[:, t+1]]
    require(digest(root/'原料投影政策'/key/'rule.npz')==ref['frozen'] and
            digest(root/'原料随机'/key/'order6.npz')==ref['policy'], 'Frozen rules after replay')
    return dict(policy=ref['policy'], correction=ref['frozen'], panel=info['rows'],
                error=error, decisions=int(len(indices)*RUN['stop'])), records


def archive(base, out, stride):
    private_directory(out)
    meta = signature(stride)
    for role in RUN['roles']:
        target = private_directory(out/role)
        header, panel = replay(base, role, stride)
        finish(target, dict(meta, role=role, source=header), {'terms.csv':panel})
    require(signature(stride)==meta, 'Source drift during replay')


COLUMNS = ['discount', 'storage', 'rush_now', 'rush_next', 'adjust_now', 'adjust_next', 'inventory_error']
WINDOWS = ['short', 'matched', 'quotes']
PLAN = dict(run=RUN, windows={k:joint.WINDOWS[k] for k in WINDOWS}, shares=joint.SHARES,
            residual='within history on 1, dlog(real spot), dlog(three-route production)',
            split='log(F/P) = log(E[P_next]/P) - log(E[P_next]/F)',
            euler=COLUMNS, norm='unit inventory residual vs each residual divided by basis norm',
            support='No repricing or equilibrium change. Realized returns are not expectations. '
                    'All gap bounds compare one residual at fixed controls, not parameters.')


def inputs(base, src, role, stride, tape):
    folder = src/role
    audit = read(folder/'audit.json')
    require(all(audit[k] == v for k, v in signature(stride).items()) and audit['role']==role,
            'Replay provenance')
    key = RUN['roles'][role]
    prior = read(wr.OUT)['cases'][key]
    ref, info = mc.fw.inputs()[key][0], audit['source']
    paths = np.arange(0, len(tape['spot']), stride)
    require(info['policy']==ref['policy'] and info['correction']==ref['frozen'] and
            info['panel']==prior['rows'] and info['error']<RUN['replay_atol'] and
            info['decisions']==len(paths)*69, 'Identical tapes and policies')
    data = rows(folder/'terms.csv', audit['local_sha256']['terms.csv'])
    require([(int(r['t']), int(r['path'])) for r in data] ==
            [(t, i) for t in range(RUN['start'], RUN['stop']) for i in paths], 'Complete panel')
    z = {k:v[paths] for k, v in tape.items()}
    for k in data[0]:
        if k not in ('binding','path','t'):
            z[k] = np.array([float(row[k]) for row in data]).reshape(16, -1).T
    require(all(np.isfinite(v).all() for v in z.values()), 'Finite histories')
    # The archive had conditional forecasts only at predetermined checkpoints.
    original = base/'夜间推进_20261223/双窗实物B'/key/'audit.json'
    require(digest(original)==prior['archive'], 'Original probes')
    gaps = [abs(z['forecast'][i//stride, r['t']-RUN['start']]-item['forecast'])
            for r in read(original)['checks'] if r['t'] >= RUN['start']
            for i, item in zip(wr.wr.PLAN['probe_paths'], r['rows'], strict=True)]
    require(len(gaps)==12 and max(gaps)<RUN['replay_atol'], 'Conditional price on original probes')
    np.testing.assert_allclose(z['premium'], z['forecast']-z['forward'][:, 1:], rtol=0., atol=1.e-15)
    np.testing.assert_allclose(sum(z[k] for k in COLUMNS), z['price_I']-z['spot'][:, 1:],
                               rtol=0., atol=5.e-15)
    a, b = RUN['limits']
    valid = (z['floor']>0.) & (z['peak']<=a) & (abs(z['settlement'])<=b)
    quote_gap = max(np.max(abs(z['price_'+k]-z['forward'][:, 1:])) for k in 'IDF')
    evidence = dict(info, terms_sha256=audit['local_sha256']['terms.csv'],
                    probes=len(gaps), forecast_gap=float(max(gaps)), nodes=valid.size,
                    successors=valid.size*RUN['branches'], failed=int(np.sum(~valid)),
                    peak=float(z['peak'].max()), floor=float(z['floor'].min()),
                    settlement=float(np.max(abs(z['settlement']))), foc_price_gap=float(quote_gap),
                    premium_range=[float(np.min(z['premium'])), float(np.max(z['premium']))])
    return z, evidence


def norm(x):
    return np.linalg.norm(x, axis=1)


def residualizer(tape):
    """Remove exactly the common span, using a batched SVD independently of section 207."""
    p, q = tape[:, :, 0], tape[:, :, 1]
    design = np.stack([np.ones_like(p), p, q], axis=2)
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    require(np.isfinite(s).all() and np.max(s[:, 0]/s[:, -1])<1.e8, 'Rank of controls')

    def residual(y):
        require(np.shape(y)==p.shape and np.isfinite(y).all(), 'Rectangular panel')
        return y-(u@(u.swapaxes(1, 2)@y[:, :, None]))[:, :, 0]

    return residual


def unit(x):
    size = norm(x)
    require(np.min(size)>1.e-10, 'Degenerate residual')
    return x/size[:, None]


def dot(x, y):
    return (x*y).sum(1)


def survey_check(tape, future):
    """Only realized spot changes are observed. No risk-premium proxy is inferred here."""
    res = residualizer(tape)
    stock, b, actual = map(res, (tape[:, :, 2], tape[:, :, 3], future))
    return np.column_stack([dot(unit(stock), unit(b)), dot(unit(stock), unit(actual)),
                            dot(unit(stock), actual)/norm(b), dot(unit(stock), b-actual)/norm(b)])


def price_split(P, F, expected, components, price_I):
    """Logarithmic divided difference preserves the inventory equation in levels."""
    require(np.min([P, F, expected, price_I])>0., 'Positive prices')
    basis = np.log(F/P)
    forecast = np.log1p((expected-P)/P)
    premium = np.log1p((expected-F)/F)
    scale = np.divide(forecast, expected-P, out=1./P, where=expected!=P)
    values = {k:scale*v for k, v in components.items()}
    values['sdf'] = scale*(expected-price_I)
    np.testing.assert_allclose(basis, forecast-premium, atol=2.e-15, rtol=0.)
    np.testing.assert_allclose(sum(values.values()), forecast, atol=2.e-14, rtol=0.)
    return dict(basis=basis, forecast=forecast, premium=premium, **values)


def decompose(tape, prices):
    """All covariances share the same controls, dates, and total basis denominator."""
    res = residualizer(tape)
    r = {k:res(v) for k,v in prices.items()}
    b, g, d = (r[k] for k in ('basis', 'forecast', 'premium'))
    i = unit(res(tape[:, :, 2]))
    np.testing.assert_allclose(prices['basis'], tape[:, :, 3], rtol=0., atol=1.e-14)

    def cov(x):
        return dot(i, x)/norm(b)

    parts = {k:cov(v) for k,v in r.items()}
    parts.update(rho_forecast=dot(i, unit(g)), direction=norm(unit(b)-unit(g)), risk_bound=norm(d)/norm(b),
                 g_var=dot(g,g)/dot(b,b), d_var=dot(d,d)/dot(b,b), cross=-2.*dot(g,d)/dot(b,b),
                 adjust=parts['adjust_now']+parts['adjust_next'], rush=parts['rush_now']+parts['rush_next'])
    np.testing.assert_allclose(parts['g_var']+parts['d_var']+parts['cross'], 1., atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(parts['forecast']-parts['premium'], parts['basis'], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(sum(parts[k] for k in COLUMNS+['sdf']), parts['forecast'],
                               atol=1.e-10, rtol=0.)
    require(np.all(abs(parts['basis']-parts['rho_forecast'])<=parts['direction']+1.e-12) and
            np.all(abs(parts['premium'])<=parts['risk_bound']+1.e-12), 'Projection bounds')
    return parts


def summary(x):
    return [float(np.min(x)), float(np.mean(x)), float(np.max(x))]


def evaluate(z, role, stride, market):
    P, F = z['spot'][:, 1:], z['forward'][:, 1:]
    prices = price_split(P, F, z['forecast'], {k:z[k] for k in COLUMNS}, z['price_I'])
    series = {k:joint.model(z, fraction) for k, fraction in PLAN['shares'].items()}
    records, report = [], {}
    for name, (a, b) in PLAN['windows'].items():
        within = {k:v[:, a:b] for k, v in prices.items()}
        signs = market[name]['omissions'][role+'/0']
        group = dict(views={})
        for label, data in series.items():
            x = data[:, a:b]
            parts = decompose(x, within)
            np.testing.assert_allclose(parts['basis'], joint.profiles(x)[:, 6], rtol=0., atol=1.e-11)
            if b <= 15:
                actual = survey_check(x, data[:, a+1:b+1, 0])
                parts['rho_realized'] = actual[:, 1]
                parts['realized'] = actual[:, 2]
                parts['quote_minus_realized'] = actual[:, 3]
            for j in range(len(x)):
                records.append(dict(role=role, window=name, view=label, path=j*stride,
                                    **dict({'rho_realized':None, 'realized':None, 'quote_minus_realized':None},
                                           **{k:float(v[j]) for k,v in parts.items()})))
            group['views'][label] = {k:summary(v) for k,v in parts.items()}
        # Cauchy-Schwarz over ANY nondegenerate projected inventory vector.
        # Use 207's uniform bound across all 256 paths, hence valid on this subset.
        shift = float(max(parts['direction']))
        group.update(max_angle_chord=shift, margin=signs['margin']-shift,
                     required=signs['adjustment_lower'][0], risk_scale=float(max(parts['risk_bound'])))
        report[name] = group
    return report, records


def observations(base, market):
    panel, next_p, _, _ = joint.observations(base, base/'夜间推进_20261223')
    found, record = {}, []
    for name in ('short', 'matched'):
        a,b = PLAN['windows'][name]
        realized = survey_check(panel[:, a:b], next_p[:, a:b])
        np.testing.assert_allclose(realized[:, 0], market[name]['observed'], atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(realized[:, 0], realized[:, 2]+realized[:, 3], atol=1.e-11, rtol=0.)
        found[name] = dict(primary=realized[joint.PLAN['primary']].tolist(),
                           next_spot_rho=summary(realized[:, 1]))
        for key, (basis, rho, actual, gap) in zip(joint.LABELS, realized, strict=True):
            record.append(dict(window=name, view=key, basis=basis, rho_next=rho,
                               realized=actual, quote_minus_realized=gap))
    return found, record


def signed_floor(x, grid, error):
    """Extend 207 to negative numerators by bounding the inventory norm also from below."""
    b, i = joint.residual_pair(x, grid)
    n = int(np.sqrt(error.shape[-1]))
    shape = (len(i), n+1, n+1)
    dots = (b*i).sum(1).reshape(shape)
    norms = norm(i).reshape(shape)
    slack = norm(error).reshape(-1, n, n)+joint.PLAN['guard']
    low = joint.corner(dots, np.minimum)-slack
    high_norm = joint.corner(norms, np.maximum)+slack
    cells = i.reshape(len(i), i.shape[1], n+1, n+1)
    # Project all four corners on the unit vector at the lower-left corner.
    # The smallest projected length minus interpolation error bounds every norm.
    axis = cells[:, :, :-1, :-1]/norms[:, None, :-1, :-1]
    low_norm = np.minimum.reduce([(axis*cells[:, :, j:j+n, k:k+n]).sum(1)
                                  for j in (0,1) for k in (0,1)])-slack
    require(np.min(low_norm)>0., 'Inventory lower norm not certified')
    floor = np.maximum(-1., low/np.where(low>=0., high_norm, low_norm)).min((1,2))
    vertex = (dots/norms).min((1,2))
    require(np.all(floor<=vertex+1.e-12), 'Signed envelope')
    return floor, vertex


def realized_all(history, actual):
    """All 256 original paths have realized returns. No missing E[P'] is imputed."""
    grid, error = joint.surface(history, joint.PLAN['grid'])
    results = {}
    for name, empirical in actual.items():
        a, b = PLAN['windows'][name]
        views = {}
        for label, fraction in PLAN['shares'].items():
            x = joint.model(history, fraction)
            sample = x[:, a:b].copy()
            sample[:, :, 3] = x[:, a+1:b+1, 0]
            views[label] = summary(joint.profiles(sample)[:, 6])
        floor, vertex = signed_floor(sample, grid[:, a:b], error[:, a:b])
        def count(cap):
            return [int(np.sum(v>cap+joint.PLAN['separation'])) for v in (floor, vertex)]
        results[name] = dict(n=len(sample), views=views, floor=float(floor.min()), vertex=float(vertex.min()),
                             primary=count(max(v[1] for v in empirical['primary'])),
                             all_dates=count(empirical['next_spot_rho'][2]))
    return results


def validate(v):
    check_hashes(v, FILES)
    market = joint.validate(read(joint.OUT))['windows']
    require(v['plan']==PLAN and v['stride'] in (1,2) and not v['estimation_ready'] and
            list(v['cases'])==list(mc.ROLES), 'Locked research scope')
    n = joint.PLAN['paths']//v['stride']
    for name in ('short', 'matched'):
        r = v['actual'][name]
        pairs = np.asarray(r['primary'])
        require(pairs.shape==(2,4) and abs(pairs[:, :2]).max()<=1., 'Survey comparison')
        np.testing.assert_allclose(pairs[:, 0], pairs[:, 2]+pairs[:, 3], atol=1.e-11)
        np.testing.assert_allclose(pairs[:, 0], np.array(market[name]['observed'])[joint.PLAN['primary']],
                                   atol=1.e-11)
    for role, key in mc.ROLES.items():
        g = v['cases'][role]
        ref = mc.fw.inputs()[key][0]
        require(g['policy']==ref['policy'] and g['correction']==ref['frozen'] and
                g['panel']==read(wr.OUT)['cases'][key]['rows'] and
                g['nodes']==16*n and g['successors']==16*16*n and g['decisions']==69*n and
                g['probes']==12 and max(g['forecast_gap'],g['error'])<RUN['replay_atol'] and
                g['failed']==0 and g['floor']>0. and g['peak']<=RUN['limits'][0] and
                g['settlement']<=RUN['limits'][1], 'No failed or missing histories')
        require(list(g['windows'])==WINDOWS and list(g['realized_all'])==['short','matched'], 'All windows')
        for name, data in g['realized_all'].items():
            actual = v['actual'][name]
            require(data['n']==joint.PLAN['paths'] and list(data['views'])==list(PLAN['shares']) and
                    data['floor']<=data['vertex']<=min(t[0] for t in data['views'].values())+1.e-11 and
                    all(u<=v for u,v in zip(data['all_dates'],data['primary'],strict=True)), 'Realized bounds')
            for k, cap in [('primary',max(t[1] for t in actual['primary'])),
                           ('all_dates',actual['next_spot_rho'][2])]:
                lo, hi = data[k]
                threshold = cap+joint.PLAN['separation']
                require(0<=lo<=hi<=data['n'] and (lo==data['n'])==(data['floor']>threshold) and
                        (hi==data['n'])==(data['vertex']>threshold), 'Realized coverage')
        for name, entry in g['windows'].items():
            prior = market[name]['omissions'][role+'/0']
            require(entry['required']==prior['adjustment_lower'][0] and
                    entry['margin']==prior['margin']-entry['max_angle_chord'] and
                    list(entry['views'])==list(PLAN['shares']), 'Robustness comparison')
            for s in entry['views'].values():
                require(s['basis'][0]>=prior['lo'] and s['risk_bound'][2]==entry['risk_scale'] and
                        s['direction'][2]==entry['max_angle_chord'] and
                        ('rho_realized' in s)==(name!='quotes') and
                        all(x<=y+1.e-12 and y<=z+1.e-12 for x,y,z in s.values()), 'History extrema')
                def avg(k):
                    return s[k][1]
                gaps = [avg('basis')-avg('forecast')+avg('premium'),
                        sum(avg(k) for k in COLUMNS+['sdf'])-avg('forecast'),
                        avg('g_var')+avg('d_var')+avg('cross')-1.,
                        avg('adjust')-avg('adjust_now')-avg('adjust_next'),
                        avg('rush')-avg('rush_now')-avg('rush_next')]
                if name!='quotes':
                    gaps.append(avg('basis')-avg('realized')-avg('quote_minus_realized'))
                require(np.max(np.abs(gaps))<1.e-10 and
                        abs(avg('basis')-avg('rho_forecast'))<=avg('direction')+1.e-12 and
                        abs(avg('premium'))<=avg('risk_bound')+1.e-12, 'Projection identities')
    return v


def run(base, src, out, stride=2):
    private_directory(out)
    market = joint.validate(read(joint.OUT))['windows']
    actual, surveys = observations(base, market)
    cases, panel = {}, []
    histories = joint.histories(base/'夜间推进_20261223')
    for role in RUN['roles']:
        z, info = inputs(base, src, role, stride, histories[role])
        require(info['failed']==0, 'Invalid histories retained in replay, withhold accounting')
        info['realized_all'] = realized_all(histories[role], actual)
        info['windows'], detail = evaluate(z, role, stride, market)
        panel.extend(detail)
        cases[role] = info
    record = dict(plan=PLAN, stride=stride, actual=actual, cases=cases, estimation_ready=False,
                  sha256_lf=fingerprints(FILES))
    return finish(out, validate(record), {'observed.csv':surveys, 'profiles.csv':panel})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--publish', action='store_true')
    opt = parser.parse_args()
    step = 1 if opt.full else 2
    if not opt.reuse:
        archive(opt.base, opt.replay, step)
    result = run(opt.base, opt.replay, opt.out, step)
    if opt.publish:
        write_json(OUT, result)
