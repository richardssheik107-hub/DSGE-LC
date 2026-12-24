"""LC 217: matched next spot, realized quote gap and conditional spot. No refit."""
import argparse
from pathlib import Path
import numpy as np

from . import long_market as lm, plant_coverage as pc
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require)

mj, lr = lm.mj, lm.lr
OUT = VERIFY / 'lc_evidence_realized_gap_20261224.json'
FILES = list(dict.fromkeys([*lm.FILES, lm.OUT, pc.REF, pc.EARLIER, Path(pc.__file__),
                           Path(__file__).resolve()]))
STARTS = dict(early=lm.STARTS['early_fixed'], late=lm.STARTS['late_fixed'],
              rolling=list(range(20, 104)))
FIELDS = ['ib', 'ig', 'ie', 'g_part', 'e_part', 'bg', 'sd_b', 'sd_g', 'sd_e', 'sd_p',
          'rmse_e', 'rmse_g', 'relative_rmse']
EXTRA = ['im', 'iu', 'm_part', 'u_part', 'risk_part', 'sd_m', 'sd_u', 'sd_risk']
PLAN = dict(groups=lm.PLAN['groups'], starts=STARTS, obs=mj.LABELS, primary=mj.PLAN['primary'],
            dates=mj.DATES[1:-1], horizons=15, levels=17, inventory=.5, metrics=FIELDS,
            simulated_only=EXTRA, excluded_origin=104, replay=lm.PLAN['replay'],
            lag=dict(dates=mj.DATES[2:16], timing=['same','lag'],
                     clock='Mysteel inventory pages, seen_label, not production reported.',
                     common='Both prior stock page stamps before both closes. Apply after differencing.',
                     metrics=['raw_ib','raw_ig','raw_ie','ib','ig','ie']),
            controls=['constant', 'delta_log_real_spot', 'delta_log_primary_tonnes'],
            timing='Quote at t; next LC expiry survey spot at tenth session t+1. Retrospective.',
            units='b=log(F/P), g=log(next/P), e=log(next/F). Model m=log(E[next]/P), u=g-m.',
            treatment='No deletion. Include failures and post-failure windows. No price conditioning.')


def stats(a):
    """a is windows x months x [p, q, i, b, g, e, (m, u, risk)]."""
    require(a.ndim == 3 and a.shape[2] in (6, 9) and a.shape[1] >= 5 and
            np.isfinite(a).all(), 'Unusable panel')
    n = a.shape[1]
    design = np.concatenate((np.ones_like(a[:, :, :1]), a[:, :, :2]), axis=2)
    Q, R = np.linalg.qr(design)
    require(np.linalg.cond(R).max() < 1.e8, 'Control rank')
    raw = a[:, :, 2:]
    res = raw - Q @ (Q.swapaxes(1, 2) @ raw)
    length = np.linalg.norm(res, axis=1)
    require(length[:, :4].min() > 1.e-10, 'Degenerate residual')
    dot = np.einsum('nt,ntk->nk', res[:, :, 0], res)
    # Every contribution uses the SAME denominator. Partial correlations do not add.
    part = dot / (length[:, :1] * length[:, 1:2])
    ib, ig, ie = (dot[:, :4] / (length[:, :1]*length[:, :4])).T[1:]
    p, _, _, b, g, e = np.moveaxis(a[:, :, :6], 2, 0)
    np.testing.assert_allclose(b, g-e, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(ib, part[:, 2]-part[:, 3], atol=1.e-10, rtol=0.)
    sd = lambda y: y.std(1, ddof=1)
    rms = lambda y: np.sqrt(np.mean(y*y, axis=1))
    bg = ((b-b.mean(1, keepdims=True))*(g-g.mean(1, keepdims=True))).sum(1)/((n-1)*sd(b)*sd(g))
    values = [ib, ig, ie, part[:, 2], part[:, 3], bg, sd(b), sd(g), sd(e), sd(p),
              rms(e), rms(g), rms(e)/rms(g)]
    if a.shape[2] == 9:
        m, u, r = np.moveaxis(a[:, :, 6:], 2, 0)
        require(length[:, 4:6].min() > 1.e-10, 'Conditional mean or surprise flat')
        np.testing.assert_allclose(m, g-u, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(b, m-r, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(ib, part[:, 4]-part[:, 6], atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(part[:, 2], part[:, 4]+part[:, 5], atol=1.e-10, rtol=0.)
        im, iu = (dot[:, 4:6] / (length[:, :1]*length[:, 4:6])).T
        values += [im, iu, part[:, 4], part[:, 5], part[:, 6], sd(m), sd(u), sd(r)]
    return np.column_stack(values)


def lagged(a, keep=None):
    """Compute lag BEFORE selecting any matched dates. Never bridge a missing month."""
    current = a[:, 1:, :6]
    lag = current.copy()
    lag[:, :, 2] = a[:, :-1, 2]
    if keep is not None:
        current, lag = current[:,keep], lag[:,keep]
    def metrics(x):
        mat = x[:, :, [2,3,4,5]]
        mat = mat-mat.mean(axis=1, keepdims=True)
        mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)
        corr = (mat[:, :, :1]*mat[:, :, 1:]).sum(1)
        return np.column_stack([corr, stats(x)[:, :3]])
    return np.stack([metrics(current), metrics(lag)], axis=1)


def stock_grid(base, calendar):
    """Verify the original monthly inventory snapshots, preserving the separate output clock."""
    text, _ = pc.publications(base)
    stock = read(pc.REF)['monthly']
    require(list(stock) == list(text) == mj.DATES, 'Full inventory source calendar')
    grid = {}
    for row in calendar:
        m = row['month']
        require(row['mysteel'] == text[m], 'Inventory page does not match the observed level')
        grid[m,row['slot']] = dict(row, inventory_at=stock[m]['seen_label'])
    require(len(grid) == len(calendar) == 204, 'Full quote calendar')
    return grid


def prior_stamp(grid, j, slot):
    return max(grid[mj.DATES[k],slot]['inventory_at'] for k in (j-2,j-1))


def common_positions(lag):
    dates = PLAN['lag']['dates']
    return [j for j,t in enumerate(dates) if all(t not in lag[slot]['late'] for slot in ('10','end'))]


def calendar_checks(grid, a):
    trials = lagged(a)
    result = {}
    for slot in ('10', 'end'):
        dates = PLAN['lag']['dates']
        days = [grid[t,slot]['day'] for t in dates]
        stamps = [prior_stamp(grid,j,slot) for j in range(2,16)]
        pairs = list(zip(dates,days,stamps,strict=True))
        result[slot] = dict(n=len(pairs), before=sum(v[:10]<d for _,d,v in pairs),
                            same_day=[v for _,d,v in pairs if v[:10]==d and v<d+' 15:00'],
                            late={t:dict(quote=d,stock=v) for t,d,v in pairs if v>=d+' 15:00'},
                            reports='Mysteel inventory page stamps, not first availability. SMM labels only.',
                            views={s:trials[mj.LABELS.index(s+'/close/'+slot)].tolist()
                                   for s in ('SMM','Mysteel')})
    keep = common_positions(result)
    common = lagged(a,keep)
    result['common'] = dict(positions=keep,dates=[dates[j] for j in keep])
    for slot in ('10','end'):
        result[slot]['common_views'] = {s:common[mj.LABELS.index(s+'/close/'+slot)].tolist()
                                        for s in ('SMM','Mysteel')}
    return result


def market(base):
    panel, real, calendar, flags = mj.observations(base, base/'夜间推进_20261223')
    x = panel[:, :15]
    grid = stock_grid(base,calendar)
    g, e, inflation, log = [], [], [], []
    for k, label in enumerate(PLAN['obs']):
        _, field, slot = label.split('/')
        levels = []
        for j, month in enumerate(PLAN['dates'], 1):
            a, end = grid[month, slot], grid[mj.DATES[j+1], '10']
            require(a['matched'] and a['day'] < end['day'] == a['rule'] and
                    a['contract'] == 'LC'+end['day'][2:7].replace('-', ''), 'Maturity mapping')
            levels.append([np.log(end['spot']/a['spot']), np.log(end['spot']/a[field]),
                           np.log(end['cpi']/a['cpi'])])
            log.append(dict(label=label, contract=a['contract'], quote=a['day'], expiry=end['day'],
                            month=month, current=a['spot'], future=a[field], realized=end['spot'],
                            inflation=levels[-1][2], p=x[k, j-1, 0], q=x[k, j-1, 1],
                            i=x[k, j-1, 2], b=x[k, j-1, 3], flag=a['flag'],
                            preceding_release=grid[mj.DATES[j-1],slot]['inventory_at'],
                            preceding_output=grid[mj.DATES[j-1],slot]['release'],
                            preceding_week_label=grid[mj.DATES[j-1],slot]['survey']))
        yy, err, pi = np.asarray(levels).T
        g.append(yy)
        e.append(err)
        inflation.append(pi)
    g, e, inflation = map(np.asarray, (g, e, inflation))
    np.testing.assert_allclose(g-inflation, real, atol=2.e-13, rtol=0.)
    data = np.dstack((x, g, e))
    result = stats(data)
    np.testing.assert_allclose(result[:, 0], read(mj.OUT)['windows']['matched']['observed'],
                               atol=1.e-11, rtol=0.)
    # Sensitivity only. Holding b unchanged, real future price growth subtracts ex-post inflation.
    alt = stats(np.dstack((x, real, e-inflation)))
    np.testing.assert_allclose(alt[9, 5], read(mj.OUT)['windows']['matched']['future'], atol=1.e-11)
    omitted = np.stack([stats(np.delete(data, j, axis=1)) for j in range(15)])
    main = {}
    for j in PLAN['primary']:
        main[PLAN['obs'][j]] = dict(nominal=dict(zip(FIELDS, result[j].tolist())),
                                     real=dict(zip(FIELDS, alt[j].tolist())),
                                     omit_one=span(omitted[:, j], FIELDS))
    rec = dict(primary=main, clocks=span(result, FIELDS), real_clocks=span(alt, FIELDS),
               lag=calendar_checks(grid, data), flags=flags, labels=len(result), months=g.shape[1])
    return rec, log


def replay(m, policy, data, source):
    z, _ = lm.reconstruct(m, policy, data)
    x = np.array([v['x'] for v in data])
    require(np.array_equal(m.prob, np.ones(16)/16), 'Equiprobable support')
    tape = np.asarray(source['tape'])[:, 20:120].T.ravel()
    # Independent replay at the same four pre-fixed dates as section 215. All other means
    # come from the hash-checked 16-branch results of section 214, including every failure.
    mu, chosen, next_state = [], [], []
    for t in PLAN['replay']:
        lo = (t-20)*16
        sl = slice(lo, lo+16)
        now = policy(x[sl])
        for k in lm.FIELDS:
            np.testing.assert_allclose(now[k], z[k].T.ravel()[sl], rtol=0., atol=1.e-11)
        children = m.successors(x[sl], now)
        values = policy(children.reshape(-1, m.ns))['spot'].reshape(len(children), 16)
        require(values.min() > 0, 'Positive branch prices')
        mu.extend(values @ m.prob)
        pick = np.arange(len(children)), tape[sl]
        if t < 119:
            chosen.extend(values[pick] - z['spot'][:,t-19])
            next_state.extend(children[pick]-x[lo+16:lo+32])
    mu = np.asarray(mu).reshape(len(PLAN['replay']),16).T
    forecast = np.array([r['forecast'] for r in data]).reshape(100, 16).T
    premium = np.array([r['premium'] for r in data]).reshape(100, 16).T
    errs = dict(forecast=np.max(abs(mu-forecast[:,np.array(PLAN['replay'])-20])),
                premium=np.max(abs(forecast-z['forward']-premium)),
                spot=np.max(np.abs(chosen)), state=np.max(np.abs(next_state)))
    require(max(errs.values()) < 1.e-11 and np.isfinite(list(errs.values())).all(), 'Replay mismatch')
    return z, forecast, {k:float(v) for k, v in errs.items()}


def simulated(z, mu):
    require(mu.shape == z['spot'].shape == (16, 100) and np.min(mu) > 0., 'Full histories')
    s = z['spot'][:, 1:-1]
    f = z['forward'][:, 1:-1]
    nxt = z['spot'][:, 2:]
    mean = mu[:, 1:-1]
    return np.dstack((mj.model(z, PLAN['inventory'])[:, :-1],
                      np.log(nxt/s), np.log(nxt/f), np.log(mean/s), np.log(nxt/mean), np.log(mean/f)))


def span(values, fields):
    a = np.asarray(values).reshape(-1, len(fields))
    return {k:[float(v.min()), float(np.median(v)), float(v.max())]
            for k, v in zip(fields, a.T, strict=True)}


def indicators(fail, starts):
    mask = np.column_stack([fail[:, j:j+17].any(1) for j in starts])
    prior = np.column_stack([fail[:, :j].any(1) for j in starts])
    return dict(direct=int(mask.sum()), prior=int(prior.sum()),
                through=int((mask|prior).sum()), ever=int(fail.any(1).sum()*len(starts)))


def group_result(stats_arr, fail, obs):
    report = {}
    for name, starts in STARTS.items():
        y = stats_arr[:, np.array(starts)-20].reshape(-1, len(FIELDS+EXTRA))
        overlap = {}
        joint = np.ones(len(y), bool)
        for k in ('ig', 'ie', 'bg', 'ib'):
            lo, _, hi = obs['clocks'][k]
            v = y[:, FIELDS.index(k)]
            inside = (v >= lo) & (v <= hi)
            overlap[k] = int(inside.sum())
            joint &= inside
            overlap['through_'+k] = int(joint.sum())
        report[name] = dict(n=len(y), flags=indicators(fail, starts), values=span(y, FIELDS+EXTRA),
                            overlap=overlap, max_change=float(abs(y[:, 0]-y[:, len(FIELDS)]).max()))
    return report


def validate(rec):
    check_hashes(rec, FILES)
    prior = lm.validate(read(lm.OUT))
    obs = rec['observed']
    require(rec['plan'] == PLAN and rec['estimation_ready'] is False
            and list(rec['groups']) == PLAN['groups'] and obs['months'] == 15
            and obs['labels'] == 48 and obs['flags'] == read(mj.OUT)['flags']
            and {k for k in obs['primary']} == {PLAN['obs'][j] for j in PLAN['primary']},
            'Scope or clocks')
    lag = obs['lag']
    keep = common_positions(lag)
    require(len(keep)==11 and lag['common']==dict(positions=keep,
            dates=[PLAN['lag']['dates'][j] for j in keep]), 'Common stock timing')
    for slot in ('10','end'):
        spec=lag[slot]
        require(spec['n']==spec['before']+len(spec['same_day'])+len(spec['late'])==14
                and all(item['stock']>=item['quote']+' 15:00' and item['quote'][:7]==t
                        for t,item in spec['late'].items()),'Inventory release timings')
        for field in ('views','common_views'):
            vals=np.array(list(spec[field].values()))
            require(vals.shape==(2,2,6) and np.max(abs(vals))<=1+1.e-11,'Observation scores')
    for k, j in zip(obs['primary'], PLAN['primary'], strict=True):
        a = obs['primary'][k]
        require(k == PLAN['obs'][j] and abs(a['nominal']['ib'] -
                read(mj.OUT)['windows']['matched']['observed'][j]) < 1.e-10, 'Primary observation')
        for key in ('real', 'nominal'):
            v = a[key]
            require(list(v) == FIELDS and abs(v['g_part']-v['e_part']-v['ib']) < 1.e-10
                    and abs(v['relative_rmse']-v['rmse_e']/v['rmse_g']) < 1.e-11, 'Identity')
    for key, group in rec['groups'].items():
        orig = prior['groups'][key]
        fail = np.zeros((16,120), bool)
        for j, dates in enumerate(orig['failures']):
            fail[j, dates] = True
        require(group['failures'] == orig['failures'] and max(group['replay'].values()) < 1.e-11,
                'Failures and forecasts')
        for name, starts in STARTS.items():
            info = group[name]
            vals = info['values']
            n = 16*len(starts)
            common=np.asarray(info['common_lag'])
            require(common.shape==(2,6) and np.max(abs(common))<=1+1.e-11,'Common window scores')
            require(info['n'] == n and info['flags'] == indicators(fail, starts)
                    and list(vals) == FIELDS+EXTRA and all(len(v)==3 and v == sorted(v)
                    and np.isfinite(v).all() for v in vals.values()), 'Missing windows or series')
            for k in ('ig', 'ie', 'ib', 'bg', 'im', 'iu'):
                require(max(map(abs, vals[k])) <= 1.+1.e-11, 'Correlation range')
            left = n
            for k in ('ig', 'ie', 'bg', 'ib'):
                partial = info['overlap']['through_'+k]
                require(0 <= partial <= min(left, info['overlap'][k]) <= n, 'Overlap')
                left = partial
            if name != 'rolling':
                ref = orig[name+'_fixed']['views']['half']['median']
                for k, field in ((6, 'ib'), (7, 'sd_p'), (10, 'sd_b')):
                    require(abs(vals[field][1]-ref[k]) < 1.e-10, 'Same controls and quoted basis')
    return rec


def run(base, root, out):
    private_directory(out)
    lm.validate(read(lm.OUT))
    source = lm.sources()
    require(source['paired']['fit'] == digest(root/'宽域A/fit.json')
            and read(root/'宽域A/fit.json')['terminal'] == digest(root/'远期拓展A/fit.json'),
            'Frozen terminal')
    obs, calendar = market(base)
    m, f = lr.cn.c.load(base/'夜间推进_20261223', mj.main.ROLES['reference'])
    policy = lr.probe.load(m, f, root/'远期拓展A')
    rec = dict(plan=PLAN, sha256_lf=fingerprints(FILES), observed=obs, groups={}, estimation_ready=False)
    local = []
    for key, report in source.items():
        data, bad = lm.source_rows(root, key, report)
        z, mu, checks = replay(m, policy, data, report)
        seq = simulated(z, mu)
        y = np.stack([stats(seq[:, t-20:t-5]) for t in STARTS['rolling']], axis=1)
        obj = group_result(y, bad, obs)
        for name,starts in STARTS.items():
            stack = np.vstack([seq[:, t-20:t-5] for t in starts])
            if name != 'rolling':
                obj[name]['lag'] = np.median(lagged(stack),axis=0).tolist()
            obj[name]['common_lag'] = np.median(lagged(stack,common_positions(obs['lag'])),axis=0).tolist()
        rec['groups'][key] = dict(replay=checks, failures=[np.flatnonzero(q).tolist() for q in bad], **obj)
        for j, scores in enumerate(y):
            for t, values in zip(STARTS['rolling'], scores, strict=True):
                local.append(dict(group=key, path=j, start=t, end=t+16,
                                  failed=bool(bad[j, t:t+17].any()), prior=bool(bad[j, :t].any()),
                                  **dict(zip(FIELDS+EXTRA, values, strict=True))))
        print(key, checks, obj['rolling']['overlap'], flush=True)
    finish(out, validate(rec), {'calendar.csv':calendar, 'windows.csv':local})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for opt in ('base', 'root', 'out'):
        cli.add_argument('--'+opt, type=Path, required=True)
    args = cli.parse_args()
    run(args.base, args.root, args.out)
