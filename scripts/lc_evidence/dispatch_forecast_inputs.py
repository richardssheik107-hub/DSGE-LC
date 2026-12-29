"""#733. Signed D distributions, realized targets, and historically available outcomes."""
from datetime import date
import hashlib
from pathlib import Path

import numpy as np

from . import (dispatch_history_open as opening, dispatch_joint_trace as trace,
               dispatch_market605 as market, dispatch_pool as pool, dispatch_round_inputs as rounds)
from .record import ROOT, digest, fingerprints, mapped, read, require, rows

DAYS = tuple(market.DATES)
RULE = 'i1_near'
MARKET = ('spot', 'output', 'stock', 'basis')
PRODUCTION = ('q0', 'q1', 'h', 'q0_half', 'q1_half', 'h_half')
JOINT = 'Agent/联合窗口补采_20261228'
CLOCK = ROOT / 'docs/validation/lc_evidence_delivery_news_report_20261226.json'
FILES = list(dict.fromkeys([*market.FILES, *pool.FILES, *trace.FILES, trace.PUBLIC,
                           *rounds.FILES, *market.timing.FILES, market.timing.history.clk.OUT,
                           CLOCK, opening.REG, Path(__file__).resolve()]))
TOL = 1.e-10


def _same(a, b, message):
    require(np.shape(a) == np.shape(b) and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, rtol=0., atol=TOL), message)


def _market_rows(study, edition):
    folder = study / JOINT / ('verified' + edition)
    manifest = folder / 'hashes.json'
    require(digest(manifest) == opening.P['joint_hashes_sha256'],
            'The supplemental files must use the registered #723 data vintage')
    hashes = read(manifest)
    require(len(hashes) == 6 and all(digest(folder / k) == h for k, h in hashes.items()),
            'All files in the registered supplemental package agree')
    names = ('core.csv', 'steel_plan.csv', 'targets.csv')
    core, plans, targets = [mapped(rows(folder / key), 'month') for key in names]
    require(tuple(d for d, item in targets.items() if item['group'] == 'frozen') == DAYS
            and '2025-04' not in targets, 'Preserve the exact #608 calendar and gap')
    return core, plans, targets, hashes


def _signed_score(root):
    score_path = root / 'score608/both' / (RULE + '.json')
    hull_path = root / 'hull617' / (RULE + '.json')
    pool_path = root / 'pool625.json'
    score, hull, census = [read(p) for p in (score_path, hull_path, pool_path)]
    score_sha, hull_sha = digest(score_path), digest(hull_path)
    require(census['id'] == 625 and census['sha256_lf'] == fingerprints(pool.FILES)
            and census['sources'][RULE] == hull_sha, 'Certified #625 hull')
    require(hull['id'] == 617 and hull['rule'] == RULE and hull['pilot'] is False
            and hull['sha256_lf'] == fingerprints(pool.hull.FILES)
            and hull['seals']['both'] == score_sha, 'Certified #617 D score and address registry')
    require((score['id'], score['arm'], score['rule']) == (608, 'both', RULE)
            and score['sha256_lf'] == fingerprints(market.FILES)
            and tuple(score['status']) == tuple(score['means']) == tuple(score['fields']) == DAYS
            and all(s == ['accepted'] * 8 for s in score['status'].values()),
            'All 176 #607 D pairs have signed #608 scores')
    return score, hull['details']['both']['steel'], dict(score608=score_sha, hull617=hull_sha, pool625=digest(pool_path))


def _model_rows(root, score, registry):
    truth, archived = trace.load(root)
    paths = archived['both_' + RULE]
    width = 4 + len(trace.FIELDS) + 2 * len(trace.MEASURES)
    require(truth.shape == (22, 4) and tuple(registry) == DAYS and len(paths) == len(DAYS),
            'No omitted monthly address or target')
    branches, branch_plan = [], []
    means = np.array([score['means'][d] for d in DAYS])
    current_plan = trace.FIELDS.index('planned_prev') + 4
    current_q = trace.FIELDS.index('q') + 4
    for i, (d, data) in enumerate(zip(DAYS, paths, strict=True)):
        n = 512 if d == '2026-03' else 64
        require(data.shape == (n, width) and np.isfinite(data).all(), 'Full #656 signed address and ledger width')
        x = data[:, :4].copy()
        addressed = np.vstack((x, truth[i])).astype('<f8', copy=False)
        require(hashlib.sha256(addressed.tobytes()).hexdigest() == registry[d]['free']['branch_target_hash'],
                'Preserve the exact #617 order and four-coordinate target')
        require((data[:, current_plan] > 0.).all(), 'Each inherited model plan must be positive')
        plan = np.log(data[:, current_plan])
        require(np.array_equal(plan, np.repeat(plan[::8], 8)), 'One model plan per #607 parent address')
        _same(data[:, current_q], np.exp(x[:, 1]), 'Recover signed output from the common previous-production scale')
        _same(plan.mean(), score['fields'][d]['log_plan'], 'Recover #608 model plan in log units')
        _same(x.mean(axis=0), means[i], 'Recover #608 conditional means from all signed branches')
        branches.append(x)
        branch_plan.append(plan)
    return truth, tuple(branches), means, tuple(branch_plan)


def _published_row(day, core, plans, targets, levels, panel):
    previous = rounds._previous(day)
    first, final = core[previous], core[day]
    plan, prior = plans[day], plans[previous]
    target = targets[day]
    require(plan['plan_time'] == prior['release'] == target['deadline']
            and plan['plan_url'] == prior['url'] and target['price_day'] == final['day']
            and float(plan['prior']) == float(prior['actual'])
            and final['source_p'] == first['source_p'] == 'book'
            and first['contract'] == opening.early.curve.name(day, 0)
            and final['contract'] == opening.early.curve.name(day, 1),
            'Use the dated prior realization in the same issue as the announced target plan')
    q0, q0_half, q1, q1_half, i0, _, i1, _ = levels
    h, h_half = map(float, (plan['plan'], plan['plan_half']))
    printed = [float(plan['prior']), float(prior['half']), float(plan['actual']),
               float(plan['half']), float(first['mysteel']), float(final['mysteel'])]
    require(printed == [q0, q0_half, q1, q1_half, i0, i1] and h > h_half > 0.
            and q0 > q0_half > 0. and q1 > q1_half > 0., 'Original steel levels and display half-steps')
    forecast = np.log(h / q0)
    basis = np.log(float(first['close']) / float(first['spot']))
    actual = np.log([float(final['spot']) / float(first['spot']), q1 / q0, i1 / i0,
                     float(final['close']) / float(final['spot'])])
    actual[0] -= np.log(float(final['cpi']) / float(first['cpi']))
    _same(actual, [float(target[k]) for k in ('dp', 'dq_steel_printed', 'di', 'basis')],
          'Recover the four realized observations from original market and physical levels')
    _same(actual[1], float(target['dq_steel_may_adjusted']), 'No population bridge in the original targets')
    _same([forecast, basis], [panel['g'], panel['prev']], 'Match the original pre-announcement market signals')
    _same(forecast, float(target['plan_log']), 'Recover the announcement signal from displayed levels')
    return actual, (basis, forecast, 0., 0.), (q0, q1, h, q0_half, q1_half, h_half)


def _date(value):
    return date.fromisoformat(value[:10])


def _clocks(core, plans, timings):
    records = {}
    for d in DAYS:
        previous = rounds._previous(d)
        first, final = core[previous], core[d]
        clock = timings[d]
        safe, shown = clock['safe'], clock['printed']
        quote, previous_quote = _date(final['day']), _date(first['day'])
        nominal_available = quote
        real_price_available = max(quote, previous_quote, _date(first['cpi_release']), _date(final['cpi_release']))
        require((clock['d0'], clock['score']) == (previous_quote, quote)
                and _date(plans[d]['plan_time']) == shown['target_announcement']
                and _date(plans[d]['release']) == shown['realized_steel']
                and _date(core[d]['stock_release']) == shown['target_stock']
                and _date(core[previous]['stock_release']) == shown['previous_stock'],
                'Publication clocks must belong to the same observation vintages')
        q_keys = ('target_announcement', 'realized_steel')
        i_keys = ('previous_stock', 'target_stock')
        q_labels = [shown[k] for k in q_keys]
        i_labels = [max(shown[k], _date(row['conservative_day']))
                    for k, row in zip(i_keys, (first, final), strict=True)]

        def last(keys, labels, optimistic):
            days = [max(safe[k] or label, label) if optimistic or safe[k] is not None else None
                    for k, label in zip(keys, labels, strict=True)]
            return None if None in days else max(days)

        strict = (real_price_available, last(q_keys, q_labels, False),
                  last(i_keys, i_labels, False), nominal_available)
        upper = (real_price_available, last(q_keys, q_labels, True),
                 last(i_keys, i_labels, True), nominal_available)
        cutoff = min(safe['target_announcement'] or shown['target_announcement'], quote)
        records[d] = dict(actual=strict, actual_upper=upper, cutoff=cutoff, score_day=quote,
                          month_start=_date(d + '-01'), plan_printed=shown['target_announcement'],
                          plan_public=safe['target_announcement'], realized_printed=shown['realized_steel'],
                          realized_public=safe['realized_steel'], opening_stock_public=safe['opening_stock'],
                          previous_stock_public=safe['previous_stock'], target_stock_public=safe['target_stock'],
                          cpi_public=_date(final['cpi_release']), previous_quote=previous_quote)
    return records


def _eligibility(dates, records, cutoff, available):
    # Order rows by prediction target and columns by historical realized month.
    month_index = [12 * int(d[:4]) + int(d[5:]) for d in dates]
    return np.array([
        [month_index[t] - month_index[s] >= 2
         and all(v is not None and v < records[d][cutoff] for v in records[history][available])
         for s, history in enumerate(dates)]
        for t, d in enumerate(dates)
    ], dtype=bool)


def load(study, edition='A'):
    """Return a private ordered #733 panel without solving or writing any files.

    Dates index every float array except the per-date ragged branch arrays.
    Availability masks are indexed [prediction target, historical outcome].
    Physical production is in tonnes. The optimistic masks substitute labels
    only for unresolved publication metadata. Price availability uses the
    archived same-day nominal quote convention and observed CPI publication.
    """
    study = Path(study).resolve()
    require(edition in ('A', 'B') and study.is_dir() and not study.is_relative_to(ROOT),
            'A signed local study edition, outside the repository')
    root = study / '交付与货权_20261227'
    core, plans, targets, hashes = _market_rows(study, edition)
    score, registry, seals = _signed_score(root)
    truth, branches, mean, branch_plan = _model_rows(root, score, registry)
    panel = market.old.score.seq.market.panel(study, edition)
    exact_levels = rounds.levels(study, edition, DAYS)
    rows_ = [_published_row(d, core, plans, targets, exact_levels[d], panel[d]) for d in DAYS]
    actual, w, quantities = [np.array(z) for z in zip(*rows_, strict=True)]
    _same(actual, truth, 'The supplemental and #656 outcome vectors agree')
    require(np.array_equal(truth, market.market.observed(panel, DAYS, 'steel')),
            'Exact original #656 and #608 market vectors')
    timings = market.timing.snapshot(study)
    require(market.timing.aggregate(timings) == read(CLOCK)['timing'],
        'Retain the independently reconciled #568 timing audit')
    clock = _clocks(core, plans, timings)
    masks = dict(valid=_eligibility(DAYS, clock, 'cutoff', 'actual'),
                 valid_upper=_eligibility(DAYS, clock, 'cutoff', 'actual_upper'),
                 valid_month=_eligibility(DAYS, clock, 'month_start', 'actual'),
                 valid_month_upper=_eligibility(DAYS, clock, 'month_start', 'actual_upper'))
    require(np.logical_or(~masks['valid'], masks['valid_upper']).all()
            and np.logical_or(~masks['valid_month'], masks['valid_month_upper']).all(),
            'Printed-date sensitivity cannot exclude a confirmed date')
    return dict(dates=DAYS, actual=truth, branches=branches, mean=mean, w=w, plan=w[:, 1].copy(),
                branch_plan=branch_plan, model_plan=np.array([z.mean() for z in branch_plan]),
                production=dict(zip(PRODUCTION, quantities.T, strict=True)), clock=clock, **masks,
                sha256=dict(**seals, joint656=digest(root / 'joint656/panel.npz'), supplemental=hashes))
