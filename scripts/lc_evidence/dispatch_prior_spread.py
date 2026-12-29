"""#774. Separate prior basis, frozen conditional pricing and realized surprises."""
import argparse
from datetime import date
from pathlib import Path

import numpy as np

from . import (dispatch_delivery_gap as gap, dispatch_delivery_terminal as terminal,
               dispatch_draw_release as draw, dispatch_draw_shared as shared,
               dispatch_execution_clock as execution, dispatch_forecast_inputs as forecast,
               dispatch_intent_clock as clock, dispatch_opening_inputs as opening)
from .dispatch_renew_release import canonical
from .record import ROOT, VERIFY, digest, fingerprints, read, require, rows, write_json


REG = ROOT/'references/lc_evidence_dispatch_prior_spread_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = [REG, terminal.PUBLIC, gap.PUBLIC, draw.REG, draw.PUBLIC, execution.REG,
         execution.PUBLIC, opening.REG, forecast.CLOCK, clock.timing.REG, clock.CAT_SUMMARY,
         *(Path(m.__file__).resolve() for m in (terminal, gap, shared, forecast, clock, opening)),
         Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_prior_spread.py']
DAYS = forecast.DAYS
GROUPS = dict(all=22, early=8, joint=6)
COMPONENTS = ('model_log_pricing', 'model_market_basis_gap', 'realization')
PRICING = ('log_growth', 'log_basis', 'jensen', 'log_arithmetic_growth', 'log_arithmetic_premium',
           'log_geometric_gap', 'level_growth_relative', 'level_basis_relative',
           'level_premium_relative', 'level_premium_native')
TOL = 1.e-10


def close(left, right):
    require(np.allclose(left, right, atol=TOL, rtol=0.), 'Same signed prices or exact identity')


def registration():
    spec, source = read(REG), read(draw.REG)
    schedule = {k: source[k] for k in ('paths', 'seed', 'chunk')}
    require(spec['id'] == 774 and tuple(DAYS) == opening.DAYS == clock.DAYS and len(DAYS) == 22
            and spec['simulation'] == schedule and '2025-04' not in DAYS,
            'Registered #774 scope, timing and simulation schedule')
    return schedule


def parent_terms(spot, futures, successors):
    """Average conditional price levels within address before taking logs."""
    spot, futures, successors = map(np.asarray, (spot, futures, successors))
    require(spot.ndim == 1 and spot.size > 0 and futures.shape == spot.shape
            and successors.shape == (spot.size, 8)
            and all(np.isfinite(v).all() and v.min() > 0. for v in (spot, futures, successors)),
            'Eight positive prices per original parent')
    child_log = np.log(successors/spot[:, None])
    arith = successors.mean(1)
    log_g = child_log.mean(1)
    log_a = np.log(arith/spot)
    basis = np.log(futures/spot)
    premium = arith-futures
    simple_g, simple_basis = (arith-spot)/spot, (futures-spot)/spot
    close(log_a, basis+np.log(arith/futures))
    close(simple_g, simple_basis+premium/spot)
    terms = dict(log_growth=log_g, log_basis=basis, jensen=log_a-log_g,
                 log_arithmetic_growth=log_a, log_arithmetic_premium=np.log(arith/futures),
                 log_geometric_gap=log_g-basis, level_growth_relative=simple_g,
                 level_basis_relative=simple_basis, level_premium_relative=premium/spot,
                 level_premium_native=premium)
    return child_log.ravel(), {key: float(value.mean()) for key, value in terms.items()}


def cov(x, y):
    return np.mean((x-x.mean(0))*(y-y.mean(0)), axis=0)


def signed_market(study, lab, edition, data):
    public = read(terminal.PUBLIC)
    terminal.verify(public)
    h = public['private_output_sha256']['crosswalk.csv']
    path = lab/'delivery739/repository_recheck'/edition/'crosswalk.csv'
    bridge = {r['terminal_month']: r for r in rows(path, h)}
    require(len(bridge) == 24 and set(DAYS) <= bridge.keys(), 'Complete #739 target bridge')
    core, _, _, _ = forecast._market_rows(study, edition)
    output = {}
    for i, d in enumerate(DAYS):
        prev = forecast.rounds._previous(d)
        row, first, last = bridge[d], core[prev], core[d]
        require(row['issue_month'] == prev and row['issue_day'] == first['day']
                and row['expiry_session_10'] == last['day']
                and row['same_contract'] == first['contract'] == terminal.curve.name(d, 0)
                and row['next_month_quoted_contract'] == last['contract'] != first['contract']
                and first['source_p'] == last['source_p'] == 'book'
                and row['signed_official_delivery'] == '', 'Same prior contract and same-source spot')
        p0, p1, quote = (float(row[k]) for k in ('issue_spot', 'next_spot_same_source', 'F_close'))
        close((p0, p1, quote), (float(first['spot']), float(last['spot']), float(first['close'])))
        basis, nominal = np.log(quote/p0), np.log(p1/p0)
        cpi = np.log(float(last['cpi'])/float(first['cpi']))
        real, nominal_gap = nominal-cpi, np.log(p1/quote)
        close([basis, basis, real, nominal-nominal_gap],
              [data['w'][i, 0], float(row['issue_basis']), data['actual'][i, 0], basis])
        times = data['clock'][d]
        quote_day, prior_day = date.fromisoformat(last['day']), date.fromisoformat(first['day'])
        release = max(date.fromisoformat(r['cpi_release'][:10]) for r in (first, last))
        require((times['score_day'], times['previous_quote'], times['actual'][0])
                == (quote_day, prior_day, max(quote_day, release))
                and times['plan_printed'] > prior_day, 'Historical data may arrive after the quote')
        value = row['delivery_vwap_116']
        endpoint = None
        if value:
            require(row['terminal_source'] == '116_reconstructed', 'Only the signed delivery proxy')
            delivery = float(value)
            endpoint = float(np.log(delivery/p1))
            close(nominal_gap+endpoint, np.log(delivery/quote))
            close(real+endpoint, np.log(delivery/p0)-cpi)
        output[d] = dict(prior_basis=float(basis), real_log_growth=float(real),
                         nominal_log_growth=float(nominal), nominal_quote_gap=float(nominal_gap),
                         cpi_log_change=float(cpi), cpi_after_quote=release > quote_day,
                         quote_day=first['day'], spot_day=last['day'], contract=row['same_contract'],
                         cpi_available=release.isoformat(), delivery_shift=endpoint,
                         scored_prior=prev in DAYS)
    return output, h


def inputs(study, lab, edition):
    data = forecast.load(study, edition)
    timing = clock.observed(study/'交付与存量_20261226')
    market, h = signed_market(study, lab, edition, data)
    assets, private = [], []
    for i, (day, block) in enumerate(opening.load(lab, edition)):
        require(day == DAYS[i], 'Original dated parent order')
        levels, terms = parent_terms(block['P'], block['F'], block['P2'])
        close(levels, data['branches'][i][:, 0])
        close(terms['log_growth'], data['mean'][i, 0])
        assets.append(levels)
        private.append(dict(month=day, **market[day], **terms, parents=len(block['P']),
                            early=bool(timing['early'][i]), joint=bool(timing['joint'][i])))
    require(len(private) == 22 and sum(r['parents'] for r in private) == 232
            and sum(map(len, assets)) == 1856, 'Original sample and complete parent roster')
    return private, assets, dict(forecast=data['sha256'], crosswalk=h,
                                 parents=digest(lab/'opening764'/edition/'manifest.json'))


def moments(basis, observed, expected, modeled_basis):
    """Three mean and covariance terms, all on the same target sample."""
    vectors = np.column_stack((expected-modeled_basis, modeled_basis-basis, observed-expected))
    quote_gap = observed-basis
    close(vectors.sum(1), quote_gap)
    weighted = 1.e4*cov(basis[:, None], vectors)
    observed_cov, expected_cov = (1.e4*float(cov(basis, y)) for y in (observed, expected))
    residual_cov = float(weighted[-1])
    dispersion = 1.e4*basis.std()*vectors[:, -1].std()
    require(dispersion > 0., 'Both basis and realized error must vary')
    close(weighted.sum(), 1.e4*cov(basis, quote_gap))
    close(observed_cov, expected_cov+residual_cov)
    return dict(quote_gap=float(quote_gap.mean()), mean_components=dict(zip(COMPONENTS, vectors.mean(0).tolist())),
                covariance=dict(zip(COMPONENTS, weighted.tolist())),
                observed_growth_covariance=observed_cov, expected_growth_covariance=expected_cov,
                realization_correlation=residual_cov/dispersion,
                residual_rmse=float(np.sqrt(np.mean(vectors[:, -1]**2))))


def exact_sd(basis, residuals, endings):
    weights = basis-basis.mean()
    pair = [np.column_stack((values*weight, values*weight))
            for values, weight in zip(residuals, weights, strict=True)]
    averaged_second = np.mean([np.mean(v[:, 0]**2) for v in pair])
    second = averaged_second-shared.exact(pair, endings)
    require(second > 0., 'Exact conditional covariance-score second moment')
    return float(np.sqrt(second)*1.e4)


def references(residuals, basis, endings, masks, schedule):
    """Sample the shared-calendar law once and apply every fixed timing mask."""
    rng = np.random.Generator(np.random.PCG64(schedule['seed']))
    span = endings[-1]-endings[0]+3
    count, width = schedule['paths'], schedule['chunk']
    pairs = [np.column_stack((x, x)) for x in residuals]
    target = {name: np.empty((2, count)) for name in masks}
    for start in range(0, count, width):
        digits = rng.integers(8, size=(width, span), dtype=np.int8)
        address = shared.indices(digits, pairs, endings)
        sampled = np.column_stack([r[j] for r, j in zip(residuals, address.T, strict=True)])
        for name, mask in masks.items():
            selected = sampled[:, mask]
            x = basis[mask]
            weights = x-x.mean()
            score = selected@weights/len(x)
            variance = x.std()*selected.std(axis=1)
            target[name][0, start:start+width] = score*1.e4
            target[name][1, start:start+width] = np.divide(
                score, variance, out=np.full(width, np.nan), where=variance > 0.)
    return target


def summary_reference(values, point, analytic=None):
    x = values[np.isfinite(values)]
    require(len(x) > 0, 'At least one defined model reference statistic')
    result = dict(defined=len(x), quantile=np.quantile(x, [.05, .5, .95]).tolist(),
                  absolute_exceedances=int((abs(x) >= abs(point)).sum()))
    if analytic is not None:
        mc = float(x.std(ddof=1))
        require(abs(mc/analytic-1.) < .02 and abs(x.mean()) < 6.*analytic/np.sqrt(len(x)),
                'Shared draws reproduce the exact first and second moments')
        result.update(exact_mean=0., exact_sd=analytic, mc_mean=float(x.mean()), mc_sd=mc)
    return result


def terminal_summary(private):
    reconstructed = [row for row in private if row['delivery_shift'] is not None]
    date_count = sum(row['scored_prior'] for row in reconstructed)
    require(len(reconstructed) == 13 and date_count == 11, 'Signed #739 target and overlap coverage')
    spot = np.array([r['real_log_growth']-r['log_growth'] for r in reconstructed])
    shift = np.array([r['delivery_shift'] for r in reconstructed])
    delivered = spot+shift
    mse = lambda x: float(np.mean(x*x))
    components = [mse(shift), float(2.*np.mean(spot*shift))]
    close(mse(delivered)-mse(spot), sum(components))
    pack = lambda x: dict(bias=float(x.mean()), mae=float(abs(x).mean()), rmse=float(np.sqrt(mse(x))))
    change = abs(delivered)-abs(spot)
    return dict(spot_coverage=len(private), proxy_coverage=len(reconstructed), both_scored=date_count,
                official=0, shift_mean=float(shift.mean()), spot=pack(spot), proxy=pack(delivered),
                mse_change_components=components,
                compare_abs=[int(np.sum(change < -TOL)), int(np.sum(abs(change) <= TOL)),
                             int(np.sum(change > TOL))])


def analyze(private, assets, schedule):
    def col(k):
        return np.array([r[k] for r in private])
    basis, real, expected, model_basis = (col(k) for k in ('prior_basis', 'real_log_growth',
                                                           'log_growth', 'log_basis'))
    months = np.array([draw.window(d) for d in DAYS])
    residuals = [values-mean for values, mean in zip(assets, expected, strict=True)]
    masks = dict(all=np.ones(22, bool), early=col('early'), joint=col('joint'))
    require({k: int(v.sum()) for k, v in masks.items()} == GROUPS and np.all(masks['early'] >= masks['joint']),
            'Exact #751 nested timing screens')
    reference = references(residuals, basis, months, masks, schedule)
    results = {}
    for name, mask in masks.items():
        subsets = [x[mask] for x in (basis, real, expected, model_basis)]
        m = moments(*subsets)
        scale = exact_sd(subsets[0], [residuals[i] for i in np.flatnonzero(mask)], months[mask])
        covariance, correlation = reference[name]
        quantiles = [np.quantile(assets[i], [.1, .9]) for i in np.flatnonzero(mask)]
        bounds = np.asarray(quantiles)
        y = subsets[1]
        covered = int(np.sum((y >= bounds[:, 0]) & (y <= bounds[:, 1])))
        results[name] = dict(n=len(y), **m, price_central80=covered,
                             covariance_reference=summary_reference(covariance, m['covariance']['realization'], scale),
                             correlation_reference=summary_reference(correlation, m['realization_correlation']))
    leave = []
    for index in range(len(basis)):
        chosen = np.arange(len(basis)) != index
        m = moments(*(x[chosen] for x in (basis, real, expected, model_basis)))
        leave.append([m['covariance']['realization'], m['realization_correlation']])
    limits = np.array(leave)
    pricing = {key: float(col(key).mean()) for key in PRICING}
    return dict(groups=results,
                leave_one=dict(covariance=[float(limits[:, 0].min()), float(limits[:, 0].max())],
                               correlation=[float(limits[:, 1].min()), float(limits[:, 1].max())]),
                pricing=pricing, market_clock=dict(plan_later_than_prior_quote=22,
                                                   cpi_after_target_quote=int(col('cpi_after_quote').sum()),
                                                   cpi_log_change_mean=float(col('cpi_log_change').mean()),
                                                   nominal_log_growth_mean=float(col('nominal_log_growth').mean()),
                                                   real_log_growth_mean=float(real.mean()),
                                                   nominal_quote_gap_mean=float(col('nominal_quote_gap').mean()),
                                                   real_quote_gap_mean=float((real-basis).mean())),
                endpoints=terminal_summary(private))


def verify(body):
    schedule = registration()
    require(set(body) == {'id', 'sha256_lf', 'private_sha', 'groups', 'leave_one', 'pricing',
                          'market_clock', 'endpoints'} and body['id'] == 774
            and body['sha256_lf'] == fingerprints(FILES)
            and isinstance(body['private_sha'], str) and len(body['private_sha']) == 64
            and set(body['private_sha']) <= set('0123456789abcdef'), 'Bounded public receipt')
    require(set(body['groups']) == set(GROUPS), 'All timing groups')
    for name, group in body['groups'].items():
        n = GROUPS[name]
        require(group['n'] == n and 0 <= group['price_central80'] <= n
                and set(group['mean_components']) == set(group['covariance']) == set(COMPONENTS)
                and abs(group['realization_correlation']) <= 1.+TOL, 'Complete sample and three terms')
        close(sum(group['mean_components'].values()), group['quote_gap'])
        close(group['expected_growth_covariance']+group['covariance']['realization'],
              group['observed_growth_covariance'])
        for field in ('covariance_reference', 'correlation_reference'):
            normalized = group[field]
            require(0 <= normalized['absolute_exceedances'] <= normalized['defined'] <= schedule['paths']
                    and normalized['defined'] > 0 and len(normalized['quantile']) == 3
                    and sorted(normalized['quantile']) == normalized['quantile'], 'Reference population')
        covariance = group['covariance_reference']
        require(covariance['defined'] == schedule['paths'] and covariance['exact_mean'] == 0.
                and covariance['exact_sd'] > 0., 'Exact reference mean and scale')
    for bounds in body['leave_one'].values():
        require(len(bounds) == 2 and bounds[0] <= bounds[1], 'Leave-one influence range')
    m = body['pricing']
    require(set(m) == set(PRICING), 'Registered pricing terms')
    close(m['log_growth']+m['jensen'], m['log_arithmetic_growth'])
    close(m['log_growth']-m['log_basis'], m['log_geometric_gap'])
    close(m['log_arithmetic_growth']-m['log_basis'], m['log_arithmetic_premium'])
    close(m['level_growth_relative']-m['level_basis_relative'], m['level_premium_relative'])
    c = body['market_clock']
    require(c['plan_later_than_prior_quote'] == 22 and 0 <= c['cpi_after_target_quote'] <= 22,
            'Distinct quote and release clocks')
    close(c['nominal_log_growth_mean']-c['real_log_growth_mean'], c['cpi_log_change_mean'])
    close(c['nominal_quote_gap_mean']-c['real_quote_gap_mean'], c['cpi_log_change_mean'])
    close(c['real_quote_gap_mean'], body['groups']['all']['quote_gap'])
    e = body['endpoints']
    require([e[k] for k in ('spot_coverage', 'proxy_coverage', 'both_scored', 'official')]
            == [22, 13, 11, 0] and sum(e['compare_abs']) == 13, 'Preserve signed terminal coverage')
    close(e['proxy']['bias']-e['spot']['bias'], e['shift_mean'])
    close(e['proxy']['rmse']**2-e['spot']['rmse']**2, sum(e['mse_change_components']))
    return canonical(body)


def write_same(path, data):
    if not path.exists():
        write_json(path, data)
    require(read(path) == data, 'Existing signed output cannot change')


def run(lab, edition, publish):
    lab = lab.resolve()
    dest = lab/'prior774'
    require(edition in ('A', 'B') and not lab.is_relative_to(ROOT) and dest.resolve() == dest,
            'Use the private lab and signed edition')
    schedule = registration()
    private, assets, sources = inputs(lab.parents[1], lab, edition)
    data = dict(sources=sources, rows=private)
    body = dict(id=774, sha256_lf=fingerprints(FILES), private_sha=canonical(data),
                **analyze(private, assets, schedule))
    seal = verify(body)
    write_same(dest/f'inputs{edition}.json', data)
    write_same(dest/f'summary{edition}.json', body)
    if edition == 'B':
        for name in ('inputs', 'summary'):
            require(digest(dest/f'{name}A.json') == digest(dest/f'{name}B.json'), 'Identical A and B outputs')
    if publish or PUBLIC.exists():
        write_same(PUBLIC, body)
    return seal


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab', type=Path)
    parser.add_argument('--edition', choices=('A', 'B'))
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(bool(args.lab) == bool(args.edition) and (not args.publish or args.edition == 'B'),
            'Use --lab and --edition together and publish only the matching B review')
    if args.edition:
        print('Reviewed #774', args.edition, run(args.lab, args.edition, args.publish))
    else:
        print('Verified #774', verify(read(PUBLIC)))
