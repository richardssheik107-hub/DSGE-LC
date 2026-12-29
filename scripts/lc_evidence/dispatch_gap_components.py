"""#783. Frozen-price decomposition of #781's missing joint directions."""
from math import fsum
from pathlib import Path

import numpy as np

from . import (dispatch_carry_cap_inputs as finance, dispatch_error_support as support,
               dispatch_forecast_inputs as forecast, dispatch_settlement_release as pricing)
from .record import ROOT, digest, read, require


FILES = list(dict.fromkeys([*support.FILES, support.PUBLIC, *finance.FILES, pricing.PUBLIC,
                            Path(pricing.__file__).resolve(), Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_gap_components.py']))
BPS = 10000.
TOL = 1.e-10
MODES = ('original', 'arithmetic', 'arithmetic_fixed_mean', 'geometric', 'geometric_fixed_mean')


def close(a, b):
    require(np.allclose(a, b, atol=TOL, rtol=0.), 'Original price address or component identity')


def mean(x):
    return fsum(x)/len(x)


def centered(x):
    return x-mean(x)


def components(spot, quote, future):
    """Keep physical probabilities and separate the risk and Jensen terms."""
    spot, quote, future = map(np.asarray, (spot, quote, future))
    require(spot.ndim == 1 and len(spot) > 0 and quote.shape == spot.shape
            and future.shape == (len(spot), 8)
            and all(np.isfinite(v).all() and v.min() > 0. for v in (spot, quote, future)),
            'Eight positive old successor spot prices for every address')
    expectation = future.mean(axis=1)
    arithmetic = np.log(expectation/spot)
    geometric = np.log(future/spot[:, None]).mean(axis=1)
    risk = np.log(expectation/quote)
    jensen = arithmetic-geometric
    basis = np.log(quote/spot)
    close(basis, arithmetic-risk)
    close(basis, geometric+jensen-risk)
    require(jensen.min() >= -TOL, 'Arithmetic and geometric expectations in original price units')
    return dict(basis=basis, arithmetic=arithmetic, geometric=geometric, risk=risk, jensen=jensen,
                level_premium=(expectation-quote)/spot, level_spread=(quote-spot)/spot,
                level_growth=(expectation-spot)/spot)


def joint_events(innovations, target, basis, mean_basis, observed_basis):
    """Only replace the basis leg, either with or without its mean shift."""
    residuals = innovations.copy()
    residuals[:, 3] = centered(basis)
    goals = target.copy()
    goals[3] = observed_basis-mean_basis
    return {key: support.matches(residuals, goals, band)[:, [0, 3]].all(axis=1)
            for key, band in (('strict', 0.), ('relaxed', support.BAND))}


def risk_pressure(arithmetic, risk, eligible, direction):
    """Outer bound allowing any pairing with an old centered risk term."""
    require(arithmetic.shape == risk.shape == eligible.shape and eligible.dtype == bool
            and eligible.any() and direction in (-1, 1), 'Nonempty same-spot-sign subset')
    expected = direction*centered(arithmetic)
    favorable = -direction*centered(risk)
    best = float(np.max(expected[eligible]))
    permuted = best+float(np.max(favorable))
    scaled = eligible & (favorable > 0.)
    if best > 0.:
        scale = 0.
    elif scaled.any():
        scale = float(np.min(-expected[scaled]/favorable[scaled]))
    else:
        scale = None
    return dict(arithmetic_best_bp=BPS*best, required_arithmetic_shift_bp=BPS*max(-best, 0.),
                permuted_best_bp=BPS*permuted, fixed_shape_scale_infimum=scale)


def score(prediction, observation):
    e = prediction-observation
    return dict(mean_bp=BPS*float(prediction.mean()), bias_bp=BPS*float(e.mean()),
                mae_bp=BPS*float(np.abs(e).mean()), rmse_bp=BPS*float(np.sqrt(np.mean(e**2))),
                direction=int(np.sum(np.sign(prediction) == np.sign(observation))))


def tally(events, calendar):
    counts = [int(np.count_nonzero(flags)) for flags in events]
    histogram = support.counts_calendar(events, calendar)
    return dict(months=sum(bool(c) for c in counts), addresses=sum(counts),
                shared=support.pack(histogram)['maximum'])


def scale_summary(samples):
    return {name: dict(mean_bp=BPS*mean([mean(x[name]) for x in samples]),
                       mean_absolute_bp=BPS*mean([mean(np.abs(x[name])) for x in samples]),
                       pooled_within_rms_bp=BPS*float(np.sqrt(mean([
                           float(np.mean(centered(x[name])**2)) for x in samples]))),
                       largest_within_abs_bp=BPS*max(float(np.max(np.abs(centered(x[name]))))
                                                    for x in samples))
            for name in samples[0]}


def calculate(study, lab, edition):
    """Return pooled public diagnostics and independently checked private rows."""
    study, lab = Path(study), Path(lab)
    panel = forecast.load(study, edition)
    path_781 = lab/'support781'/f'details{edition}.json'
    receipt = read(path_781)
    previous = read(support.PUBLIC)
    require(edition in ('A', 'B') and panel['dates'] == support.DAYS and len(support.DAYS) == 22
            and receipt['input_sha256'] == panel['sha256']
            and previous['id'] == 781 and previous['private_sha'] == support.canonical(receipt),
            'Signed #781 centers, targets and branch directions')
    market = panel['actual'][:, 3]
    archive_710 = read(pricing.PUBLIC)
    require(archive_710['id'] == 710 and archive_710['targets'] == 1856, 'Original pricing receipt')
    events = {name: {key: [] for key in ('strict', 'relaxed')} for name in MODES}
    predictions = {name: [] for name in MODES}
    samples, details, pressures = [], {}, []
    for i, (day, z) in enumerate(finance.load(lab, edition)):
        require(day == support.DAYS[i], 'Same order in the pricing and score panels')
        values = components(z['P'], z['F'], z['P2'])
        observed = panel['actual'][i]
        reference = panel['branches'][i]
        close(np.log(z['P']/z['P0']), reference[:, 0])
        close(values['basis'], reference[:, 3])
        center = np.array([mean(x) for x in reference.T])
        target, innovations = observed-center, reference-center
        old = receipt['rows'][day]
        close(center, old['center'])
        close(target, old['target_error'])
        require(np.array_equal(np.sign(innovations).astype(int), old['model_signs']),
                '#781 signs reproduced at every signed address')
        spot_ok = np.sign(target[0]) == np.sign(innovations[:, 0])
        require(spot_ok.any() and target[3] != 0., 'Nonzero target basis and spot direction supported')
        arithmetic, geometric = values['arithmetic'], values['geometric']
        variants = dict(original=(reference[:, 3], center[3]), arithmetic=(arithmetic, mean(arithmetic)),
                        arithmetic_fixed_mean=(arithmetic, center[3]), geometric=(geometric, mean(geometric)),
                        geometric_fixed_mean=(geometric, center[3]))
        row = dict(target_spot_sign=int(np.sign(target[0])), target_basis_sign=int(np.sign(target[3])),
                   spot_sign_addresses=int(spot_ok.sum()), variants={})
        for name, (basis, basis_mean) in variants.items():
            matches = joint_events(innovations, target, basis, basis_mean, observed[3])
            for type_, mask in matches.items():
                events[name][type_].append(mask)
            predictions[name].append(basis_mean)
            row['variants'][name] = {k: int(v.sum()) for k, v in matches.items()}
        if not row['variants']['original']['strict']:
            row['risk_pressure'] = risk_pressure(arithmetic, values['risk'], spot_ok, row['target_basis_sign'])
            row['geometric_best_bp'] = BPS*float(np.max(row['target_basis_sign']*centered(geometric)[spot_ok]))
            pressures.append(row['risk_pressure'])
        row['address_components'] = {k: y.tolist() for k, y in values.items()}
        samples.append(values)
        details[day] = row

    calendar = tuple(map(support.month, support.DAYS))
    strict_dates, relaxed_dates = ([d for d, flags in zip(support.DAYS, events['original'][key], strict=True)
                                     if not flags.any()] for key in ('strict', 'relaxed'))
    counts = {name: {k: tally(v, calendar) for k, v in rules.items()} for name, rules in events.items()}
    require(len(details) == 22 and sum(len(row['basis']) for row in samples) == 1856
            and counts['original'] == {'strict': {'months': 16, 'addresses': 472, 'shared': 13},
                                        'relaxed': {'months': 17, 'addresses': 536, 'shared': 15}}
            and len(strict_dates) == 6 and len(relaxed_dates) == 5 and set(relaxed_dates) <= set(strict_dates),
            'Exact #781 starting support and complete D sample')
    transfers = {name: {key: sum(int(np.count_nonzero(a != b)) for a, b in zip(
        events[name][key], events['original'][key], strict=True)) for key in events[name]}
        for name in MODES if name != 'original'}
    pooled = scale_summary(samples)
    prior_averages = archive_710['panels']['D']['all']['means']
    for old, new in (('logbasis', 'basis'), ('outlook', 'arithmetic'), ('premium_log', 'risk'),
                     ('premium', 'level_premium'), ('spread', 'level_spread'), ('growth', 'level_growth')):
        close(prior_averages[old], pooled[new]['mean_bp']/BPS)

    def range_(items):
        return [min(items), max(items)] if items else None

    risk = dict(count=len(pressures), permutation_excluded=sum(x['permuted_best_bp'] <= 0. for x in pressures),
                arithmetic_shortfall_bp=range_([x['required_arithmetic_shift_bp'] for x in pressures]),
                permuted_best_bp=range_([x['permuted_best_bp'] for x in pressures]),
                fixed_shape_unbounded=sum(x['fixed_shape_scale_infimum'] is None for x in pressures),
                fixed_shape_scales=range_([x['fixed_shape_scale_infimum'] for x in pressures
                                           if x['fixed_shape_scale_infimum'] is not None]))
    public = dict(months=22, addresses=1856, counts=counts, changed_address_masks=transfers, risk_only=risk,
                  basis_scores={name: score(np.array(values), market) for name, values in predictions.items()},
                  components_bp=pooled)
    private = dict(strict_dates=strict_dates, relaxed_dates=relaxed_dates, rows=details,
                   sources=dict(forecast=panel['sha256'], support781=digest(path_781),
                                finance760=digest(finance.directory(lab, edition)/'manifest.json')))
    return public, private
