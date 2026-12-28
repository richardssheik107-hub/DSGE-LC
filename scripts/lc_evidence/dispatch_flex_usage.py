"""#686. Yongshan two-product calendar test from the public #131 receipt."""
from datetime import date
from fractions import Fraction
from math import ceil, floor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .record import ROOT, VERIFY, digest, read, require


HERE = Path(__file__).resolve().parent
SOURCE = VERIFY / 'lc_evidence_plant_actuals_20261223.json'
PINS = (HERE / 'plant_actuals.py', HERE / 'plant_actuals_sources.py')
FILES = [*PINS, SOURCE, Path(__file__).resolve()]
HALF = Fraction('0.005')
YEAR = 365
PRODUCTS = ('LC', 'OH')
PERIODS = ('2025', '2026H1')
STOP = ('2025-01-01', '2026-01-01', '2026-07-01')


def _quantities():
    receipt = read(SOURCE)
    for path in PINS:
        require(digest(path, True) == receipt['sha256_lf'][path.relative_to(ROOT).as_posix()],
                'Intact #131 source of the public transcriptions')
    source = receipt['summary']['yongshan']
    windows = source['windows']
    calendar, dedication = {}, {}
    for i, period in enumerate(PERIODS):
        row = windows[period]
        start, end, switch, resume = map(date.fromisoformat, (STOP[i], STOP[i + 1], row['switch'], row['resume']))
        require(start < switch < resume < end and (resume - switch).days == row['elapsed_days']
                and {row['from_product'], row['to_product']} == set(PRODUCTS),
                'Intact dated switching and return intervals')
        elapsed = {row['from_product']: (switch - start).days, row['to_product']: (end - resume).days}
        require(all(elapsed[p] == row[p]['days'] for p in PRODUCTS), 'Same product days as #131')
        calendar[period] = elapsed
        dedication[period] = Fraction(row['dedicated_t_each'])

    for p in PRODUCTS:
        days = tuple(calendar[period][p] for period in PERIODS)
        printed = tuple(Fraction(str(windows[period][p]['reported_capacity_t'])) for period in PERIODS)
        production = tuple(Fraction(str(windows[period][p]['output_t'])) for period in PERIODS)
        annual_interval = [(printed[0] - dedication['2025'] + sign * HALF) * YEAR / days[0]
                           for sign in (-1, 1)]
        rate = ceil(annual_interval[0])
        require(rate == floor(annual_interval[1]) == source['rate_from_2025_t_per_year'][p],
                'Only one integer flexible annual capacity fits the rounded 2025 disclosure')
        flexible = tuple(Fraction(rate * d, YEAR) for d in days)
        dedicated = tuple(dedication[k] for k in PERIODS)
        require(all(abs(d + f - c) <= HALF for d, f, c in zip(dedicated, flexible, printed, strict=True)),
                'Both printed totals recover from the reported dedication and calendar')
        yield p, days, rate, printed, production, dedicated, flexible


def _fixed(capacity, prior, upper):
    """Maximize later tons at unchanged separate dedicated and flexible loads."""
    before, after = capacity
    result = linprog(-after, A_ub=[before, -before], b_ub=[prior[1], -prior[0]],
                     bounds=[(0., upper)] * 2, method='highs')
    require(result.success and result.x is not None, 'Original output interval must admit a fixed-load witness')
    return float(after @ result.x)


def _linear(capacity, output, upper):
    """Four load decisions and one epigraph variable for their largest absolute move."""
    a = np.zeros((8, 5))
    a[0, :2], a[2, 2:4] = capacity
    a[1], a[3] = -a[0], -a[2]
    a[4:6, :4] = [[-1., 0., 1., 0.], [0., -1., 0., 1.]]
    a[6:, :4] = -a[4:6, :4]
    a[4:, 4] = -1.
    rhs = [output[0][1], -output[0][0], output[1][1], -output[1][0], 0., 0., 0., 0.]
    fit = linprog([0., 0., 0., 0., 1.], A_ub=a, b_ub=rhs,
                  bounds=[(0., upper)] * 4 + [(0., None)], method='highs')
    require(fit.success and fit.x is not None and np.isfinite(fit.x).all()
            and np.max(a @ fit.x - rhs) <= 1.e-7
            and np.min(fit.x) >= -1.e-10
            and (upper is None or np.max(fit.x[:4]) <= upper + 1.e-10),
            'Verified numerical minimax witness')
    return float(fit.x[-1])


def _algebra(d, f, band, upper):
    """Sharp rational lower bound and a load pair that attains it."""
    d0, d1 = d
    f0, f1 = f
    q0, q1 = band[0][1], band[1][0]
    ratio = d1 / d0
    require(0 < f1 / f0 < ratio and q1 > ratio * q0,
            'Signed calendar shortfall with the dedicated line relatively less constrained')
    # q1 <= ratio*q0 + (d1+f1)*delta, because the prior flexible
    # load is nonnegative and later flexible capacity shrinks more.
    change = (q1 - ratio * q0) / (d1 + f1)
    prior = (q0 / d0, Fraction(0))
    current = (prior[0] + change, change)
    if upper is not None and max(*prior, *current) > upper:
        # To produce q1 at the least cost in prior-equivalent capacity,
        # fill the more efficiently retained dedicated line first.
        flexible_now = (q1 - d1 * upper) / f1
        require(0 < flexible_now <= upper, 'Current dedicated cap binds in this case')
        current = (upper, flexible_now)
        change = (d0 * current[0] + f0 * current[1] - q0) / (d0 + f0)
        prior = tuple(z - change for z in current)
    require(change > 0 and min(*prior, *current) >= 0
            and (upper is None or max(*prior, *current) <= upper)
            and d0 * prior[0] + f0 * prior[1] == q0
            and d1 * current[0] + f1 * current[1] == q1
            and all(y - x == change for x, y in zip(prior, current, strict=True)),
            'Exact capacity and output witness attains the algebraic lower bound')
    return change, prior, current


def _compare(dedicated, flexible, output):
    band = [(v - HALF, v + HALF) for v in output]
    capacity = np.array(list(zip(dedicated, flexible, strict=True)), dtype=float)
    ratio = dedicated[1] / dedicated[0]
    prior_max = band[0][1]
    fixed_max = ratio * prior_max
    scenarios = {}
    for key, upper in (('bounded', 1), ('uncapped', None)):
        require(upper is None or prior_max <= upper * dedicated[0],
                'Dedicated-only allocation attains the maximum fixed-load output')
        fixed = _fixed(capacity, [float(b) for b in band[0]], upper)
        require(abs(fixed - float(fixed_max)) <= 1.e-7 and fixed_max < band[1][0],
                'Fixed loads fail even allowing display rounding')
        numerical = _linear(capacity, band, upper)
        exact, before, after = _algebra(dedicated, flexible, band, upper)
        require(abs(numerical - float(exact)) <= 1.e-10, 'LP and exact rational certificate agree')
        scenarios[key] = dict(load_upper=upper, fixed_feasible=False, minimum_change_pp=float(exact * 100),
                              witness=[[float(r) for r in s] for s in (before, after)])
    return dict(dedicated_t=list(map(float, dedicated)), flexible_t=list(map(float, flexible)),
                fixed_max_t=float(fixed_max), fixed_shortfall_t=float(band[1][0] - fixed_max),
                scenarios=scenarios)


def compute():
    """Return the public two-period arithmetic and conditional tight bounds."""
    by_product = {}
    days_h1 = (date.fromisoformat(STOP[2]) - date.fromisoformat(STOP[1])).days
    for p, days, rate, printed, output, dedicated, flex in _quantities():
        prorated = (dedicated[0], dedicated[0] * days_h1 / YEAR)
        by_product[p] = dict(flexible_days=list(days), flexible_annual_t=rate,
                             printed_capacity_t=list(map(float, printed)), output_t=list(map(float, output)),
                             disclosed=_compare(dedicated, flex, output), prorated=_compare(prorated, flex, output))
    return dict(id=686, periods=list(PERIODS), witness_order=['dedicated', 'flexible'],
                rounding_half_t=float(HALF), dedicated_proration=[days_h1, YEAR],
                hard_100_percent_limit_verified=False, products=by_product)
