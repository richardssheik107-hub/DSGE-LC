"""#578. Retrospective decomposition of the #572 cross-month covariance gap."""

from collections import Counter
from pathlib import Path

import numpy as np

from . import delivery_sequences as sequence
from .delivery_history_directions import sign
from .delivery_history_release import validate_counts
from .delivery_signs import moments
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_delivery_lag_covariance_20261226.json'
FILES = [REG, Path(__file__).resolve()]
DAYS = tuple(sequence.DAYS)
EPS = sequence.market.EPS
MIN_MONTHS = 5
MODELS = ('544', '571')
SOURCES = ('observed', *MODELS)
COMPONENTS = ('prior_basis', 'relative_price', 'plan_growth', 'execution')
DOMINANT = (*COMPONENTS, 'tie')
SIGNS = ('positive', 'negative', 'zero')


def components(price, output, prior_basis, plan):
    """Each row gives the two price components followed by the two quantity components."""
    return np.column_stack((prior_basis, price-prior_basis, plan, output-plan))


def finite(x, shape):
    a = np.asarray(x)
    require(a.shape == shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite dated means in their original order')
    return a.astype(float, copy=False)


def panels(scored):
    coverage = scored['coverage']
    require((scored['id'], scored['family']) == (559, 571) and len(DAYS) == 22
            and coverage == dict(targets=22, dates=list(DAYS), missing={}),
            'Complete relabeled #572 window required')
    obs = scored['market']
    fit = scored['conditioning_fit']
    dates = set(DAYS)
    require(set(obs) == set(fit['monthly']) == dates and fit['n'] == 22,
            'Same target calendar for market and conditional means')
    point = finite([[obs[d][k] for k in ('spot', 'steel', 'prev', 'g')] for d in DAYS], (22, 4))
    result = {'observed': components(*point.T)}
    for arm in MODELS:
        series = scored['arms'][arm]['series']
        require(set(series) == dates, 'All model conditional means share the observed window')
        totals = finite([series[d]['mean'] for d in DAYS], (22, 4))
        moment_rows = [fit['monthly'][d] for d in DAYS]
        fit_means = finite([row['models'][arm]['mean_moments'] for row in moment_rows], (22, 2))
        planned, basis = fit_means.T
        values = components(totals[:, 0], totals[:, 1], basis, planned)
        for i, row in enumerate(moment_rows):
            if 'target' in row:
                require(np.max(np.abs(finite(row['target'], (2,))-point[i, [3, 2]])) <= EPS,
                        'Conditioning targets are the same observed plan and previous quote')
            check = row['models'][arm].get('output_identity')
            if check is not None:
                expected = [planned[i], values[i, 3], totals[i, 1]]
                reported = [check[k] for k in ('planned_growth', 'execution', 'realized_growth')]
                require(np.max(np.abs(finite(reported, (3,))-expected)) <= EPS,
                        'Own conditional planned and realized output identity')
        result[arm] = values
    return result


def covariance(a, b):
    """Original population convention on matched monthly conditional means."""
    return float(moments(np.column_stack((a, b)))[0, 1])


def totals(parts):
    return parts[:, :2].sum(axis=1), parts[:, 2:].sum(axis=1)


def comparison(observed, model):
    obs_price, obs_output = totals(observed)
    mod_price, mod_output = totals(model)
    obs_cov = covariance(obs_price, obs_output)
    mod_cov = covariance(mod_price, mod_output)
    gap = obs_cov-mod_cov
    midpoint_p, midpoint_q = (obs_price+mod_price)/2., (obs_output+mod_output)/2.
    delta = (observed-model).T
    contributions = [covariance(delta[0], midpoint_q), covariance(delta[1], midpoint_q),
                     covariance(delta[2], midpoint_p), covariance(delta[3], midpoint_p)]
    require(abs(sum(contributions)-gap) <= EPS, 'Four midpoint terms exactly recover the covariance gap')
    replacements = [covariance(mod_price+delta[0], mod_output), covariance(mod_price+delta[1], mod_output),
                    covariance(mod_price, mod_output+delta[2]), covariance(mod_price, mod_output+delta[3])]
    magnitude = np.abs(contributions)
    maximum = int(magnitude.argmax())
    largest = 'tie' if int((magnitude[maximum]-magnitude <= EPS).sum()) > 1 else COMPONENTS[maximum]
    return dict(observed=obs_cov, model=mod_cov, gap=gap,
                contribution=dict(zip(COMPONENTS, contributions, strict=True)),
                replaced_covariance=dict(zip(COMPONENTS, replacements, strict=True)),
                largest_absolute=largest)


def window(data, keep):
    obs = data['observed'][keep]
    matches = {arm: comparison(obs, data[arm][keep]) for arm in MODELS}
    return dict(covariance={'observed': matches['544']['observed'],
                            **{arm: matches[arm]['model'] for arm in MODELS}}, models=matches)


def render(windows, single=False):
    def render_sign(values):
        labels = [sign(value, EPS) for value in values]
        if single:
            return labels[0]
        count = Counter(labels)
        return {key: count[key] for key in SIGNS}

    def model(arm):
        examples = [w['models'][arm] for w in windows]
        dominant = Counter(row['largest_absolute'] for row in examples)
        return dict(gap=render_sign(row['gap'] for row in examples),
                    **{label: {k: render_sign(row[label][k] for row in examples) for k in COMPONENTS}
                       for label in ('contribution', 'replaced_covariance')},
                    largest_absolute={key: dominant[key] for key in DOMINANT})

    return dict(covariance={k: render_sign(w['covariance'][k] for w in windows) for k in SOURCES},
                models={arm: model(arm) for arm in MODELS})


def summarize(scored, masks):
    """Return public signs and counts only. Mask True retains that target month."""
    data = panels(scored)
    require(isinstance(masks, dict), 'Mask groups keyed by public diagnostic name')
    groups = {}
    for name, items in masks.items():
        require(isinstance(name, str) and name and name.isascii()
                and all(c.isalnum() or c == '_' for c in name) and isinstance(items, list),
                'Named public mask groups contain lists of boolean arrays')
        require(all(isinstance(keep, np.ndarray) and keep.shape == (22,) and keep.dtype.kind == 'b'
                    and keep.sum() >= MIN_MONTHS for keep in items),
                'All masks are length-22 boolean arrays retaining at least five months')
        groups[name] = dict(masks=len(items), **render([window(data, keep) for keep in items]))
    result = dict(months=len(DAYS),
                  whole_window=render([window(data, np.ones(len(DAYS), dtype=bool))], single=True),
                  mask_groups=groups)
    validate_counts(result)
    return result
