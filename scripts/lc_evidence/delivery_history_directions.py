"""#539. Release only common-window market counts and signs from a checked #538."""
from math import isfinite
from pathlib import Path

from . import delivery_history_market as market
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_delivery_history_directions_20261226.json'
FILES = [REG, Path(__file__).resolve()]
MIN_OBSERVATIONS = 6
FAMILIES = tuple(map(str, market.FAMILIES))
BASES = tuple(map(str, market.BASES))
SCOPES = market.SCOPES
GROUPS = tuple(market.seq.GROUPS)
QUADRANTS = tuple(f'{p},{q}' for p in (-1, 0, 1) for q in (-1, 0, 1))
COVARIANCE = ('within', 'between', 'total')


def count(value, n):
    require(type(value) is int and 0 <= value <= n, 'Integer count within the common denominator')
    return value


def sign(value, tol=0.):
    require(type(value) in (int, float) and isfinite(value), 'Finite diagnostic required')
    return 'positive' if value > tol else 'negative' if value < -tol else 'zero'


def hits(row, n):
    return {k: count(row[k], n) for k in GROUPS}


def gains(z, dates):
    n = len(dates)
    require(count(z['n'], n) == n, 'Same dates for the relative loss contrast')
    if z.get('status') == 'insufficient_months_or_variation':
        return None
    return dict(joint=sign(z['joint_gain']), components={k: sign(v) for k, v in
                zip(market.FIELDS, z['relative_gain'], strict=True)})


def monthly(row, dates):
    n = len(dates)
    up, down, jointly = (count(row[k], n) for k in ('price_up', 'stock_down', 'price_up_stock_down'))
    quadrants = {k: count(row['price_output_quadrants'][k], n) for k in QUADRANTS}
    require(jointly <= min(up, down) and sum(quadrants.values()) == n and
            sum(quadrants[f'1,{q}'] for q in (-1, 0, 1)) == up, 'Same conditional-mean sign partition')
    return dict(
        price_up=up, stock_down=down, price_up_stock_down=jointly, price_output_quadrants=quadrants,
        price_output_covariance={k:sign(row['covariance'][k], market.seq.market.EPS) for k in COVARIANCE},
        scopes={q:dict(direction_hits=hits(row['market'][q]['forecast']['direction_hits'], n),
                       direct_to_model=gains(row['market'][q]['direct_to_model'], dates)) for q in SCOPES},
    )


def observed_and_direct(rows, n):
    base = rows['532']['market']
    result = {}
    for q in SCOPES:
        direct = hits(base[q]['direct']['direction_hits'], n)
        covariance = base[q]['covariance']
        require(all(hits(r['market'][q]['direct']['direction_hits'], n) == direct
                    and r['market'][q]['covariance'] == covariance for r in rows.values()),
                'One direct comparator and observed covariance per output measure')
        result[q] = dict(direction_hits=direct,
                         observed_price_output_covariance=sign(covariance, market.seq.market.EPS))
    return result


def paths(models, h, starts):
    rows = {family: models[family]['chains'][str(h)] for family in FAMILIES}
    require(all(row['common'] == starts for row in rows.values()),
            'Same eligible first date and underlying trees for each sequence horizon')
    n = len(starts)
    if n < MIN_OBSERVATIONS:
        return None
    out = {}
    for family, row in rows.items():
        out[family] = {}
        for q in SCOPES:
            scope = {}
            for k in GROUPS:
                z = row['scopes'][q]['common'][k]
                supported, separate, lost = (count(z[f], n) for f in ('any_path', 'distinct_choices', 'lost_chaining'))
                require(count(z['n'], n) == n and supported + lost == separate,
                        'Common start count and ancestry partition')
                scope[k] = dict(same_path=supported, separate_steps=separate, lost_chaining=lost)
            out[family][q] = scope
    return dict(common_starts=n, families=out)


def shared_models(scored):
    models = scored['models']
    require(set(models) == set(FAMILIES), 'Exactly the three related families')
    rows = {family: models[family]['monthly']['common'] for family in FAMILIES}
    dates = rows['532']['dates']
    n = len(dates)
    require(dates == [d for d in market.seq.DAYS if d in set(dates)]
            and all(r['dates'] == dates and count(r['n'], n) == n for r in rows.values()),
            'One whole-window common set in original calendar order')
    return models, rows, dates


def summary(a):
    """Caller supplies one already matched #538 record. This function reads no private files."""
    s = a['scored']
    require(a['id'] == 538 and s['id'] == 535 and a['ix'] in (1, 3)
            and a['mode'] in ('free', 'near') and a['denom'] in ('ratio', 'level')
            and s['denominator'] == a['denom'] and s['policy'] == f"i{a['ix']}_{a['mode']}",
            'One checked report, rule and denominator')
    models, rows, dates = shared_models(s)
    n = len(dates)
    out = dict(targets=len(market.seq.DAYS), common_months=None, families=None, direct=None,
               contrasts_to_532=None, chains={str(h): None for h in (1, 2, 3)})
    if n < MIN_OBSERVATIONS:
        return out
    out.update(common_months=n, families={f: monthly(rows[f], dates) for f in FAMILIES},
               direct=observed_and_direct(rows, n), contrasts_to_532={})
    for f in BASES:
        z = s['contrasts_to_532'][f]['common']
        require(z['dates'] == dates and count(z['n'], n) == n, 'Legacy contrast must use the common cohort')
        out['contrasts_to_532'][f] = {q: gains(z['scopes'][q], dates) for q in SCOPES}
    common = set(dates)
    for h, windows in market.seq.cohorts().items():
        starts = [w[0] for w in windows if w[0] in common]
        out['chains'][str(h)] = paths(models, h, starts)
    return out
