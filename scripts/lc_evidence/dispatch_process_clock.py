"""#675. Retrospective Tonghui primary production on the #665 calendar."""
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import (delivery_market as calendar, delivery_recycling as scopes,
               dispatch_advance_joint as joint, dispatch_spot_split as log_parts,
               emp_market as market, emp_routes as routes)
from .record import mapped, read, require, rows


FILES = list(dict.fromkeys([
    *joint.FILES, *calendar.FILES, *scopes.FILES, *log_parts.FILES, *routes.FILES,
    *market.FILES, scopes.OUT, routes.OUT, market.OUT, Path(__file__).resolve(),
]))
ROUTES = ('sc', 'mica', 'salt')
FIELDS = ('q_sc', 'q_mica', 'q_salt')
TOL = 1.e-12


def _previous(month):
    return (date.fromisoformat(month + '-01') - timedelta(days=1)).isoformat()[:7]


def _window(levels, main, days):
    """Use the actual prior calendar month even when it is outside the score roster."""
    prior = tuple(map(_previous, days))
    needed = set(days) | set(prior)
    require(needed <= levels.keys() and needed <= main.keys(), 'Complete primary production levels')
    for month in needed:
        q = levels[month]
        declared = float(main[month]['q'])
        require(np.isfinite(q).all() and (q > 0.).all()
                and q.sum() == declared, 'Same primary production total in both signed tables')

    before = np.stack([levels[month] for month in prior])
    after = np.stack([levels[month] for month in days])
    result = log_parts._log_parts(before.sum(1), after.sum(1),
                                  dict(zip(FIELDS, (after - before).T, strict=True)), 'Primary output')
    target = np.array([float(main[month]['dq']) for month in days])
    require(np.isfinite(target).all() and np.allclose(sum(result.values()), target, rtol=0., atol=TOL),
            'Contributions must reproduce the signed main primary growth')
    return result


def _read(study, edition, route_receipt, market_receipt, needed):
    folder = study / '真实校准_20261225'
    table = mapped(rows(folder / ('工艺' + edition) / 'routes.csv',
                        route_receipt['local_sha256']['routes.csv']), 'month')
    main = mapped(rows(folder / ('市场' + edition) / 'monthly.csv',
                       market_receipt['local_sha256']['monthly.csv']), 'month')
    schedule, sources = routes.schedule(), route_receipt['sources']
    require(list(table) == routes.DATES and needed <= table.keys(), 'Complete signed Tonghui route table')
    levels = {}
    for month in needed:
        row = table[month]
        version = sources[schedule[month]]
        require(all(row[key] == str(value) for key, value in version.items()),
                'Same signed Tonghui source, edition and page')
        q = np.array([int(row[key + '_t']) for key in ROUTES], dtype=float)
        require(q.sum() == int(row['primary_t']), 'Three original routes add to signed primary output')
        levels[month] = q
    return levels, main


def observed(base):
    """Return three (22,) arrays in #665 order, reconciled independently in A and B.

    The input is the delivery experiment directory. The signed route and
    market tables sit beneath its parent. This is an ex-post output series;
    the selected report dates do not establish pre-announcement availability.
    """
    base = Path(base)
    require(base.is_dir(), 'Existing delivery experiment directory')
    days = tuple(joint.DAYS)
    require(len(days) == len(set(days)) == 22 and days == tuple(calendar.WINDOWS['all'])
            and all(calendar.PRIOR[month] == _previous(month) for month in days),
            'Frozen #665 targets and natural-month parents')
    scopes.verify(read(scopes.OUT))
    route_receipt, market_receipt = read(routes.OUT), read(market.OUT)
    routes.validate(route_receipt)
    market.validate(market_receipt)
    needed = set(days) | {_previous(month) for month in days}
    a, b = (_read(base.parent, version, route_receipt, market_receipt, needed) for version in ('A', 'B'))
    require(all(np.array_equal(a[0][month], b[0][month]) for month in needed), 'Same signed route levels in A and B')
    original, replica = (_window(levels, main, days) for levels, main in (a, b))
    require(all(np.array_equal(original[k], replica[k]) for k in FIELDS), 'Same signed contributions in A and B')
    return original
