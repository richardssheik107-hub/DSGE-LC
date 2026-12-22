"""Necessary single-factor conditions for survey utilization, with free calendar effects."""
import argparse
from pathlib import Path

import numpy as np

from . import route_dimension as rd
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months, private_directory,
                     read, require, write_json)

OUT = VERIFY / 'lc_evidence_intensity_dimension_20261222.json'
FILES = [*rd.FILES, rd.OUT, Path(__file__).resolve()]
PLAN = dict(samples=rd.PLAN['samples'], routes=rd.PLAN['routes'], rounding_pp=.5,
            drops=['date', 'year', 'calendar_month'],
            scope='Printed utilization in percent. Year and calendar-month effects are additive '
                  'in one projected log contrast. No bounds on their size. Necessary conditions only.')
KEYS = ('rounded', 'annual', 'calendar', 'both')


def indicators(labels):
    _, index = np.unique(labels, return_inverse=True)
    return np.eye(index.max() + 1)[index]


def additive(q, years, calendar, radius):
    """One intercept per year plus free projected calendar offsets, not year-month interactions."""
    require(q.shape == (len(years), 3) and len(years) == len(calendar)
            and np.isfinite(q).all() and q.min() > radius >= 0 and q.max() <= 100, 'Rates')
    d = np.column_stack((indicators(years), indicators(calendar)[:, 1:]))
    # A free projected effect b is represented by b+ minus b- in rd.minimum.
    # Keep this relaxation even when the fitted normal has zero salt loading.
    c = np.zeros(4 + 2*d.shape[1])
    c[-1] = 1.
    limits = np.zeros(2*len(q))
    values = []
    for s in np.ones(3) - 2*np.eye(3):
        low, high = (np.log(q + sign*radius*s)*s for sign in (-1, 1))
        le = np.vstack([np.column_stack((low, -d, d, -np.ones(len(q)))),
                        np.column_stack((-high, d, -d, -np.ones(len(q))))])
        eq = np.zeros((2, len(c)))
        eq[0, :3], eq[1, :3] = s, 1.
        width = rd.minimum(c, le, limits, eq, np.array([0., 1.]))
        require(width is not None, 'Additive LP')
        values.append(width)
    return float(np.tanh(min(values)))


def inspect(q, years, calendar):
    r = PLAN['rounding_pp']
    groups = np.zeros(len(q), int)
    return dict(rounded=rd.factor(q, groups, r), annual=rd.factor(q, years, r),
                calendar=rd.factor(q, calendar, r), both=additive(q, years, calendar, r))


def nested(row):
    require(all(0 <= row[k] < 1 for k in KEYS), 'Rate bounds')
    for k in ['annual', 'calendar']:
        require(row['both'] <= row[k] + 1e-7 and row[k] <= row['rounded'] + 1e-7,
                'Fixed effect nesting')


def drops(seq):
    return dict(date=np.array(seq), year=np.array([s[:4] for s in seq]),
                calendar_month=np.array([s[5:] for s in seq]))


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and list(v['result']) == list(PLAN['samples']), 'Design')
    for name, row in v['result'].items():
        seq = months(*PLAN['samples'][name])
        nested(row)
        require(row['n'] == len(seq) and row['rounded'] <= row['point'] + 1e-7 < 1
                and 0 <= row['upper_relaxed'] <= len(seq)*3, 'Sample')
        require(list(row['leave']) == PLAN['drops'], 'Drops')
        for key, labels in drops(seq).items():
            w = row['leave'][key]
            count = len(np.unique(labels))
            if count == 1:
                require(w is None, 'Empty remaining sample')
                continue
            nested(w)
            require(w['count'] == count and all(w[k] <= row[k] + 1e-7 for k in KEYS),
                    'Deletion nesting')
        if name == 'same_year':
            close(row['annual'], row['rounded'])
            close(row['calendar'], 0.)
            close(row['both'], 0.)
    return v


def run(base, out):
    private_directory(out)
    rd.validate(read(rd.OUT))
    rd.sr.validate(read(rd.sr.OUT))
    table = {r['month']: r for r in rd.sr.cost.panel(base)}
    result, leave = {}, []
    for name, dates in PLAN['samples'].items():
        seq = months(*dates)
        q = np.array([[float(table[t][r + '_pct']) for r in PLAN['routes']] for t in seq])
        require(np.isfinite(q).all() and q.min() > PLAN['rounding_pp'] and q.max() <= 100,
                'Invalid printed utilization')
        labels = drops(seq)
        y, m = labels['year'], labels['calendar_month']
        values = inspect(q, y, m)
        values.update(n=len(q), upper_relaxed=int((q + PLAN['rounding_pp'] > 100).sum()),
                      point=rd.factor(q, np.zeros(len(q), int)), leave={})
        close(additive(q, y, np.zeros(len(y)), PLAN['rounding_pp']), values['annual'], 1e-7)
        close(additive(q, np.zeros(len(y)), m, PLAN['rounding_pp']), values['calendar'], 1e-7)
        for k, group in labels.items():
            rows = []
            for label in np.unique(group):
                keep = group != label
                if not keep.any():
                    continue
                w = inspect(q[keep], y[keep], m[keep])
                nested(w)
                require(all(w[t] <= values[t] + 1e-7 for t in KEYS), 'Non-nested deletion')
                rows.append(dict(sample=name, drop=k, excluded=label, n=int(keep.sum()), **w))
            leave.extend(rows)
            values['leave'][k] = (dict(count=len(rows), **{t: min(w[t] for w in rows) for t in KEYS})
                                  if rows else None)
        result[name] = values
    return finish(out, validate(dict(plan=PLAN, sha256_lf=fingerprints(FILES), result=result)),
                  {'drop.csv': leave})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for key in ['base', 'out']:
        cli.add_argument('--' + key, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    v = run(args.base, args.out)
    if args.publish:
        write_json(OUT, v)
