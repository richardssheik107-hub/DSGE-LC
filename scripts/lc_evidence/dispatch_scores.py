"""Paired whole-window scores for frozen dispatch forecasts on one market clock."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from . import delivery_history_directions as directions, delivery_history_market as market
from .record import require

FIELDS = market.FIELDS
EPS = market.seq.market.EPS
MIN = directions.MIN_OBSERVATIONS
FILES = list(dict.fromkeys([*market.FILES, *directions.FILES, Path(__file__).resolve()]))
ARMS = ('observed', 'reference', 'candidate')
GAIN_FIELDS = (*FIELDS, 'joint')


def _months(dates):
    require(len(dates) >= 2 and all(isinstance(d, str) and len(d) == 7 and d[4] == '-'
                                   and (d[:4] + d[5:]).isascii() and (d[:4] + d[5:]).isdigit()
                                   and 1 <= int(d[5:]) <= 12 for d in dates),
            'At least two registered YYYY-MM targets')
    month_ids = np.asarray([12 * int(d[:4]) + int(d[5:]) for d in dates])
    require(np.all(np.diff(month_ids) > 0), 'Unique targets in chronological order')
    return month_ids


def _segments(month_ids):
    splits = np.flatnonzero(np.diff(month_ids) > 1) + 1
    # A calendar with one continuous run uses its two chronological halves.
    # In the registered #571 calendar the original gap defines the two runs.
    if not len(splits):
        splits = [len(month_ids) // 2]
    return np.split(np.arange(len(month_ids)), splits)


def _early(dates, early):
    if isinstance(early, Mapping):
        require(set(early) == set(dates) and all(isinstance(flag, (bool, np.bool_)) for flag in early.values()),
                'A conservative flag for every target')
        return np.asarray([early[d] for d in dates], dtype=bool)
    selected = set(early)
    require(selected <= set(dates), 'Only registered targets in the conservative window')
    return np.asarray([d in selected for d in dates], dtype=bool)


def _aligned(dates, panel):
    require(isinstance(panel, Mapping), 'One date-keyed outcome or forecast panel')
    values = np.full((len(dates), len(FIELDS)), np.nan)
    present = np.zeros(len(dates), dtype=bool)
    for j, d in enumerate(dates):
        row = panel.get(d)
        if row is None:
            continue
        row = np.asarray(row)
        require(row.shape == (len(FIELDS),) and row.dtype.kind in 'fiu' and np.isfinite(row).all(),
                'Use finite four-axis rows or mark the target missing')
        values[j] = row
        present[j] = True
    return values, present


def _loss_signs(actual, reference, candidate):
    """Use equal axes and the original observed-square denominator in this window."""
    with np.errstate(over='raise', invalid='raise'):
        denominator = np.square(actual).sum(axis=0)
        delta = (np.square(reference - actual) - np.square(candidate - actual)).sum(axis=0)
        available = denominator > EPS
        gains = np.divide(delta, denominator, out=np.zeros_like(delta), where=available)
    signs = {k: directions.sign(float(v), EPS) if ok else None
             for k, v, ok in zip(FIELDS, gains, available, strict=True)}
    signs['joint'] = directions.sign(float(gains.mean()), EPS) if available.all() else None
    return signs


def _window(mask, panels, present):
    expected = int(mask.sum())
    paired = int((mask & np.logical_and.reduce(present)).sum())
    missing = {name: int((mask & ~valid).sum()) for name, valid in zip(ARMS, present, strict=True)}
    row = dict(targets=expected, paired=paired, missing=dict(any=expected - paired, **missing),
               direction_hits=None, direction_advantage=None, relative_gain=None)
    if expected != paired or expected < MIN:
        return row
    actual, reference, candidate = [x[mask] for x in panels]
    hits = dict(reference=market.directions(reference, actual), candidate=market.directions(candidate, actual))
    row['direction_hits'] = hits
    row['direction_advantage'] = {k: directions.sign(hits['candidate'][k] - v)
                                  for k, v in hits['reference'].items()}
    row['relative_gain'] = _loss_signs(actual, reference, candidate)
    return row


def _frequency(values):
    return dict(positive=values.count('positive'), negative=values.count('negative'),
                zero=values.count('zero'), uninformative=values.count(None))


def _announcement_summary(windows):
    scored = [row for row in windows if row['relative_gain'] is not None]
    return dict(windows=len(windows), scored=len(scored),
                incomplete=sum(row['paired'] < row['targets'] for row in windows),
                below_minimum=sum(row['targets'] < MIN for row in windows),
                relative_gain={k: _frequency([row['relative_gain'][k] for row in scored]) for k in GAIN_FIELDS},
                direction_advantage={k: _frequency([row['direction_advantage'][k] for row in scored])
                                     for k in directions.GROUPS})


def score(dates, observed, reference, candidate, early, groups):
    """Score preselected forecasts on the caller's same-source, paired calendar.

    Rows of each mapping are [spot change, output change, stock change,
    premium level]. A missing key or None is a failed or missing target. Early
    is a complete boolean map or a set of targets. Groups maps every target to
    its original announcement month. Calendar masks depend on neither forecast
    nor outcome. The result discloses only counts and signs.
    """
    dates = tuple(dates)
    month_ids = _months(dates)
    require(isinstance(groups, Mapping) and set(groups) == set(dates)
            and all(isinstance(group, str) and group for group in groups.values()),
            'One original announcement group per registered target')
    panels, present = zip(*(_aligned(dates, data) for data in (observed, reference, candidate)), strict=True)
    all_targets = np.ones(len(dates), dtype=bool)
    early_mask = _early(dates, early)
    segments = _segments(month_ids)
    no_segment = {f'omit_{j}': _window(~np.isin(np.arange(len(dates)), segment), panels, present)
                  for j, segment in enumerate(segments, 1)}
    by_date = np.asarray([groups[d] for d in dates], dtype=str)
    no_announcement = [_window(by_date != group, panels, present) for group in dict.fromkeys(by_date)]
    return dict(full=_window(all_targets, panels, present), early=_window(early_mask, panels, present),
                leave_segment=no_segment, leave_announcement=_announcement_summary(no_announcement))
