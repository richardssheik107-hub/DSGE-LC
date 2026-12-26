"""Authorized relative production domains for the #509 model comparison."""

from datetime import date, timedelta
from itertools import product
from math import log
from pathlib import Path

from . import delivery_capacity as capacity
from .record import ROOT, mapped, months, read, require, rows


BOOK = ROOT / 'references/lc_evidence_delivery_book_20261226.json'
FILES = [BOOK, capacity.OUT, *capacity.FILES, Path(__file__).resolve()]


def change_domain(previous, current):
    """Return a rectangle in (q, c) mapped into (q, c, q-c), in log units."""
    q, c = [tuple(map(log, capacity.ratio(current[name], previous[name])))
            for name in ('output', 'capacity')]
    vertices = tuple((x, y, x-y) for x, y in product(q, c))
    load = tuple(point[2] for point in vertices)
    return dict(q=q, c=c, v_marginal=(min(load), max(load)), vertices=vertices)


def matched_changes(levels, targets):
    data = {}
    for target in targets:
        previous = (date.fromisoformat(target + '-01') - timedelta(days=1)).isoformat()[:7]
        if previous in levels and target in levels:
            data[target] = {method: change_domain(levels[previous][method], levels[target][method])
                            for method in capacity.METHODS}
    return data


def measured_levels(study, version):
    require(version in ('A', 'B'), 'Choose authorized copy A or B')
    study = Path(study)
    capacity.verify(read(capacity.OUT))
    stack_folder = study / '供给扩张_20261225/同源口径A' / {'A': '核验', 'B': '试算02'}[version]
    survey_folder = study / '真实校准_20261225' / ('工艺' + version)
    bars = mapped(rows(stack_folder / 'stack.csv', read(capacity.STACK)['local_sha256']['stack.csv']), 'month')
    survey = mapped(rows(survey_folder / 'routes.csv', read(capacity.ROUTES)['local_sha256']['routes.csv']), 'month')
    full = months(*capacity.PLAN['windows']['extension'])
    main = months(*capacity.PLAN['windows']['main'])
    require(sorted(bars) == full and set(main) <= survey.keys(), 'Original capacity calendar')
    require(all(survey[m]['report'] == capacity.PLAN['main_tonghui_edition'] for m in main),
            'Use only the main Tonghui issue')
    width = capacity.axis_error(bars)
    return {m: capacity.monthly(bars[m], survey[m], width) for m in main}


def levels(study, version='A'):
    """Read all 21 original month levels as (q, c) log intervals by chart method."""
    return {month: {method: dict(q=tuple(map(log, item['output'])), c=tuple(map(log, item['capacity'])))
                    for method, item in by_method.items()}
            for month, by_method in measured_levels(study, version).items()}


def observations(study, version='A'):
    """Read one signed archive copy. The score calendar never replaces the actual previous month.

    Each date contains ``shared_axis`` and ``rectangle``. The ``q`` and ``c``
    coordinates vary independently within their intervals for that date.
    ``v_marginal`` is a projection, and joint feasibility is defined by the four
    (q, c, q-c) ``vertices``. Use ``levels`` to constrain shared source months
    across multiple differences.
    """
    design = read(BOOK)
    targets = (m for m in months(*design['months']) if m != design['exclude'])
    return matched_changes(measured_levels(study, version), targets)
