"""#674. Signed steel plans, realized output and timing on the #665 calendar."""

from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import (delivery_news_timing as timing, dispatch_advance_joint as advance,
               dispatch_round_inputs as rounding, inventory_vintages as inventory)
from .record import ROOT, VERIFY, digest, mapped, months, read, require, rows


DAYS = tuple(advance.DAYS)
CLOCK = VERIFY / 'lc_evidence_delivery_news_report_20261226.json'
CAT_INDEX = inventory.CAT / 'sources.csv'
CAT_SUMMARY = inventory.CAT / 'summary.json'
FILES = list(dict.fromkeys([*timing.FILES, *rounding.FILES, CLOCK, CAT_INDEX, CAT_SUMMARY,
                            Path(inventory.__file__).resolve(), Path(advance.__file__).resolve(),
                            Path(__file__).resolve()]))


def _expansion_sources():
    expected = read(CAT_SUMMARY)['sha256_lf'][CAT_INDEX.relative_to(ROOT).as_posix()]
    require(digest(CAT_INDEX, lf=True) == expected, 'Signed expansion source catalogue')
    index = mapped(rows(CAT_INDEX), 'id')
    result = {}
    for month, key in inventory.EXPAND.items():
        item = index[key]
        require(item['source'] == 'Mysteel' and item['evidence'] == 'output_boundary'
                and item['frequency'] == 'monthly' and item['scope'].startswith(month),
                'Explicit dual-sample production evidence')
        result[month] = item['url']
    return result


def _issue_url(value):
    url = urlsplit(value)
    require(url.scheme == 'https' and url.hostname in ('xny.mysteel.com', 'xny.m.mysteel.com'),
            'Steel production issue source')
    return url.path


def _assemble(plans, market, clocks, expansions, days):
    require(tuple(clocks) == tuple(days) and set(expansions) <= set(days),
            'Ordered clock and expansion support')
    quantities = rounding._assemble(plans, market, days)
    results = []
    for d in days:
        issue, clock = plans[d], clocks[d]
        prev = rounding._previous(d)
        forecast, realization = (timing.day(issue[k]) for k in ('forecast', 'release'))
        score, prior_quote = (timing.day(market[m]['day']) for m in (d, prev))
        require(issue['target'] == d and issue['direct'] == '1'
                and market[d]['rank'] == market[prev]['rank'] == '10'
                and prior_quote.isoformat()[:7] == prev and score.isoformat()[:7] == d
                and prior_quote < forecast < score < realization
                and (clock['d0'], clock['score']) == (prior_quote, score)
                and clock['printed']['target_announcement'] == forecast
                and clock['printed']['realized_steel'] == realization,
                'Steel plan and realization must retain the original strict trading-day clock')
        conservative = clock['safe']['target_announcement']
        require(conservative is None or conservative >= forecast, 'Conservative date cannot precede the label')
        early = timing.classify(conservative, score) == 'before'
        joint = timing.fit_status(clock) == 'before'
        require(not joint or early, 'Joint clock requires an early plan')
        expanded = 'expanded' in issue['flags'].split('|')
        require(expanded == (d in expansions), 'Production expansion flags and catalogue differ')
        if expanded:
            require(_issue_url(issue['report_source']) == _issue_url(expansions[d]),
                    'Expansion must refer to the observed production issue')
        prior, _, actual, *_ = quantities[d]
        planned, _ = rounding._measure(issue['planned'], issue['plan_half'])
        results.append((np.log(float(planned)/float(prior)), np.log(float(actual)/float(prior)),
                        forecast < date.fromisoformat(d + '-01'), early, joint, expanded))
    keys = ('plan', 'steel', 'prior', 'early', 'joint', 'expanded')
    return {key: np.array(values, dtype=float if i < 2 else bool)
            for i, (key, values) in enumerate(zip(keys, zip(*results, strict=True), strict=True))}


def observed(base):
    """Return private length-22 arrays in #665 order from the delivery workspace.

    Production is monthly steel-survey tonnes. The plan bulletin contains
    the previous natural month's realized denominator. ``prior`` uses the
    printed date strictly before the month's first day. ``early`` and
    ``joint`` require conservative evidence before the tenth trading day.
    Unknown clock status is false, as is unverified production expansion.
    """
    study = Path(base).parent.resolve()
    book = read(rounding.signed.BOOK)
    require(DAYS == tuple(d for d in months(*book['months']) if d != book['exclude']) and len(DAYS) == 22,
            'Original #665 calendar and exclusion')
    clocks = timing.snapshot(study)
    audit = read(CLOCK)['timing']
    require(timing.aggregate(clocks) == audit, 'Published #567 clock counts')
    expansions = _expansion_sources()
    a, b = (rounding.signed.sources(study, edition) for edition in ('A', 'B'))
    require(a == b, 'Both original volume and market editions agree')
    result = _assemble(*a, clocks, expansions, DAYS)
    require(int(result['prior'].sum()) == 3 and int(result['expanded'].sum()) == len(expansions)
            and int(result['early'].sum()) == audit['conservative_vs_target_tenth']['target_announcement']['before']
            and int(result['joint'].sum()) == audit['complete_fit_before_target_tenth']['before'],
            'Registered disclosure and production expansion counts')
    return result
