"""#749. Necessary buyer inventory bounds without a national use or shipment join."""

import argparse
from collections import Counter
from fractions import Fraction
from math import isfinite
from pathlib import Path

from . import dispatch_transfer_evidence as transfer
from .dispatch_renew_release import canonical
from .record import ROOT, VERIFY, digest, fingerprints, months, read, require, rows, write_json


REG = ROOT / 'references/lc_evidence_dispatch_buyer_test_20261229.json'
PUBLIC = VERIFY / REG.name
LEGACY = ROOT / 'references/lc_evidence_dispatch_legacy_goods_20261229.json'
FILES = list(dict.fromkeys([*transfer.FILES, LEGACY, REG,
                            Path(__file__).with_name('dispatch_renew_release.py'), Path(__file__).resolve()]))
A = .99
FLOORS = {
    'no_advance': ('opening_old', 'closing_backlog'),
    'advance_allowed': ('opening_old', 'closing_backlog'),
    'nonzero_e': ('net_inflow_if_no_old', 'second_outflow_if_no_advance_and_clear'),
}


def registration():
    spec = read(REG)
    registered = read(transfer.REG)['reports']
    require(spec['id'] == 749 and spec['parents'] == [732, 738, 740, 742, 743]
            and spec['survival'] == A == read(LEGACY)['survival']
            and spec['radius_tonnes'] == [.5, 2.]
            and spec['reports'][1:] == registered
            and spec['reports'][0]['cover'] == '2025-04-26'
            and tuple(spec['conditions']) == tuple(FLOORS)
            and spec['focus'] == dict(start='2026-03', end='2026-04', edition='2026-05-23',
                                      plan_release='2026-03-01 21:58', opening_stock_release='2026-03-04 15:58'),
            'Registered buyer-only rules, stock vintages and cutoff')
    return spec


def signature():
    return canonical(fingerprints(FILES))


def cathode(page, item):
    """Decode only the buyer's historical stock row and verify its calendar."""
    header = [line for line in page.splitlines() if '单位' in line and '月' in line]
    require(len(header) == 1 and '国内碳酸锂供需平衡表' in ''.join(page.split()),
            'One registered balance table')
    line = header[0]
    if item['cover'] == '2025-04-26':
        header_text = ''.join(line.split()).split('单位')[-1]
        require(header_text.startswith('4月') and header_text.count('2025.1') == 1,
                'Registered early-edition calendar format')
        line = '单位2024年' + header_text.replace('2025.1', '2025年1月')
    dates = transfer.calendar(line, item['first'], item['last'], item['forecasts'])
    stock = transfer.prior.table_row(page, '正极库存', len(dates)+item['extra_stock'])
    return dict(zip(dates, stock[:len(dates)], strict=True))


def stocks(study, spec):
    """Independently read the PDFs and cross-check the three archived vintages."""
    from pypdf import PdfReader

    folder = study / 'Agent/公开数据补采_20261227/09_balance'
    extraction = rows(folder / 'vintages.csv', spec['archive_vintages_sha256'])
    archived = {(r['version'], r['date']): r for r in extraction}
    require(len(archived) == len(extraction), 'Unique archived issue and stock date')
    tables = {}
    for edition in spec['reports']:
        stamp = edition['cover']
        if 'code' in edition:
            source = read(transfer.prior.REG)['reports']['F309']
            require(edition['code'] == 'F309' and
                    all(edition[k] == source[k] for k in ('cover', 'page', 'sha256')),
                    'Latest report fingerprint and page')
            page = transfer.prior.report_pages(study, {'reports': {'F309': source}})['F309']
        else:
            pdf = folder / (stamp.replace('-', '')+'.pdf')
            require(digest(pdf) == edition['sha256'], 'Unmodified inventory report')
            with pdf.open('rb') as handle:
                book = PdfReader(handle)
                require(stamp.replace('-', '/') in book.pages[0].extract_text(), 'Report cover date')
                page = book.pages[edition['page']-1].extract_text()
        table = cathode(page, edition)
        if 'code' not in edition:
            for day, level in table.items():
                saved = archived[stamp, day]
                require(int(saved['正极库存']) == level and
                        saved['sha256'] == edition['sha256'] and saved['url'] == edition['url'],
                        'Cathode stock agrees with the signed independent extraction')
        tables[stamp] = table
    return tables


def bounds(stock, radius):
    """Joint display-box minima, scaled by the fixed opening upper endpoint.

    The quantities here need not be attained together. Each is a lower
    bound for that coordinate after permitting the other to adjust.
    """
    require(len(stock) == 3 and isfinite(radius) and radius >= 0.
            and all(isfinite(j) and j > radius for j in stock), 'Positive three-endpoint stock box')
    values = [Fraction(str(j)) for j in stock]
    width = Fraction(str(radius))
    survival = Fraction(str(A))
    low = [j-width for j in values]
    high = [j+width for j in values]
    denom = high[0]
    scale = 100 / denom

    def direction(i, j):
        return int(low[j] > high[i])-int(high[j] < low[i])

    # Minimizing opening old claims fixes J0 high and J2 low. With no
    # advance, the competing increasing and decreasing terms meet at J1=J2.
    # With advance allowed, the required amount does not rise with J1.
    end = low[2]
    middle = min(max(end, low[1]), high[1])
    late_c = max(0, middle-denom, end-denom+(1/survival-1)*(end-middle))
    change2 = end-high[1]
    either_c = max(0, end-denom+(1/survival-1)*max(change2, 0))

    # For end backlog, the lowest J0 and J1 and the highest J2 are optimal
    # for both timing rules. Existing stock reserve and advance caps stay out.
    first = low[0]-low[1]
    second = low[1]-high[2]
    late_k = max(0, second+survival*max(first, 0))
    either_k = max(0, second+survival*max(first, 0)+min(first, 0))
    net_min = end-denom
    second_max = high[2]-low[1]
    return dict(
        signs=[direction(0, 1), direction(1, 2), direction(0, 2)],
        no_advance=dict(opening_old=float(scale*late_c/survival), closing_backlog=float(scale*late_k)),
        advance_allowed=dict(opening_old=float(scale*either_c/survival), closing_backlog=float(scale*either_k)),
        nonzero_e=dict(net_inflow_if_no_old=float(scale*max(net_min, 0)),
                       second_outflow_if_no_advance_and_clear=float(scale*max(-second_max, 0))),
    )


def windows(table, radius):
    dates = tuple(table)
    require(len(dates) >= 3 and list(dates) == months(dates[0], dates[-1]), 'Consecutive same-edition levels')
    return {b: bounds([table[a], table[b], table[c]], radius)
            for a, b, c in zip(dates[:-2], dates[1:-1], dates[2:], strict=True)}


def latest_covered(by_edition):
    """Keep the latest whole-window result, never take one level by edition."""
    selected = {}
    for stamp, estimates in sorted(by_edition.items()):
        selected.update({day: (stamp, value) for day, value in estimates.items()})
    return dict(sorted(selected.items()))


def aggregate(sample):
    out = dict(n=len(sample), signs=[])
    for i in range(3):
        counts = Counter(z['signs'][i] for z in sample)
        out['signs'].append(dict(up=counts[1], flat_or_uncertain=counts[0], down=counts[-1]))
    for rule, fields in FLOORS.items():
        out[rule] = {}
        for key in fields:
            vals = [r[rule][key] for r in sample]
            out[rule][key] = dict(positive=sum(x > 0. for x in vals), maximum=max(vals))
    return out


def project(study):
    spec = registration()
    tables = stocks(study, spec)
    march = spec['focus']['start']
    edition = spec['focus']['edition']
    checked = read(transfer.prior.PUBLIC)['windows']
    experiments, details = [], []
    for radius in spec['radius_tonnes']:
        by_edition = {stamp: windows(table, radius) for stamp, table in tables.items()}
        combined = latest_covered(by_edition)
        require(all(combined[day][1]['signs'] == row['steps']+[row['monthly']]
                    for day, row in checked.items()), 'Repeat the four #738 inventory directions')
        focus = by_edition[edition][march]
        experiments.append(dict(
            radius_tonnes=radius,
            editions={stamp: aggregate(list(cal.values())) for stamp, cal in by_edition.items()},
            latest_whole_window=aggregate([result for _, result in combined.values()]),
            focus=focus,
        ))
        details.append(dict(radius_tonnes=radius, editions=by_edition,
                            selected={day: stamp for day, (stamp, _) in combined.items()}))
    result = dict(id=749, source=signature(), experiments=experiments)
    verify(result)
    return result, dict(id=749, source=result['source'], details=details)


def _numeric(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0.


def _check_aggregate(block, exhibits):
    require(set(block) == {'n', 'signs', *FLOORS} and block['n'] == exhibits
            and len(block['signs']) == 3, 'Complete comparable window coverage')
    for counts in block['signs']:
        require(set(counts) == {'up', 'flat_or_uncertain', 'down'} and
                all(type(v) is int and 0 <= v <= exhibits for v in counts.values())
                and sum(counts.values()) == exhibits, 'Stock direction counts')
    for rule, fields in FLOORS.items():
        require(set(block[rule]) == set(fields), 'Only registered buyer bounds')
        for item in block[rule].values():
            require(set(item) == {'positive', 'maximum'} and type(item['positive']) is int
                    and 0 <= item['positive'] <= exhibits and _numeric(item['maximum'])
                    and (item['positive'] == 0) == (item['maximum'] == 0.), 'Only aggregate positive counts and maxima')

    for key in ('opening_old', 'closing_backlog'):
        narrow, wide = (block[k][key] for k in ('no_advance', 'advance_allowed'))
        require(all(narrow[k] >= wide[k]-1.e-12 for k in narrow), 'Allowing advance weakly relaxes bounds')
    e = block['nonzero_e']
    require(e['net_inflow_if_no_old']['positive'] == block['signs'][2]['up']
            and e['second_outflow_if_no_advance_and_clear']['positive'] == block['signs'][1]['down'],
            'Signed buyer wedge conditions')


def verify(result):
    spec = registration()
    require(set(result) == {'id', 'source', 'experiments'} and result['id'] == 749
            and result['source'] == signature()
            and [r['radius_tonnes'] for r in result['experiments']] == spec['radius_tonnes'],
            'Registered signed aggregate')
    dates_by_edition = {r['cover']: months(r['first'], r['last'])[1:-1] for r in spec['reports']}
    union = set().union(*dates_by_edition.values())
    for r in result['experiments']:
        require(set(r) == {'radius_tonnes', 'editions', 'latest_whole_window', 'focus'} and
                set(r['editions']) == set(dates_by_edition), 'All complete historical vintages')
        for edition, dates in dates_by_edition.items():
            _check_aggregate(r['editions'][edition], len(dates))
        _check_aggregate(r['latest_whole_window'], len(union))
        focus = r['focus']
        require(set(focus) == {'signs', *FLOORS} and focus['signs'] == [1, -1, 1],
                'Previously registered spring example')
        for mode, fields in FLOORS.items():
            require(set(focus[mode]) == set(fields) and all(_numeric(x) for x in focus[mode].values()),
                    'Only rounded ratios for the example')
        late, either, e = (focus[k] for k in FLOORS)
        require(late['opening_old'] > either['opening_old'] > 0. and
                abs(A*either['opening_old']-e['net_inflow_if_no_old']) <= 1.e-12
                and abs(late['closing_backlog']-e['second_outflow_if_no_advance_and_clear']) <= 1.e-12
                and either['closing_backlog'] == 0., 'Sign-pattern implications for spring')
    tight, broad = result['experiments']
    for section in [*spec['reports'], None]:
        if section is None:
            a, b = (x['latest_whole_window'] for x in (tight, broad))
        else:
            a, b = (x['editions'][section['cover']] for x in (tight, broad))
        require(all(b[mode][field][k] <= a[mode][field][k]+1.e-12
                    for mode, fields in FLOORS.items() for field in fields for k in ('positive', 'maximum')),
                'Wider display tolerance only weakens necessary lower bounds')
    require(all(broad['focus'][mode][field] <= tight['focus'][mode][field]+1.e-12
                for mode, fields in FLOORS.items() for field in fields), 'Focus display interval nesting')
    return canonical(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(bool(args.study) == bool(args.out) and (not args.publish or args.study),
            'Paired private paths or portable check')
    if args.out:
        require(args.out.name == 'buyer749' and not args.out.resolve().is_relative_to(ROOT),
                'Keep the private receipt in the designated buyer749 directory')
        result, details = project(args.study)
        for filename, content in (('summary.json', result), ('details.json', details)):
            path = args.out / filename
            if not path.exists():
                write_json(path, content)
            require(read(path) == content, 'Stable private replay')
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC, result)
        if PUBLIC.exists():
            require(read(PUBLIC) == result, 'Identical portable result')
        print('Recomputed private evidence', verify(result))
    else:
        print('Portable aggregate checked', verify(read(PUBLIC)))
