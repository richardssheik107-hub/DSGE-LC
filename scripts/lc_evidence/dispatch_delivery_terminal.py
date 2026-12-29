"""#739. Keep separate the #607 quote and spot clocks and the #116 delivery benchmark."""
from argparse import ArgumentParser
from collections import defaultdict
from math import isclose, isfinite, log
from pathlib import Path
from . import contract_target as contract, dispatch_forecast_inputs as forecast
from . import dispatch_receipts as receipts, live_curve_data as curve, record
from .dispatch_renew_release import canonical


source = curve.src
REG = record.ROOT/'references/lc_evidence_dispatch_delivery_terminal_20261229.json'
PUBLIC = record.VERIFY/REG.name
FILES = list(dict.fromkeys([*contract.FILES, contract.OUT, *curve.FILES, forecast.opening.REG,
                          Path(forecast.__file__).resolve(), Path(receipts.__file__).resolve(),
                          Path(__file__).with_name('dispatch_renew_release.py'), REG, Path(__file__).resolve()]))


def close(a, b, tolerance=1.e-9):
    if not isclose(float(a), float(b), rel_tol=0., abs_tol=tolerance):
        raise ValueError('Dated signed values disagree')


def inputs(study, edition):
    spot, _, frozen, supplemental_sha = forecast._market_rows(study, edition)
    folder = study / '真实校准_20261225'
    original = source.source(folder / ('市场'+edition), 'emp_market', 'monthly.csv', 'month')
    for month in forecast.DAYS:
        t, old = spot[month], original[month]
        record.require((t['day'], t['contract'], t['source_p']) == (old['day'], old['contract'], 'book')
                       and t['day'] == frozen[month]['price_day'], 'Same #607 market convention')
        for key in ('spot', 'close', 'settle', 'cpi', 'dp', 'basis'):
            close(t[key], old[key])
    days, _, raw, repeated = source.market(folder)
    calendar = {m: [d for d in days if d[:7] == m] for m in {d[:7] for d in days}}
    directory = study / '夜间推进_20261223' / ('合约终值_B' if edition == 'A' else '合约终值_C')
    audit = record.read(directory / 'audit.json')
    old_public = record.read(contract.OUT)
    record.require(audit == old_public and audit['coverage']['official'] == 0,
                   'Exact published #116 audit and source boundary')
    contract.validate(old_public)
    settled = record.mapped(record.rows(directory / 'contracts.csv', audit['local_sha256']['contracts.csv']),
                            'contract')
    history = defaultdict(list)
    for row in record.rows(directory / 'delivery_days.csv', audit['local_sha256']['delivery_days.csv']):
        history[row['contract']].append(row)
    record.require(len(settled) == len(history) == 20 and all(len(g) == 10 for g in history.values()),
                   'All signed #116 benchmark sessions')
    provenance = dict(
        source_contract_target=record.digest(contract.OUT),
        signed_archive={**audit['local_sha256'], 'audit.json': record.digest(directory / 'audit.json')},
        supplemental=supplemental_sha,
        emp_market=record.digest(source.CERT['emp_market']),
        emp_validation=record.digest(source.ev.OUT),
        repeated_daily_bars=repeated,
    )
    return spot, calendar, raw, settled, history, provenance


def num(row, key):
    return float(row[key]) if row is not None and row.get(key) not in ('', None) else None


def sessions(code, schedule, raw, old, signed):
    rows = []
    archived = raw[code]
    record.require(max(archived) <= schedule[9], 'No same-contract bar after inferred last trading date')
    for rank, day in enumerate(schedule[:10], 1):
        bar, verified = archived.get(day), old.get(day)
        item = curve.quote(raw, day, code)
        volume = num(item, 'vol')
        if verified is not None:
            v = num(verified, 'volume')
            if volume is None:
                close(v, 0.)
                volume = 0.
            else:
                close(volume, v)
            if v > 0.:
                close(item['close'], verified['close'])
                close(item['settle'], verified['raw'])
        hi, lo = num(bar, 'h'), num(bar, 'l')
        status = ('positive_volume' if volume else
                  'verified_zero' if verified is not None else
                  'reported_zero' if bar is not None else 'archive_gap')
        rows.append(dict(contract=code, day=day, session=rank, is_E=rank==10, daily_status=status,
                         lots=volume, low=lo, high=hi, close=num(item,'close') if volume else None,
                         raw_settle=num(item,'settle') if volume else None,
                         open_interest=num(item,'interest'), signed_turnover=num(verified,'turnover')))
    protected = all(r['lots'] is not None for r in rows)
    active = [r for r in rows if r['lots']]
    record.require(active, 'At least one archived trade day for each scoped contract')
    declared_volume = sum(r['lots'] for r in active)
    lowest = sum(r['low']*r['lots'] for r in active)/declared_volume
    highest = sum(r['high']*r['lots'] for r in active)/declared_volume
    reconstructed = None
    if signed is not None:
        record.require(protected and list(old) == schedule[:10], 'Same signed delivery-month trade calendar')
        close(declared_volume, signed['volume'])
        reconstructed = contract.terminal([r['signed_turnover'] for r in rows], [r['lots'] for r in rows])
        close(reconstructed, signed['vwap'])
        record.require(lowest <= reconstructed <= highest, 'Trade-range bound contains the #116 VWAP')
    return rows, dict(
        terminal_source='116_reconstructed' if signed else 'daily_range_only' if protected else 'incomplete_daily_range',
        delivery_vwap_116=reconstructed, all_ten_volumes_verified=protected,
        number_missing_sessions=sum(r['daily_status']=='archive_gap' for r in rows),
        last_trade_in_archive=max(r['day'] for r in rows if r['lots']),
        expiry_close=rows[-1]['close'], expiry_raw_settle=rows[-1]['raw_settle'],
        expiry_lots=rows[-1]['lots'], expiry_open_interest=rows[-1]['open_interest'],
        expiry_status=rows[-1]['daily_status'],
        conditional_vwap_low=lowest if protected else None, conditional_vwap_high=highest if protected else None,
        signed_official_delivery=None,
    )


def crosswalk(spot, calendar, raw, old_116, old_sessions):
    targets = set(forecast.DAYS)
    issues = sorted(targets | {source.shift(t,-1) for t in targets})
    panel, bars = [], []
    for t in issues:
        term = source.shift(t, 1)
        c = curve.name(t, 1)
        issue = spot[t]
        following = spot.get(term)
        schedule = calendar[term]
        e, l = schedule[9], schedule[12]
        issue_quote = curve.quote(raw, issue['day'], c)
        record.require(issue['contract'] == c == curve.name(term, 0)
                       and issue['day'] == calendar[t][9] < e < l
                       and issue_quote['vol'] > 0 and issue_quote['interest'] > 0, 'Dated active same-contract quote')
        for key in ('close','settle'):
            close(issue_quote[key], issue[key])
        p0, p1 = num(issue, 'spot'), num(following, 'spot')
        f0 = num(issue, 'close')
        future1 = None if following is None else following['contract']
        if following:
            record.require(following['day'] == e and following['source_p'] == issue['source_p'] == 'book'
                           and future1 == curve.name(term, 1) and future1 != c,
                           'Successor price is same-source spot; successor basis is a different contract')
            close(log(p1/p0)-log(num(following,'cpi')/num(issue,'cpi')), following['dp'], 1.e-10)
        old = old_116.get(c)
        if old:
            record.require((old['start'],old['expiry'],old['delivery']) == (issue['day'],e,l),
                           '#116 and #607 share quote, expiry and scheduled delivery landmarks')
            for new_key, old_key in (('close','close10'),('settle','settle10'),('spot','spot10')):
                close(issue[new_key],old[old_key])
            if p1 is not None:
                close(p1,old['expiry_spot'])
        tape, info = sessions(c, schedule, raw, {r['date']:r for r in old_sessions.get(c, [])}, old)
        bars.extend(tape)
        full = info['delivery_vwap_116']
        weighted = num(old, 'weighted_spot')
        if full is not None and p1 is not None:
            close((full-f0)-(p1-f0), full-p1)
            close((full-weighted)+(weighted-p1), full-p1)
        panel.append(dict(
            issue_month=t, issue_day=issue['day'], issue_scored_607=t in targets,
            terminal_month=term, terminal_scored_607=term in targets, linked_scored_607=t in targets and term in targets,
            same_contract=c, F_close=f0, F_same_day_settle=num(issue,'settle'), F_same_day_settle_in_range=issue_quote['in_range'],
            issue_spot=p0, issue_basis=log(f0/p0), expiry_session_10=e, scheduled_delivery_session_13=l,
            next_spot_same_source=p1, next_month_quoted_contract=curve.name(term, 1),
            next_month_basis_close_other_contract=num(following,'close'),
            expiry_spot_116=num(old,'expiry_spot'), delivery_day_spot_116=num(old,'delivery_spot'),
            volume_weighted_spot_116=weighted, expiry_same_contract_day_vwap_116=num(old,'last_day_vwap'),
            first_five_volume_share_116=num(old,'first5'), expiry_volume_share_116=num(old,'last_weight'),
            realized_spot_less_F=None if p1 is None else p1-f0,
            reconstructed_delivery_less_F=None if full is None else full-f0,
            reconstructed_delivery_less_spot=None if full is None or p1 is None else full-p1,
            **info,
        ))
    return panel, bars


def average(values):
    return sum(values)/len(values)


def compact(panel):
    n = len(panel)
    shared = [r for r in panel if r['reconstructed_delivery_less_spot'] is not None]
    out = dict(
        rows=n, same_source_spot=sum(r['next_spot_same_source'] is not None for r in panel),
        reconstructed=sum(r['delivery_vwap_116'] is not None for r in panel),
        raw_expiry=sum(r['expiry_raw_settle'] is not None for r in panel),
        range_only=sum(r['terminal_source']=='daily_range_only' for r in panel),
        incomplete_daily_range=sum(r['terminal_source']=='incomplete_daily_range' for r in panel),
        official=sum(r['signed_official_delivery'] is not None for r in panel),
        shared_n=len(shared),
    )
    if shared:
        gap = [r['reconstructed_delivery_less_spot'] for r in shared]
        out.update(
            delivery_minus_spot_mean=average(gap), delivery_minus_spot_mae=average([abs(d) for d in gap]),
            delivery_above_spot=sum(d>0 for d in gap), delivery_below_spot=sum(d<0 for d in gap),
            spot_vs_close_mae=average([abs(r['realized_spot_less_F']) for r in shared]),
            delivery_vs_close_mae=average([abs(r['reconstructed_delivery_less_F']) for r in shared]),
            spot_vs_settle_mae=average([abs(r['next_spot_same_source']-r['F_same_day_settle']) for r in shared]),
            delivery_vs_settle_mae=average([abs(r['delivery_vwap_116']-r['F_same_day_settle']) for r in shared]),
        )
    return out


def run(study, edition, dest):
    spot, calendar, raw, settled, history, provenance = inputs(study, edition)
    panel, periods = crosswalk(spot, calendar, raw, settled, history)
    subsets = dict(crosswalk=panel, issue_607=[r for r in panel if r['issue_scored_607']],
                   target_607=[r for r in panel if r['terminal_scored_607']],
                   linked_607=[r for r in panel if r['linked_scored_607']],
                   after_116=[r for r in panel if r['terminal_month']>'2025-09'])
    record.require([len(s) for s in subsets.values()] == [24,22,22,20,10],
                   'Original 22 targets and 20 natural adjacent pairs')
    report = dict(id=739, source=provenance, rows={key:compact(s) for key,s in subsets.items()},
                  missing_after_116=[dict(contract=r['same_contract'], expiry=r['expiry_session_10'],
                                         missing_sessions=r['number_missing_sessions'],
                                         expiry_status=r['expiry_status'])
                                     for r in subsets['after_116'] if r['number_missing_sessions']],
                  scope='No official delivery or receipts. Conditional ranges use complete recorded volumes and highs/lows.')
    record.finish(record.private_directory(dest), report, {'crosswalk.csv':panel, 'delivery_sessions.csv':periods})
    return report, _range_summary(subsets['after_116'])


def _range_summary(panel):
    selected = [r for r in panel if r['terminal_source'] == 'daily_range_only']
    widths = [r['conditional_vwap_high']-r['conditional_vwap_low'] for r in selected]

    def relative_to(field):
        directions = dict(above=0, below=0, crosses=0, unknown=0)
        for row in selected:
            point = row[field]
            side = ('unknown' if point is None else
                    'above' if point < row['conditional_vwap_low'] else
                    'below' if point > row['conditional_vwap_high'] else 'crosses')
            directions[side] += 1
        return directions

    missing = [r for r in panel if r['terminal_source'] == 'incomplete_daily_range']
    return dict(
        ranges=len(selected), width=[min(widths), max(widths)] if widths else None,
        against_issue_close=relative_to('F_close'), against_expiry_spot=relative_to('next_spot_same_source'),
        raw_inside=sum(r['expiry_raw_settle'] is not None
                       and r['conditional_vwap_low'] <= r['expiry_raw_settle'] <= r['conditional_vwap_high']
                       for r in selected),
        incomplete_days=sum(r['number_missing_sessions'] for r in missing),
        incomplete_expiry=sum(r['expiry_status'] == 'archive_gap' for r in missing),
    )


def _sources():
    return dict(
        contract_target=record.digest(contract.OUT, True),
        joint_manifest=record.read(forecast.opening.REG)['joint_hashes_sha256'],
        emp_market=record.digest(source.CERT['emp_market'], True),
        emp_validation=record.digest(source.ev.OUT, True),
    )


def verify(body):
    """Verify only the public aggregate shape, signed inputs and fiscal distinctions."""
    plan = record.read(REG)
    roster = plan['roster']
    record.require(set(body) == {'id', 'source', 'sha256_lf', 'summary', 'post_116_ranges', 'private_output_sha256'}
                   and type(body['id']) is int and body['id'] == plan['id'] == 739
                   and plan['source'] == [116, 607, 608, 733]
                   and plan['issue_session'] == plan['expiry_session'] == 10
                   and plan['scheduled_delivery_session'] == 13
                   and plan['locked_607'] == ['2024-08', '2026-06', '2025-04']
                   and list(forecast.DAYS) == [d for d in record.months(*plan['locked_607'][:2])
                                               if d != plan['locked_607'][2]]
                   and body['source'] == _sources() and body['sha256_lf'] == record.fingerprints(FILES),
                   'Registered clocks, roster and public source checks')
    hashes = body['private_output_sha256']
    record.require(set(hashes) == {'crosswalk.csv', 'delivery_sessions.csv'}
                   and all(receipts._hash(h) for h in hashes.values()), 'Only private derived file hashes')
    counts = {'rows','same_source_spot','reconstructed','raw_expiry','range_only','incomplete_daily_range',
              'official','shared_n'}
    statistics = {'delivery_minus_spot_mean','delivery_minus_spot_mae','delivery_above_spot','delivery_below_spot',
                  'spot_vs_close_mae','delivery_vs_close_mae','spot_vs_settle_mae','delivery_vs_settle_mae'}
    groups = body['summary']
    record.require(set(roster) == set(groups) == {'crosswalk','issue_607','target_607','linked_607','after_116'},
                   'All retrospective comparison populations')
    for name, row in groups.items():
        n, shared = row['rows'], row['shared_n']
        record.require(n == roster[name] and set(row) == (counts | statistics if shared else counts)
                       and all(type(row[k]) is int and 0 <= row[k] <= n for k in counts)
                       and shared == row['reconstructed'] <= row['same_source_spot']
                       and row['official'] == 0
                       and n == row['reconstructed']+row['range_only']+row['incomplete_daily_range'],
                       'Report observed, reconstructed and unavailable endpoints separately')
        if shared:
            record.require(all(type(row[k]) is int and 0 <= row[k] <= shared for k in (
                           'delivery_above_spot','delivery_below_spot'))
                           and row['delivery_above_spot']+row['delivery_below_spot'] <= shared
                           and all(receipts._number(row[k]) for k in statistics-{
                               'delivery_minus_spot_mean','delivery_above_spot','delivery_below_spot'})
                           and type(row['delivery_minus_spot_mean']) in (float, int)
                           and isfinite(row['delivery_minus_spot_mean'])
                           and abs(row['delivery_minus_spot_mean']) <= row['delivery_minus_spot_mae']+1.e-9,
                           'Paired absolute error and direction summaries')
    post = body['post_116_ranges']
    later = groups['after_116']
    record.require(set(post) == {'ranges','width','against_issue_close','against_expiry_spot','raw_inside',
                                'incomplete_days','incomplete_expiry'}
                   and all(type(post[k]) is int for k in ('ranges','raw_inside','incomplete_days','incomplete_expiry'))
                   and post['ranges'] == later['range_only'] and later['reconstructed'] == 0
                   and 0 <= post['raw_inside'] <= post['ranges']
                   and later['incomplete_daily_range'] <= post['incomplete_days'] <= 10*later['incomplete_daily_range']
                   and 0 <= post['incomplete_expiry'] <= later['incomplete_daily_range'],
                   'Coverage of conditional OHLCV ranges and missing sessions')
    width = post['width']
    record.require(width is None if post['ranges'] == 0 else
                   type(width) is list and len(width) == 2
                   and all(receipts._number(v) for v in width) and width[0] <= width[1],
                   'Sorted aggregate width bounds')
    for key in ('against_issue_close','against_expiry_spot'):
        side = post[key]
        record.require(set(side) == {'above','below','crosses','unknown'}
                       and all(type(v) is int and v >= 0 for v in side.values())
                       and sum(side.values()) == post['ranges'], 'All complete conditional ranges classified')
    record.require(post['against_issue_close']['unknown'] == 0
                   and post['against_expiry_spot']['unknown'] <= later['rows']-later['same_source_spot'],
                   'Issue close and successor spot have separate coverage')
    return canonical(body)


def project(study, out):
    """Read signed editions independently and write only private tables under the study."""
    study, out = study.resolve(), out.resolve()
    record.require(study.is_dir() and not study.is_relative_to(record.ROOT)
                   and out != study and out.is_relative_to(study), 'Authorized study and separate private output')
    stamp = record.fingerprints(FILES)
    root = record.private_directory(out)
    outputs = [run(study, ed, root/ed) for ed in ('A', 'B')]
    reports, ranges = zip(*outputs, strict=True)
    record.require(reports[0] == reports[1] and ranges[0] == ranges[1]
                   and all(record.digest(root/'A'/name) == record.digest(root/'B'/name)
                           for name in ('crosswalk.csv','delivery_sessions.csv','audit.json')),
                   'Both private editions, summaries and all output file bytes agree')
    body = dict(id=739, source=_sources(), sha256_lf=stamp, summary=reports[0]['rows'],
                post_116_ranges=ranges[0], private_output_sha256=reports[0]['local_sha256'])
    verify(body)
    return body


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--study', type=Path)
    cli.add_argument('--out', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    record.require(bool(args.study) == bool(args.out) and (args.study or not args.publish),
                   'Private A/B reproduction required for publication')
    if args.study is None:
        print('Portable checks', verify(record.read(PUBLIC)))
    else:
        body = project(args.study, args.out)
        if args.publish and not PUBLIC.exists():
            record.write_json(PUBLIC, body)
        if PUBLIC.exists():
            record.require(record.read(PUBLIC) == body, 'Same public aggregate')
        print('Private A/B checks', verify(body))
