"""#818. Two outright quotes at one trading session, including exact 30-day dates."""
from datetime import date
from math import isfinite, log
from pathlib import Path

from . import dispatch_tenor as tenor, live_curve as archive, live_curve_data as curve
from .record import ROOT, mapped, read, require, rows

FILES = list(dict.fromkeys([*tenor.FILES, tenor.PUBLIC, *archive.FILES, curve.OUT,
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_v2_legs.py']))
canonical = tenor.delivery.canonical


def _expiry(month, offset):
    """Independent calendar-month rollover and contract code."""
    y, m = map(int, month.split('-'))
    year, month0 = divmod(y*12+m-1+offset, 12)
    return f'{year:04d}-{month0+1:02d}', f'LC{year%100:02d}{month0+1:02d}'


def _pair(month, strip, check, calendar, raw):
    """Check the actual legs before computing any spread. No synthetic far leg."""
    def tenth(key):
        block = calendar.get(key, [])
        require(len(block) >= 10 and block == sorted(set(block))
                and all(d[:7] == key for d in block), 'Ordered trading dates in one month')
        return block[9]

    issue = tenth(month)
    require((strip['month'], strip['rank'], strip['day']) == (month, '10', issue),
            'Same tenth-session quote')
    spot = float(strip['spot'])
    require(isfinite(spot) and spot > 0. and check['active'] and check['settle_range'],
            'Positive spot and both active contracts')
    terms, legs = [], []
    for k in (1, 2):
        delivery, code = _expiry(month, k)
        expiry = tenth(delivery)
        term = (date.fromisoformat(expiry)-date.fromisoformat(issue)).days
        require(curve.name(month, k) == strip['code'+str(k)] == code
                and code in raw and issue in raw[code], 'Original delivery and observation date')
        bar = curve.quote(raw, issue, code)
        require(bar['vol'] > 0 and bar['interest'] > 0 and bar['in_range'] == 1
                and all(str(v) == strip[key+str(k)] for key,v in bar.items()),
                'Signed complete close, settlement, volume and open interest')
        legs.append(dict(expiry=expiry, **bar))
        terms.append(term)
    left, right = terms
    require(terms == check['terms'] and 0 < left < right and right > 30,
            'Same remaining calendar days on both legs')
    bracket = left <= 30 <= right
    result = dict(bracket=bracket)
    for quote in ('close', 'settle'):
        near, far = (b[quote] for b in legs)
        # The #809 interpolation discards the far quote on exact dates
        # and in the spot-bridge group. Always take it from the bar above.
        spread = log(far/near)
        front, back = log(near/spot), log(far/spot)
        tenor.delivery.close(spread, back-front, tenor.TOL)
        if left == 30:
            target = lower = upper = front
        elif bracket:
            target = front + (30-left)*spread/(right-left)
            lower, upper = sorted((front, back))
        else:
            target = 30*front/left
            lower, upper = sorted((0., front))
        ref = check[quote]
        require(ref is not None and ref['exact'] == (left == 30)
                and ref['group'] == ('true_bracket' if bracket else 'spot_bridge'),
                'Original #809 maturity classification')
        for key, value in dict(near=front, target=target, low=lower, high=upper).items():
            tenor.delivery.close(value, ref[key], tenor.TOL)
        result[quote] = spread
    return result, dict(month=month, day=issue, terms=terms, legs=legs)


def load(study, lab, edition):
    """Read signed inputs only. Return monthly log far/near and portable fingerprints."""
    require(edition in ('A', 'B'), 'One matching input edition')
    study, lab = Path(study).resolve(), Path(lab).resolve()
    receipt = read(tenor.PUBLIC)
    tenor.verify(receipt)
    original = archive.validate(read(curve.OUT))
    d, table, anchors = tenor.inputs(study, lab, edition)
    saved = read(lab/'tenor809'/(edition+'.json'))
    require(saved == dict(report=receipt, inputs=anchors, rows_signature=canonical(table))
            and tuple(d['dates']) == tenor.DAYS and len(table) == len(tenor.DAYS) == 22,
            'Original #809 signed tenor rows and date order')
    sha = original['local_sha256']['strip.csv']
    tape = rows(study/'实据校核_20261225'/('曲线'+edition)/'strip.csv', sha)
    strip = mapped([r for r in tape if r['rank'] == '10'], 'month')
    days, _, raw, shared = curve.src.market(study/'真实校准_20261225')
    require(shared == original['known_shared'] and len(tape) == 310
            and set(tenor.DAYS) <= strip.keys() and len(strip) == 31,
            'Full #361 signed strip and repeated market records')
    calendar = {}
    for day in days:
        calendar.setdefault(day[:7], []).append(day)
    mapping, records = {}, []
    for month, check in zip(tenor.DAYS, table, strict=True):
        mapping[month], row = _pair(month, strip[month], check, calendar, raw)
        records.append(row)
    bracket = sum(item['bracket'] for item in mapping.values())
    exact = sum(row['terms'][0] == 30 for row in records)
    for quote in tenor.QUOTES:
        group = receipt['result'][quote]['true_bracket']
        require(bracket == group['n'] == 12 and exact == group['exact'] == 1,
                'All original bracket and exact months')
    proof = dict(strip361=sha, tenor809=canonical(saved), paired=canonical(records))
    return mapping, proof
