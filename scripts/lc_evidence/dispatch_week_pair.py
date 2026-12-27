"""Weekly direction checks for Mysteel Wednesday and SMM Thursday inventory labels.

These are survey labels, not verified observation times or publication cutoffs.
Mysteel trade includes custody. SMM estimates ownership. The downstream proxy
combines two SMM components within each issue. Only signs cross surveys.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
import json
from pathlib import Path

from . import supplement_20261227 as supplement
from .record import ROOT, finish, fingerprints, private_directory, require


DEST = ROOT / 'local/dispatch_20261227/week_pair'
FILES = [Path(__file__).resolve(), Path(supplement.__file__).resolve(),
         supplement.INDEX, supplement.RECEIPT]
DAY, WEEK = timedelta(days=1), timedelta(weeks=1)
SHIFTS = {'prior': -1, 'same': 0, 'following': 1}
FIELDS = ('total', 'upstream', 'trade', 'downstream')
STEEL = ('总库存', '锂盐厂库存', '贸易商库存', '材料厂及终端库存')
SMM = tuple('lc_smm_ownership_' + k for k in (*FIELDS[:3], 'cathode', 'cells_other'))
BACK = 'secondary_retrospective'


def levels(rows, series):
    """Check additivity before combining SMM cathode and cells/other."""
    require(series in ('mysteel', 'smm') and rows, 'Two nonempty weekly sources')
    smm = series == 'smm'
    keys = SMM if smm else STEEL
    values, flags = defaultdict(dict), {}
    for row in rows:
        day = date.fromisoformat(row['date'])
        key = row['metric']
        require(day.weekday() == (3 if smm else 2) and row['unit'] == ('t' if smm else '吨'),
                'Fixed weekday labels and native units')
        tag = row['quality'] if smm else row['status']
        choices = ('secondary_report', BACK) if smm else ('existing', 'new')
        require(tag in choices and flags.setdefault(day, tag) == tag, 'Consistent issue status')
        require(key in keys and key not in values[day], 'Known component once per label')
        value = Decimal(row['value'])
        require(value.is_finite() and value > 0, 'Positive finite stocks')
        values[day][key] = value
    result = {}
    for day, group in values.items():
        require(set(group) == set(keys), 'Complete issue')
        total, upstream, trade, *rest = [group[k] for k in keys]
        require(total == upstream + trade + sum(rest), 'Components sum to the published total')
        result[day] = dict(zip(FIELDS, (total, upstream, trade, sum(rest)), strict=True))
    return result, {d for d in flags if flags[d] == BACK}


def directions(values, day):
    old, new = values[day-WEEK], values[day]
    return {k: int(new[k] > old[k])-int(new[k] < old[k]) for k in FIELDS}


def compare(left, right):
    if left == 0 or right == 0:
        return 'flat'
    return 'same' if left == right else 'opposite'


def summarize(pairs):
    counts = Counter(compare(a, b) for a, b in pairs)
    return {label: counts[label] for label in ('same', 'opposite', 'flat')}


def windows(steel, smm, back, keep):
    # No searching for the nearest observation. Wednesday d and Thursday d+1
    # must both be present. Removing an issue invalidates both adjacent changes.
    days = {d for d in steel if d+DAY in smm and (keep or d+DAY not in back)}
    adjacent = {d for d in days if d-WEEK in days}
    common = sorted(d for d in adjacent if d-WEEK in adjacent and d+WEEK in adjacent)
    wed = {d: directions(steel, d) for d in adjacent}
    thu = {d: directions(smm, d+DAY) for d in adjacent}
    # Only the middle of three consecutive paired changes enters any timing
    # contrast. The broader same-week census is reported separately.
    broad = {k: summarize((wed[d][k], thu[d][k]) for d in adjacent) for k in FIELDS}
    matched = {}
    for name, shift in SHIFTS.items():
        matched[name] = {k: summarize((wed[d][k], thu[d+shift*WEEK][k]) for d in common)
                         for k in FIELDS}
    detail = [dict(keep_retrospective=int(keep), wednesday=d.isoformat(),
                   thursday=(d+DAY+shift*WEEK).isoformat(), field=k, alignment=name,
                   steel=wed[d][k], smm=thu[d+shift*WEEK][k])
              for d in common for name, shift in SHIFTS.items() for k in FIELDS]
    return dict(levels=len(days), adjacent=len(adjacent), common=len(common),
                same_week_all=broad, matched=matched), detail


def analyze(steel_rows, smm_rows):
    steel, _ = levels(steel_rows, 'mysteel')
    smm, back = levels(smm_rows, 'smm')
    result, detail = {}, []
    for label, keep in (('exclude', False), ('include', True)):
        result[label], pairs = windows(steel, smm, back, keep)
        detail.extend(pairs)
    return result, detail


def run(archive, dest=DEST):
    receipt = supplement.verify()
    require(supplement.project(archive)[1] == receipt, 'Local supplement and signed public index')
    payload, hashes = {}, {}
    for series in ('mysteel', 'smm'):
        key, = supplement.INPUTS[series]
        path = archive / key
        payload[series] = supplement.read(path)
        hashes[key] = supplement.sha(path)
        require(hashes[key] == receipt['input_sha256_lf'][key], 'Signed weekly extract')
    public, detail = analyze(payload['mysteel'], payload['smm'])
    require(all(entry['common'] > 0 for entry in public.values()), 'Nonempty paired windows')
    audit = dict(summary=public, input_sha256_lf=hashes, sha256_lf=fingerprints(FILES))
    require(dest.resolve().is_relative_to(ROOT/'local'), 'Ignored output only')
    finish(private_directory(dest), audit, {'paired_signs.csv': detail})
    return public


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--dest', type=Path, default=DEST)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.dest), indent=2))
