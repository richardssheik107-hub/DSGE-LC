"""#720. Independently screen contract liquidity and information order for early openings."""
import argparse
import math
from pathlib import Path

from . import joint_window as joint, live_curve_data as curve
from .dispatch_renew_release import canonical
from .record import ROOT, digest, fingerprints, mapped, months, read, require, rows, write_json

REG = ROOT/'references/lc_evidence_dispatch_early_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_early_20261228.json'
SOURCE = ROOT/'references/lc_phase1_gfex_extra_20261216.json'
DATES = months('2024-03', '2024-07')
FILES = list(dict.fromkeys([*curve.FILES, SOURCE, REG, Path(joint.__file__).resolve(),
                           Path(__file__).resolve(), joint.CAT/'coverage.csv', joint.CAT/'summary.json']))


def contracts(study):
    directory = study/'第一阶段_产业依据与方程检验/研究复核/补采_期货'
    bars = {}
    for f in read(SOURCE)['files']:
        if f['name'].startswith('sina_lc'):
            path = directory/f['name']
            require(digest(path) == f['sha256'], 'Original daily price hashes')
            bars[f['name'][5:-4].upper()] = joint.bars(path.read_text('utf8'))
    require(len(bars) == 33, 'Full archived contract panel')
    return bars


def active(raw, days, key, row):
    q = joint.quote(key, days, raw)
    require(q['day'] == row['day'] and q['contract'] == row['contract'] == curve.name(key, 1),
            'Month-specific tenth day and next delivery')
    detail = curve.quote(raw, row['day'], row['contract'])
    require(all(detail[name] == float(row[name]) for name in ('close', 'settle')), 'Quotes in both files')
    return detail['vol'] > 0 and detail['interest'] > 0


def ordered(previous, plan, current, realized, notices):
    return max([previous] + [n[:10] for n in notices]) < plan[:10] < current < realized[:10]


def screen(study, folder):
    raw = contracts(study)
    days = set().union(*(set(b) for b in raw.values()))
    files = read(folder/'hashes.json')
    for key in ('core.csv', 'targets.csv', 'steel_plan.csv', 'coverage.csv', 'summary.json'):
        require(digest(folder/key) == files[key], 'Frozen local observation package')
    data, targets, plans = [mapped(rows(folder/k), 'month') for k in ('core.csv', 'targets.csv', 'steel_plan.csv')]
    require([d for d in targets if targets[d]['group']=='candidate'] == DATES and
            len(targets)==27 and len(data)==30 and len(plans)==35, 'Original candidate roster')
    result = []
    for d in DATES:
        r = targets[d]
        start, prior = curve.src.shift(d, -2), curve.src.shift(d, -1)
        require((r['opening_month'], r['root']) == (start, prior), 'One prior month')
        old, new = data[prior], data[d]
        first, next_plan = plans[prior], plans[d]
        require(first['plan_time'] == plans[start]['release'] == r['q_release'] and
                next_plan['plan_time'] == first['release'] == r['deadline'] and new['day']==r['price_day']
                and first['plan_url']==plans[start]['url'] and next_plan['plan_url']==first['url'],
                'Plan release chain')
        joint.check(float(data[start]['mysteel'])/float(first['prior']), float(r['opening']), 'Initial stock cover')
        joint.check(math.log(float(next_plan['plan'])/float(next_plan['prior'])), float(r['plan_log']), 'Plan signal')
        joint.check(math.log(float(old['close'])/float(old['spot'])), float(old['basis']), 'Earlier price signal')
        require(float(first['plan'])/float(first['prior']) > 0, 'Positive original schedule')
        notices = [data[start]['conservative_day'], first['plan_time']]
        result.append(dict(month=d, earlier=active(raw, days, prior, old), current=active(raw, days, d, new),
                           timing=ordered(old['day'], r['deadline'], new['day'], next_plan['release'], notices)))
    return result


def verify(data):
    require(read(REG)['id']==data['id']==720 and read(REG)['months']==DATES and
            data['source']==canonical(fingerprints(FILES)) and
            [r['month'] for r in data['checks']]==DATES and
            all(set(r)=={'month','earlier','current','timing'} and
                all(type(r[k]) is bool for k in ('earlier','current','timing')) for r in data['checks']),
            'Five signed date and contract checks including failures')
    return canonical(data)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path)
    cli.add_argument('--inputs',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(bool(args.study)==bool(args.inputs) and (args.study or not args.publish), 'Two private roots')
    if args.study:
        a,b = [screen(args.study,args.inputs/('verified'+i)) for i in 'AB']
        require(a==b, 'Both editions')
        body = dict(id=720,source=canonical(fingerprints(FILES)), checks=a)
        verify(body)
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC,body)
        require(read(PUBLIC)==body, 'Exact reviewed result')
    print(verify(read(PUBLIC)))
