"""#570. Source timing, joint previous support, and the updated-plan comparison."""
import argparse
from pathlib import Path
import json

from . import delivery_news_announced as price, delivery_update_support as hull
from .record import ROOT, fingerprints, check_hashes, require, read

PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_news_announced_20261226.json'
FILES = list(dict.fromkeys([*price.FILES,*hull.files(price.prior.report),Path(__file__).resolve()]))
RULES = tuple(price.report.src.old.h.r.keys())


def portable(item):
    check_hashes(item,FILES)
    require(set(item)=={'id','timing','groups','sha256_lf'} and item['id']==570 and
            set(item['groups'])=={f'i{i}_{m}' for i,m in RULES},'Original announcement comparisons')
    price.validate_counts(item['timing'])
    price.validate_counts(item['groups'])
    times = item['timing']['complete_fit_before_target_tenth']
    require(set(times)=={'before','at_or_after','label_only'} and
            sum(times.values())==item['timing']['months']==22,'One conservative status per month')
    for row in item['groups'].values():
        require(set(row)=={'parent','comparison'},'Only whole-window support and comparison')
        for style in ('point','plan_display'):
            for method in ('log','levels'):
                values = row['parent'][style][method]
                require(set(values)=={'plan','premium','joint'} and all(
                    set(v)=={'inside','outside','uncertain'} and sum(v.values())==22 for v in values.values())
                    and values['joint']['inside']<=min(values[k]['inside']+values[k]['uncertain']
                                                       for k in ('plan','premium')),'Joint support count')
        m = row['comparison']
        require(m['common_months']==22 and not m['incomplete_common_window']
                and set(m['scopes'])==set(price.MARKET.SCOPES),'No exclusions')
        for table in m['scopes'].values():
            for k,n in (('all_targets',22),('before_quote',times['before'])):
                q = table[k]
                if n<price.MIN:
                    require(q is None,'Suppress small samples')
                    continue
                require(q['n']==n and set(q['hits'])==set(price.ARMS) and
                        set(q['gains'])==set(price.CONTRASTS) and
                        set(q['destock'])==set(q['covariance'])==set(price.ARMS)|{'observed'}
                        and all(set(y)==set(price.MARKET.seq.GROUPS) for y in q['hits'].values())
                        and all(type(x) is int and 0<=x<=n
                                for y in [q['destock'],*q['hits'].values()] for x in y.values()),
                        'Same calendar and sign denominators')


def release(base):
    before = fingerprints(FILES)
    arms = price.run(base)
    timing = price.timing.run(base.parent)
    groups = {}
    for i,m in RULES:
        key = f'i{i}_{m}'
        z = hull.compare(base,i,m)
        require(z['window_months']==22,'Complete parent support')
        bounds = {k:{u:z['support'][k][u]['parent_plan'] for u in ('log','levels')}
                  for k in ('point','plan_display')}
        groups[key] = dict(parent=bounds,comparison=arms['groups'][key])
    item = dict(id=570,groups=groups,timing=timing,sha256_lf=before)
    portable(item)
    return item


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    require(args.base or args.check,'New evaluations require the authorized study')
    result = release(args.base) if args.base else read(PUBLIC)
    portable(result)
    if args.check:
        require(result==read(PUBLIC),'Same announcement comparison')
        print('Verified #570','authorized' if args.base else 'portable')
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
