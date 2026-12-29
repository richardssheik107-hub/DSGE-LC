"""#783. Cross-audit the missing positive spot/basis errors without fitting any controls."""
import argparse
from pathlib import Path

from . import (dispatch_gap_arms as arms, dispatch_gap_components as prices,
               dispatch_gap_precision as levels, dispatch_gap_timing as clock)
from .record import ROOT, read, write_json, digest, fingerprints, require


REG = ROOT/'references/lc_evidence_dispatch_gap_review_20261229.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_gap_review_20261229.json'
MODULES = dict(arms=arms,prices=prices,levels=levels,clock=clock)
FILES = list(dict.fromkeys([f for m in MODULES.values() for f in m.FILES]+[REG,Path(__file__).resolve()]))
canonical = arms.support.canonical


def compare(raw):
    baseline = raw['arms']['rules']['i1_near']
    surviving = raw['clock']['survive_dates']
    require(len(set(surviving))==4 and set(surviving)<=set(raw['clock']['relaxed_dates']),
            'Retain the original four interval counterexamples')
    count = {}
    for mode in ('strict','relaxed'):
        sel = baseline['modes'][mode]
        pb = sel['pb_monthly_misses']
        require(pb==raw['prices'][mode+'_dates']==raw['clock'][mode+'_dates'] and
                sel['four_monthly_misses']==raw['levels'][mode+'_dates'] and
                pb==sel['pb_both_positive_misses'] and set(pb)<=set(sel['four_monthly_misses']),
                'Same individual counterexamples under four independent readings')
        count[mode] = {}
        for rule,data in raw['arms']['rules'].items():
            hit = set(pb)-set(data['modes'][mode]['pb_monthly_misses'])
            positive = hit.intersection(data['pb_both_positive_months'])
            count[mode][rule] = dict(supported=len(hit),positive=len(positive),
                                     persistent_positive=len(positive.intersection(surviving)))
    return count


def verify(result):
    require(result['id']==read(REG)['id']==783 and result['source']==canonical(fingerprints(FILES))
            and len(bytes.fromhex(result['details']))==32,'Source, disclosure and private signature')
    arms.verify(result['arms'])
    clock.verify(result['clock'])
    a = result['prices']
    require(a['risk_only']['count']==a['risk_only']['permutation_excluded']==6 and
            all(not any(r.values()) for r in a['changed_address_masks'].values()),
            'All six risk bounds and every address')
    for mode in ('strict','relaxed'):
        item = result['levels'][mode]
        q = result['arms']['rules']['i1_near'][mode]['groups']
        n = 22-q['spot_basis']['monthly']
        require(item['base']==item['wind'] and item['changed_joint_wind']==0 and
                n==result['clock'][mode]['frozen']['original'],'Same D cohort')
        for label in ('published','lower','upper','neutral','any'):
            v = item['base'][label]
            require((v['months'],v['shared'])==(q['four']['monthly'],q['four']['shared']),
                    'Physical and quote endpoints')
        for values in a['counts'].values():
            require(values[mode]['months']==22-n and values[mode]['shared']==q['spot_basis']['shared'],
                    'No deleted error support conditions')
        for rule in arms.RULES:
            r = result['common'][mode][rule]
            require(0<=r['persistent_positive']<=min(4,r['positive']) and
                    r['positive']<=r['supported']<=n,'Common missing dates')
    return result['common']


def run(lab,edition,publish=False):
    folder = lab/'review783'
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT)
            and edition in ('A','B') and (not publish or edition=='B'),'Local verification directory')
    code = canonical(fingerprints(FILES))
    pub,raw = {},{}
    for name,m in MODULES.items():
        pub[name],raw[name] = m.calculate(lab.parent.parent,lab,edition)
        print('Read',edition,name,flush=True)
    common = compare(raw)
    file = folder/f'details{edition}.json'
    if not file.exists():
        write_json(file,raw)
    require(read(file)==raw,'All matched calendar cases')
    report = dict(id=783,source=code,details=digest(file),common=common,**pub)
    print(verify(report))
    receipt = folder/f'summary{edition}.json'
    if not receipt.exists():
        write_json(receipt,report)
    require(report==read(receipt),'Same aggregates')
    if edition=='B':
        require(report==read(folder/'summaryA.json') and digest(folder/'detailsA.json')==report['details'],
                'Independent prices, physical inputs and signed trees agree')
    if publish:
        if not PUBLIC.exists():
            write_json(PUBLIC,report)
        require(read(PUBLIC)==report,'Fixed public summary')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    if args.lab is None:
        require(not args.edition and not args.publish,'Portable review')
        print(verify(read(PUBLIC)))
    else:
        run(**vars(args))
