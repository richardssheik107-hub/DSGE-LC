"""#540. Mechanical restrictions and publication timing before any history solve."""
import argparse
from datetime import date
from fractions import Fraction as F
import json
from pathlib import Path

from . import delivery_history_measure as measure
from .record import ROOT, fingerprints, require


DOC = ROOT/'references/lc_evidence_delivery_history_boxes_20261226.json'
FILES = list(dict.fromkeys([*measure.FILES,DOC,Path(__file__).resolve()]))
VARIANTS = measure.VARIANTS
TESTS = ('pair','triple','pair_wide','triple_wide')
OUTCOMES = ('overlap','disjoint','missing')
TIMING = ('pre_month','in_month','after_month','missing')
KEYS = ('previous_output','plan')


def classify(denominator,numerators):
    """Compare tonne intervals first. Expand the ratio tests separately at #534 tolerance."""
    if any(k not in numerators for k in KEYS):
        return dict.fromkeys(TESTS,'missing')
    lo,hi = map(F,denominator)
    (a,b),(c,d) = [map(F,numerators[k]) for k in KEYS]
    require(0<lo<=hi and 0<a<=b and 0<c<=d,'Positive quantity intervals')
    left,right = max(a,c),min(b,d)
    tol = F(measure.EPS)
    # Both ratios may move by tol. The largest admissible denominator is best
    # for the pair. The triple fixes their common model target at one.
    flags = dict(pair=left<=right,triple=max(left,lo)<=min(right,hi),
                 pair_wide=left-right<=2*tol*hi,
                 triple_wide=max(left/(1+tol),lo)<=min(right/(1-tol),hi))
    cross = measure.common(denominator,numerators,dict.fromkeys(KEYS,(1.,1.)),KEYS)
    require(flags['triple_wide']==(cross!='contradicted') and
            all(not flags[k] or flags[k+'_wide'] for k in ('pair','triple')) and
            all(not flags['triple'+s] or flags['pair'+s] for s in ('','_wide')),
            'Single anchored denominator and nested necessary conditions')
    return {k:'overlap' if v else 'disjoint' for k,v in flags.items()}


def phase(month,day):
    stamp = date.fromisoformat(day[:10]).isoformat()[:7]
    return 'pre_month' if stamp<month else 'in_month' if stamp==month else 'after_month'


def issue(row):
    """The test is on the issue observed in the ledger, not an unobserved version chain."""
    plan = row['observed'].get('plan')
    old = row['observed'].get('previous_output')
    actual = row['anchor']['output']
    if plan is None:
        return dict(published='missing',safe_day='missing')
    published = phase(row['month'],plan['published'])
    safe = phase(row['month'],plan['safe_day'])
    same = bool(old and (old['source'],old['published'])==(plan['source'],plan['published']))
    separate = plan['source']!=actual['source']
    earlier = plan['published'][:10]<actual['published'][:10]
    before = plan['safe_day']<actual['published'][:10]
    prior = same and separate and earlier
    return dict(published=published,safe_day=safe,same_previous_issue=same,
                distinct_outcome_issue=separate,published_before_outcome=earlier,
                safe_before_outcome=before,prior_issue_before_outcome=prior,
                prior_issue_pre_month=prior and published=='pre_month',
                prior_issue_safe_pre_month=prior and safe=='pre_month')


def summary(observations):
    """Whole-window counts only. Do not condition measurement coverage on solver outcomes."""
    require(observations and all(k==row['month'] for k,row in observations.items()),
            'Distinct opening months')
    tests = {v:{k:dict.fromkeys(OUTCOMES,0) for k in TESTS} for v in VARIANTS}
    timing = dict(published=dict.fromkeys(TIMING,0),safe_day=dict.fromkeys(TIMING,0),
                  same_previous_issue=0,distinct_outcome_issue=0,published_before_outcome=0,
                  safe_before_outcome=0,prior_issue_before_outcome=0,prior_issue_pre_month=0,
                  prior_issue_safe_pre_month=0)
    for row in observations.values():
        for v,args in measure.geometry(row).items():
            for key,status in classify(*args).items():
                tests[v][key][status] += 1
        for key,value in issue(row).items():
            if key in ('published','safe_day'):
                timing[key][value] += 1
            else:
                timing[key] += int(value)
    n = len(observations)
    require(all(sum(k.values())==n for group in tests.values() for k in group.values())
            and all(sum(timing[k].values())==n for k in ('published','safe_day')),
            'Exact window denominators')
    return dict(months=n,variants=tests,timing=timing)


def run(study,base):
    stamp = fingerprints(FILES)
    a,b = [measure.observations(study,base,v) for v in 'AB']
    first,second = summary(a),summary(b)
    require(a==b and first==second and first['months']==26 and fingerprints(FILES)==stamp,
            'Same original windows, source issues and counts in both editions')
    return dict(id=540,replicas_match=True,**first)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('study','base'):
        cli.add_argument('--'+key,type=Path,required=True)
    print(json.dumps(run(**vars(cli.parse_args())),indent=2,allow_nan=False))
