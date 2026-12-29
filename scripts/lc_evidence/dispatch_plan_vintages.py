"""#750. Compare disclosed survey populations and matched explanatory paragraphs."""
import argparse
from decimal import Decimal
from difflib import SequenceMatcher
from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path
import re

from .record import (ROOT, VERIFY, digest, fingerprints, mapped, months, private_directory,
                     read, require, rows, write_json)


REG = ROOT/'references/lc_evidence_dispatch_plan_vintages_20261229.json'
PUBLIC = VERIFY/REG.name
OLD = ROOT/'references/lc_evidence_cross_outlook_20261220.json'
EXT = ROOT/'references/lc_evidence_forecast_extension_20261225.json'
LATE = VERIFY/EXT.name
OPEN = ROOT/'references/lc_evidence_dispatch_history_open_20261229.json'
LIVE = VERIFY/'lc_evidence_live_plan_20261225.json'
BASE = VERIFY/'lc_evidence_dispatch_forecast_20261229.json'
EARLY = ROOT/'data/catalog/20261228_joint/sources.csv'
FILES = [REG, OLD, EXT, LATE, OPEN, LIVE, BASE, EARLY, Path(__file__).resolve()]
DATES = months('2024-02','2026-06')
EXPANDED = ('2024-05','2024-11','2025-02')


def signature():
    return sha256(json.dumps(fingerprints(FILES), sort_keys=True).encode()).hexdigest()


def difference(a, b):
    """Direction of a minus b across closed displayed intervals."""
    x, dx = a
    y, dy = b
    require(x > dx >= 0 and y > dy >= 0, 'Positive interval')
    return int(x-dx > y+dy)-int(x+dx < y-dy)


def amount(text):
    m = re.search(r'(\d+(?:\.\d+)?)(?:万|w)吨', text)
    require(m is not None, 'Printed quantity and unit')
    n = Decimal(m[1])
    require(n > 0 and n*10000 == int(n*10000), 'Positive tonnes')
    return int(n*10000), float(Decimal(5000).scaleb(n.as_tuple().exponent))


def normalize(text):
    return ''.join(k for k in text if k.isalnum())


def overlap(a, b):
    left, right = normalize(a), normalize(b)
    if min(len(left),len(right)) < 20:
        return None
    match = SequenceMatcher(None, left, right, autojunk=False).find_longest_match()
    return dict(exact=left == right, long20=match.size >= 20, long40=match.size >= 40)


def paragraphs(path):
    from bs4 import BeautifulSoup
    h = BeautifulSoup(path.read_bytes(),'html.parser')
    block = h.select_one('#article-content') or h.select_one('#text')
    require(block is not None, 'Article body')
    for x in block.select('table,figure,figcaption,script,style,[hidden],[style]'):
        if x.attrs is not None and (x.name in ('table','figure','figcaption','script','style')
                or 'hidden' in x.attrs or 'display:none' in x.get('style','').replace(' ','')):
            x.decompose()
    return [''.join(p.get_text(strip=True).split()) for p in block.select('p')]


def split_report(ps, d, positions):
    i, j = positions
    actual, plan = ps[i], ps[j]
    y, month = map(int,d.split('-'))
    ny, nm = y+int(month == 12), month%12+1
    if i == j:
        head = f'{ny}年{nm}月'
        require(actual.count(head) == 1, 'One next-month heading')
        actual, plan = actual.split(head)
        plan = head+plan
    if d == '2025-03':
        actual += ps[i+1]
    require(f'{y}年{month}月' in actual and '产量' in actual and f'{nm}月' in plan
            and ('预估产量' in plan or '排产' in plan)
            and not any(k in s.partition('。')[0] for s in (actual,plan)
                        for k in ('氢氧化锂','磷酸铁锂','三元','进口','出口')), 'LC survey period and product')
    return actual, plan


def rates(study):
    """Same-edition printed percentages for #733. Preserve missing fields and flags."""
    study = Path(study)
    warm = mapped(rows(study/'生产决策_20261220/Mysteel/monthly.csv',
                       read(OLD)['private_sha256']['monthly.csv']), 'month')
    late = mapped(rows(study/'改期与市场_20261225/排产延续A/核验/monthly.csv',
                       read(LATE)['local_sha256']['monthly.csv']), 'month')
    require(list(late) == months('2025-08','2026-06'), 'Earlier survey overrides later commentary')
    joined = warm | late
    require(list(joined) == months('2024-05','2026-06'), 'Whole extension')
    return joined


def load(study):
    joint = study/'Agent/联合窗口补采_20261228'
    editions = []
    for ed in 'AB':
        path = joint/('verified'+ed)
        index = path/'hashes.json'
        require(digest(index) == read(OPEN)['joint_hashes_sha256'], 'Same supplemental archive as #733')
        plans, targets = [mapped(rows(path/n,read(index)[n]), 'month') for n in ('steel_plan.csv','targets.csv')]
        live = mapped(rows(study/('实据校核_20261225/排产'+ed)/'issues.csv',
                           read(LIVE)['local_sha256']['issues.csv']), 'target')
        editions.append((plans,targets,live))
    require(editions[0] == editions[1], 'Two copies of the same input tables')
    for d, row in rates(study).items():
        p = plans[d]
        require((row['source_url'],row['plan_url']) == (p['url'],p['plan_url'])
                and all(float(row[k]) == float(p[j]) for k,j in [('actual_t','actual'),
                        ('actual_half_t','half'),('planned_t','plan'),('plan_half_t','plan_half'),
                        ('prior_t','prior')]), 'Reported rates and levels from the same two issues')
        if d == '2025-05':
            require(float(p['half']) == 5000 and row['plan_rate_compatible'] == 'False',
                    'Whole ten-thousand unit display and plan-rate warning')
    scored = [d for d,r in targets.items() if r['group']=='frozen']
    paths = {}
    for r in rows(EARLY):
        if r['id'] in ('febplan','marplan'):
            paths[r['url']] = joint/'sources'/(r['id']+'.raw.html'),r['sha256']
    early = study/'生产决策_20261220/Mysteel'
    for r in rows(early/'archive.csv',read(OLD)['private_sha256']['archive.csv']):
        paths[r['source_url']] = early/r['source_local'],r['sha256']
    for r in read(EXT)['articles'].values():
        if r['archive']=='extension':
            paths[r['source_url']] = study/'改期与市场_20261225/排产延续A'/r['file'],r['sha256']
    articles = {}
    for d, pos in zip(DATES, read(REG)['positions'], strict=True):
        r = plans[d]
        file, h = paths[r['url']]
        require(file.resolve().is_relative_to(study.resolve()) and digest(file) == h, 'Bulletin fingerprint')
        actual, plan = split_report(paragraphs(file), d, pos)
        q = amount(actual)
        require(q == (float(r['actual']),float(r['half'])), 'Same published output and precision')
        old = amount(actual.partition('原样本')[2]) if d in EXPANDED else None
        require(('原样本' in actual) == (d in EXPANDED), 'Original sample disclosed')
        if d == EXPANDED[0]:
            require(old == (float(r['actual_for_plan']),float(r['half_for_plan']))
                    and amount(plan.partition('原样本')[2])[0] == float(r['old_sample_next_plan']),
                    'May bridge on both sides')
        articles[d] = dict(url=r['url'], time=r['release'], sha256=h, actual=q, old=old,
                           next_plan=amount(plan), actual_text=actual.partition('。')[2],
                           next_text=plan.partition('。')[2])
    for d in DATES[1:]:
        r = plans[d]
        if d in live:
            l = live[d]
            require((r['plan_time'],r['release'],r['plan_url'],r['url']) ==
                    (l['forecast'],l['release'],l['plan_source'],l['report_source'])
                    and all(float(r[k]) == float(l[j]) for k,j in [('plan','planned'),('prior','prior'),
                        ('actual','reported'),('plan_half','plan_half'),('half','actual_half')]), 'Signed live chain')
    return plans, scored, articles


def pair(previous, current, observed):
    h, q, last = previous['next_plan'], current['actual'], previous['actual']
    require(previous['time'] == observed['plan_time'] < current['time']
            and previous['url'] == observed['plan_url'] and last[0] == float(observed['prior'])
            and h == (float(observed['plan']),float(observed['plan_half'])), 'Same issue and predecessor')
    result = dict(gap=difference(q,h), change=difference(q,last),
                  text=overlap(previous['next_text'],current['actual_text']))
    if current['old']:
        old = current['old']
        require(difference(q,old) == 1, 'Reported expansion')
        result.update(old_gap=difference(old,h), old_change=difference(old,last))
    return result


def counts(items):
    usable = [r for r in items if r['text'] is not None]
    return dict(n=len(items), usable=len(usable), missing=len(items)-len(usable),
                above=sum(r['gap'] == 1 for r in items), below=sum(r['gap'] == -1 for r in items),
                **{k:sum(r['text'][k] for r in usable) for k in ('exact','long20','long40')},
                overlap_above=sum(r['gap']==1 and r['text']['long20'] for r in usable),
                overlap_below=sum(r['gap']==-1 and r['text']['long20'] for r in usable))


def compute(study, out=None):
    spec = read(REG)
    plans, scored, articles = load(study)
    require(scored == [d for d in months(*spec['scored']) if d not in spec['excluded']], 'Frozen support')
    checks = {t:pair(articles[s],articles[t],plans[t]) for s,t in zip(DATES,DATES[1:])}
    groups = dict(scored=scored, complete_year=months(*spec['year']), archive=months(*spec['coverage']))
    coalitions = {key:counts([checks[d] for d in days]) for key,days in groups.items()}
    score = read(BASE)['production']['all']
    errors = [log(float(plans[d]['actual'])/float(plans[d]['plan'])) for d in scored]
    require(abs(sqrt(sum(z*z for z in errors)/len(errors))-score['announcement_rmse']) < 1e-12
            and sum(z>0 for z in errors) == score['observed_above'], 'Replicate #734 aggregate error')
    require([d for d,r in checks.items() if r['text'] is None] == ['2025-03'],
            'A single missing post-sentence narrative')
    require('上调' in articles['2026-06']['actual_text'] and plans['2026-06']['flags'] == 'text_sign'
            and plans['2026-04']['flags'] == 'plan_and_text', 'Prior wording warnings')
    examples = {d:checks[d] for d in [*spec['expansion'],*spec['examples'],'2026-06']}
    if out is not None:
        write_json(private_directory(out)/'checks.json', dict(checks=checks,
                   sources={k:{f:v for f,v in row.items() if f not in ('actual_text','next_text')}
                            for k,row in articles.items()}))
    return dict(id=750, source=signature(), groups=coalitions, examples=examples)


def verify(result):
    spec, baseline = read(REG), read(BASE)
    require(set(result) == {'id','source','groups','examples'} and spec['id'] == result['id'] == 750
            and result['source'] == signature() and spec['basis'] == baseline['experiments'] == [733,734]
            and spec['lengths'] == [20,40] and spec['expansion'] == list(EXPANDED)
            and spec['excluded'] == ['2025-04'], 'Sources and roster')
    groups = result['groups']
    require(set(groups) == {'scored','complete_year','archive'}, 'Coverage groups')
    for k, n in [('scored',22),('complete_year',12),('archive',28)]:
        r = groups[k]
        require(set(r) == set(counts([])) and all(type(v) is int and 0 <= v <= n for v in r.values())
                and r['n'] == n == r['usable']+r['missing'] and r['above']+r['below'] <= n
                and r['exact'] <= r['long20'] <= r['usable'] and r['long40'] <= r['long20']
                and r['overlap_above']+r['overlap_below'] <= r['long20']
                and all(v <= groups['archive'][j] for j,v in r.items()), 'Nested text indicators')
    base = baseline['production']['all']
    require((groups['scored']['above'],groups['scored']['below']) ==
            (base['certain_above'],base['certain_below']), 'Original display counts')
    examples = result['examples']
    require(list(examples) == [*EXPANDED,*spec['examples'],'2026-06'], 'Registered counterexamples')
    for d, item in examples.items():
        fields = {'gap','change'} | ({'old_gap','old_change'} if d in EXPANDED else set())
        require(set(item) == fields | {'text'} and all(type(item[k]) is int and abs(item[k])<=1 for k in fields),
                'Signs only')
        v = item['text']
        if v is not None:
            require(set(v) == {'exact','long20','long40'} and all(type(x) is bool for x in v.values())
                    and (v['long20'] or not (v['exact'] or v['long40'])), 'Only text flags')
    require(all(examples[d]['gap'] == examples[d]['old_gap'] == s for d,s in zip(EXPANDED,(1,1,-1)))
            and examples['2025-02']['change'] == 1 and examples['2025-02']['old_change'] == -1
            and examples['2025-05']['gap'] == 0 and examples['2025-08']['gap'] == 1
            and all(examples[d]['gap'] == -1 for d in ('2025-09','2026-03','2026-04','2026-06'))
            and examples['2026-03']['text']['exact'] and examples['2025-09']['text']['long40'],
            'Expansion and textual counterexamples')
    return result['source']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.study or not (args.out or args.publish), 'Private input required')
    current = compute(args.study,args.out) if args.study else None
    if current:
        verify(current)
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC,current)
    saved = read(PUBLIC)
    require(not current or current == saved, 'Reproduction matches the published record')
    print('Reconciled local evidence' if current else 'Portable checks only', verify(saved))
