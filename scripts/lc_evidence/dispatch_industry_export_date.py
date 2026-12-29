"""#870. One downstream information date: fixed February, March and April contracts."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from . import dispatch_industry_notice as prior
from .record import ROOT,VERIFY,read,require,digest,fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_export_date_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve(),
                             ROOT/'tests/test_lc_dispatch_industry_export_date.py']))
DAYS = ('2026-01-05','2026-01-09','2026-01-12','2026-01-16')
NAMES = ('LC2602','LC2603','LC2604')
SEG = dict(pre=(0,1),first=(1,2),after=(1,3),remainder=(2,3))
TOL = 1.e-12
TRANSFORM = np.array([[1,-1,0],[0,1,-1],[-1,2,-1],[.5,.5,-1],[.5,.5,0]])
FIELDS = ('early','across','curvature','both','common')


def signature():
    reg = read(REG)
    require(reg['id']==870 and tuple(reg['legs'])==NAMES and tuple(reg['dates'])==DAYS and
            tuple(reg['marks'])==prior.strip.MARKS,'One hard-dated question')
    return prior.basis.canonical(fingerprints(FILES))


def sources(lab):
    base = lab/'夜间_20261229'/'政策原件'
    results = []
    for i,url in enumerate(read(REG)['sources']):
        file = base/f"policy{i}.{('pdf' if i==1 else 'html')}"
        proof = read(file.with_suffix('.json'))
        require(proof['url']==url and digest(file)==proof['sha'],'Matched URL and source bytes')
        if i==1:
            q = subprocess.check_output(['pdftotext','-enc','UTF-8','-layout',str(file),'-']).decode('utf8')
            require('1985076000锂离子蓄电池' in ''.join(q.split()),'Annex 2 list item 19')
        else:
            html = file.read_text(encoding='utf8')
            stamp = {0:'2026-01-09 15:09:00',2:'17:51:33',3:'2026-01-09 18:23:30'}[i]
            require(all(x in html for x in (stamp,'2026年4月1日','电池','9%','6%'))
                    and (i==3 or '报关单' in html),'Document date, metadata and publication markers')
        results.append(proof)
    return results


def change(a,b):
    require(a.shape==b.shape==(3,) and np.isfinite([a,b]).all() and np.min([a,b])>0.,'Three matched prices')
    v = TRANSFORM@np.log(b/a)
    require(abs(v[2]-(v[1]-v[0]))<TOL and abs(v[3]-(v[1]+.5*v[0]))<TOL,'Curvature and level')
    return dict(zip(FIELDS,map(float,v),strict=True))


def marked(pair,mark):
    result = {}
    for key,(i,j) in SEG.items():
        values = []
        for day in (DAYS[i],DAYS[j]):
            a = [prior.move.clock.select_quote(pair[day],k,mark)[0] for k in range(3)]
            if None not in a:
                values.append(np.array(a))
        result[key] = change(*values) if len(values)==2 else None
    if all(result[k] is not None for k in ('after','first','remainder')):
        for v in FIELDS:
            require(abs(result['after'][v]-result['first'][v]-result['remainder'][v])<=TOL,
                    'One event day and all remaining days sum to interval')
    return result


def gate(marks):
    rows = [m[t] for m in marks.values() for t in ('first','after')]
    if any(x is None for x in rows):
        return 'missing'
    return 'consistent' if all(x['across']==x['curvature']==1 for x in rows) else 'conflict'


def compute(lab,ed):
    stamp = signature()
    proof = sources(lab)
    old = prior.load(lab,ed)
    market = prior.move.clock.actual_forward_quotes(lab,ed)['levels']
    quotes = {d:market[str(k)]['2026-01'] for d,k in zip(DAYS,(1,5,6,10),strict=True)}
    require(all(d==q['day'] and tuple(x['code'] for x in q['legs'])==NAMES
                for d,q in quotes.items()),'Original code strip at registered sessions')
    days,bars,_ = prior.strip._sources(lab.parent.parent,ed)
    require(days.index(DAYS[1])+1==days.index(DAYS[2]) and all(
        [prior.strip._leg(bars,d,c) for c in NAMES]==row['legs'] for d,row in quotes.items()),
        'Consecutive sessions and original bars')
    signs,private,shares = {},{},{}
    for mark in prior.strip.MARKS:
        v = marked(quotes,mark)
        whole = old['segments'][mark]['whole']['common']
        require(whole>TOL,'Positive #867 denominator')
        if v['pre'] and v['after']:
            require(abs(v['pre']['common']+v['after']['common']-
                        old['segments'][mark]['rest']['common'])<=TOL,'From Jan 5 to Jan 16')
        signs[mark] = {k:None if r is None else {j:prior.sign(y) for j,y in r.items()} for k,r in v.items()}
        shares[mark] = {k:None if r is None else r['common']/whole for k,r in v.items()}
        private[mark] = v
    f = lab/'夜间_20261229'/'政策原件'/f'analysis{ed}.json'
    prior.basis.seal(f,dict(quotes=quotes,values=private))
    require(stamp==signature(),'Unchanged sources')
    return dict(id=870,code=stamp,private=digest(f),sources=proof,marks=signs,
                verdict=gate(signs),relative_to_867=shares)


def verify(a):
    require(a['id']==870 and a['code']==signature() and len(bytes.fromhex(a['private']))==32
            and [q['url'] for q in a['sources']]==read(REG)['sources']
            and all(len(bytes.fromhex(q['sha']))==32 for q in a['sources'])
            and set(a['marks'])=={'close','settle'} and a['verdict']==gate(a['marks']),'Event test receipt')
    for k,v in a['marks'].items():
        require(set(v)==set(SEG) and all(r is None or
                (set(r)==set(FIELDS) and set(r.values())<={-1,0,1}) for r in v.values()),'Contrasts')
        shares = a['relative_to_867'][k]
        for h,r in v.items():
            require((r is None)==(shares[h] is None) and (r is None or prior.sign(shares[h])==r['common']),
                    'Positive common total denominator')
        if all(v[t] for t in ('after','first','remainder')):
            require(abs(shares['after']-shares['first']-shares['remainder'])<TOL,'Share telescope')
    return a['verdict'],a['marks'],a['relative_to_867']


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(a.lab or not a.publish,'Private dual replay first')
    if a.lab:
        x,y=(compute(a.lab,ed) for ed in 'AB')
        require(x==y,'Two signed inputs')
    else:
        x=read(PUBLIC)
    print(verify(x))
    if a.publish:
        prior.basis.seal(PUBLIC,x)
