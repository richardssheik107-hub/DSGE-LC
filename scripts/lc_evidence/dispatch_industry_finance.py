"""#825. Compare only observable calendar pairs; no model-imputed prices."""
import argparse
from pathlib import Path

from . import dispatch_industry_basis as basis,dispatch_industry_strip as strip
from .record import ROOT,VERIFY,digest,fingerprints,read,require

FILES = list(dict.fromkeys([*strip.FILES,Path(basis.__file__).resolve(),Path(__file__).resolve(),
                           ROOT/'tests/test_lc_dispatch_industry_finance.py']))
PUBLIC = VERIFY/strip.REG.name


def signature():
    return basis.canonical(fingerprints(FILES))


def check(block,n):
    require(block['n']+block['omitted']==n and block['identity']<=strip.EPS and
            block['omitted']<=sum(block['rejected'].values())<=3*block['omitted'],
            'All target pairs reconciled')
    methods = block['methods']
    require(set(methods)==set(strip.METHODS) and
            abs(methods['S']['mse']-methods['A']['mse']-block['rotation']-block['interaction'])<strip.EPS,
            'One-month rotation check')
    for method in methods.values():
        require(method['mse']+strip.EPS>=method['mae']**2 and
                all(sum(method[k].values())==block['n'] for k in ('direction','change')),
                'Paired means and sign counts')
    require(all(sum(counts)==block['n'] for counts in block['wins'].values()),'No discarded losses')


def verify(data):
    c = data['coverage']
    require(data['id']==825 and data['code']==signature() and len(bytes.fromhex(data['private']))==32
            and c['contracts']==42 and c['months']==37 and c['pairs']==36 and c['matched']==310
            and c['legs']==c['active']==1110 and c['missing']==c['inactive']==0,
            'Authenticated three legs on each dated endpoint')
    sessions = data['sessions']
    require(set(sessions)==set(map(str,strip.RANKS)),'All trading clocks')
    for pair in sessions.values():
        for mark in strip.MARKS:
            check(pair[mark],36)
    for mark,row in data['primary'].items():
        require(all(row[k]==v for k,v in sessions['10'][mark].items())
                and row['deletion']['count']==37,'No choice of best day')
        for annual in row['years'].values():
            check(annual,12)
        for method in strip.METHODS:
            for field in strip.METRICS:
                combined = sum(y['methods'][method][field]*y['n'] for y in row['years'].values())
                require(abs(combined/row['n']-row['methods'][method][field])<strip.EPS,'Year partition')
    dom = data['dominance']
    require(len(dom)==12,'Oriented comparisons')
    for key,v in dom.items():
        earlier,later = key.split('_over_')
        missing = False
        for mark,details in v['exceptions'].items():
            for field,ex in details.items():
                ranks = [int(r) for r,h in sessions.items() if h[mark]['methods'][earlier][field]
                         -h[mark]['methods'][later][field]>=-strip.EPS]
                require(sorted(ranks)==sorted(ex['sessions']) and
                        (ex['deletions']>0)==(v['deletion_difference'][mark][field][1]>=-strip.EPS),
                        'Calendar sensitivity comparison')
                missing |= bool(ranks or ex['deletions'])
        require(v['dominates']!=missing,'No unreported failed comparison')
    return c,[k for k,v in dom.items() if v['dominates']]


def compute(lab,edition):
    h = basis.folder(lab)
    code = signature()
    detail,summary = strip.compute(lab.parent.parent,edition)
    file = h/f'finance{edition}.json'
    basis.seal(file,detail)
    out = dict(id=825,code=code,private=digest(file),**summary)
    require(code==signature(),'Frozen strip')
    basis.seal(h/f'strip{edition}.json',out)
    if edition=='B':
        require(read(h/'stripA.json')==read(h/'stripB.json'),'All paired spreads and marks')
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),'Dual inputs')
    packet = compute(a.lab,a.edition) if a.lab else read(PUBLIC)
    print(verify(packet))
    if a.publish:
        basis.seal(PUBLIC,packet)
