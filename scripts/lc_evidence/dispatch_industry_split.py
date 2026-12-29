"""#840. Can one line take all new projects each month?"""
import argparse
from pathlib import Path

import numpy as np
from . import dispatch_industry_exclusive as gates, dispatch_industry_joint as pair
from .record import ROOT,VERIFY,digest,read,require,fingerprints

basis,scale = pair.basis,pair.scale
FILES = list(dict.fromkeys([*pair.FILES,*pair.PUBLIC,*gates.FILES,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_split.py']))
PUBLIC = VERIFY/gates.REG.name


def signature():
    require(read(gates.REG)['id']==840 and gates.LIMIT==4096,'Fixed search budget')
    return basis.canonical(fingerprints(FILES))


def tables(lab,ed):
    proxy,proof = scale.tables.load(lab)
    direct,receipt = pair.old.direct.load(lab.parent.parent,ed)
    require(proof==read(scale.PUBLIC)['source'] and receipt==read(pair.old.PUBLIC[1])['source'],'Same data')
    for k in pair.SIZES:
        if k in proxy:
            for w in pair.old.WIDE:
                lo,hi = scale.tables.limits(proxy[k],'month',scale.WIDTHS[w])
                yield k,w,proxy[k]['month'],lo[:,:2],hi[:,:2]
        else:
            t = direct[k]
            yield k,'rect',t['month'],t['lo'],t['hi']


def check(v,n):
    require(v['visible']==n-3 and v['months']==n and v['limit']==gates.LIMIT and
            v['calls']==v['screening_calls']+v['recursive_calls'] and
            0<=v['recursive_calls']<=gates.LIMIT and 0<=v['screening_calls']<=2+2*(n-3)
            and max(v[k] for k in ('primal','dual','recursion'))<=gates.TOL,'Coverage and feasibility')
    if not v['ok']:
        require(v['status']=='unresolved' and v['exclusive'] is None,'Do not count partial outcomes')
        return False
    a,b = v['forced']
    require(v['independent'] is True and 0<=v['both']<=min(a,b)<=max(a,b)<=n-3 and
            (v['status']=='forced_both')==(v['both']>0) and v['exclusive'] is not None
            and (v['status']=='exclusive_feasible')==v['exclusive'],'Nested physical outcomes')
    if v['exclusive'] is False:
        require(v['separation']>0. and (v['both'] or
                (v['branches']>0 and v['leaves']==v['branches']+1)),'No unexamined fork')
    return True


def compute(lab):
    code = signature()
    home = basis.folder(lab)
    old = list(map(read,pair.PUBLIC))
    require(pair.verify(old)['certified']==48,'Previous signed comparisons')
    batches = []
    for ed in 'AB':
        details,summary = {},{}
        for k,w,dates,lo,hi in tables(lab,ed):
            prior = old[0]['spans'][k]['month'][w]['cells']['independent']
            require(prior['zero_feasible'] is True and len(dates)==pair.SIZES[k],'Independent eligibility')
            data,result = gates.solve(lo,hi,gates.parameters())
            check(result,len(dates))
            details.setdefault(k,{})[w] = dict(visible=dates[:-3],evidence=data)
            summary.setdefault(k,{})[w] = result
        f = home/f'split{ed}.json'
        basis.seal(f,details)
        batches.append(dict(id=840,private=digest(f),code=code,spans=summary))
        basis.seal(home/f'split_summary{ed}.json',batches[-1])
    require(code==signature() and batches[0]==batches[1],'Paired results unchanged')
    return batches[0]


def verify(result):
    require(result['code']==signature() and result['id']==840 and
            len(bytes.fromhex(result['private']))==32,'Original audit')
    cases = []
    for k,n in pair.SIZES.items():
        for w in pair.old.WIDE if k in scale.WINDOWS else ('rect',):
            v = result['spans'][k][w]
            check(v,n)
            cases.append(v)
    require(len(cases)==8,'Complete nested cases')
    return dict(statuses=[v['status'] for v in cases],calls=sum(v['calls'] for v in cases))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Signed originals only')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
