"""#821-822: authenticate the long industrial series before opening outcome regressions."""
import argparse
import hashlib
import json
from pathlib import Path

from . import (dispatch_industry_archive as series,dispatch_industry_days as official,
               dispatch_industry_bridge as bridge)
from .record import ROOT,VERIFY,read,digest,require,fingerprints,write_json

REG = ROOT/'references/lc_evidence_dispatch_industry_archive_20261229.json'
FILES = list(dict.fromkeys([*series.FILES,*official.FILES,*bridge.FILES,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_basis.py']))
PUBLIC = [VERIFY/k.name for k in (REG,bridge.REG)]
SAMPLE = ('55','69')


def canonical(x):
    s = json.dumps(x,allow_nan=False,sort_keys=True,ensure_ascii=False,separators=(',',':'))
    return hashlib.sha256(s.encode()).hexdigest()


def signature():
    meta = read(REG)
    require(meta['id']==821 and read(bridge.REG)['calendar']==meta['calendar'],'Original monthly inputs')
    return canonical(fingerprints(FILES))


def seal(path,info):
    strict = json.loads(json.dumps(info,ensure_ascii=False,allow_nan=False))
    if path.exists():
        require(strict==read(path),'Earlier result differs: '+path.name)
    else:
        write_json(path,strict)


def folder(lab):
    home = lab/'行业检验_20261229'
    require(lab.is_absolute() and home.resolve()==home and not home.is_relative_to(ROOT),'Private history')
    return home


def levels(lab,edition):
    a,p = series.load(lab.parent.parent,edition)
    c = official.build()
    require(tuple(a['month'])==tuple(c)==tuple(series.DATES) and p['sha256']['calendar']==read(REG)['calendar']
            and all(c[m]['days']==n for m,n in zip(c,a['days'],strict=True)),'Provenance and calendars')
    totals = {k:sum(int(r[k]) for r in c.values()) for k in ('days','work','spring')}
    require(totals==dict(days=2100,work=1435,spring=47),'Separate official calendar')
    sha = canonical({k:v.tolist() for k,v in a.items()})
    return a,c,dict(id=821,calendar=totals,source=p,inputs=sha,holidays=canonical(c))


def compute(lab,edition):
    home = folder(lab)
    code = signature()
    a,c,p = levels(lab,edition)
    detail,b = bridge.compute(lab.parent.parent,lab,edition)
    file = home/f'vintages{edition}.json'
    seal(file,detail)
    data = [dict(**p,code=code),dict(**b,code=code,private=digest(file))]
    require(code==signature(),'Frozen inputs')
    seal(home/f'basis{edition}.json',data)
    if edition=='B':
        require(read(home/'basisA.json')==read(home/'basisB.json'),'Both bridge ledgers')
    return data


def verify(data):
    a,b = data
    require((a['id'],b['id'])==(821,822) and a['code']==b['code']==signature()
            and a['holidays']==canonical(official.build()) and a['source']['coverage']['levels']==69
            and a['source']['sha256']['calendar']==read(REG)['calendar']
            and a['source']['sha256']['workbooks']['smm']==b['sources']['smm_workbook']
            and b['coverage']['months']==13 and b['coverage']['steel_target_expanded']==2
            and len(bytes.fromhex(b['private']))==32 and len(bytes.fromhex(a['inputs']))==32,
            'Long series and target calendar')
    counts = b['comparisons']
    require(set(counts)==set(bridge.COMPARE) and all(
            r['paired']+r['missing']==13 and 0<=r['opposite_signs']<=r['sign_disagreements']<=r['paired']<=13
            for r in counts.values()),'All paired observations retained')
    return a['calendar'],{k:[v['paired'],v['sign_disagreements']] for k,v in counts.items()}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),'Dual archive')
    body = compute(a.lab,a.edition) if a.lab else list(map(read,PUBLIC))
    print(verify(body))
    if a.publish:
        for file,packet in zip(PUBLIC,body,strict=True):
            seal(file,packet)
