"""#475b. Hold the length of known production history fixed in the source comparison."""
import argparse
from collections import Counter
from pathlib import Path

from . import live_survey_turnover as steel
from .record import (ROOT, VERIFY, read, rows, mapped, months, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_survey_comparator_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*steel.FILES,steel.OUT,DOC,Path(__file__).resolve()]
prior,src,full = steel.prior,steel.src,steel.full


def compare(ans,benchmark):
    """Direction of the change in minimum allowance when using survey production."""
    if float(benchmark['upper'])+full.EPS<ans['lower']:
        return 'smaller'
    if float(benchmark['lower'])>ans['upper']+full.EPS:
        return 'larger'
    return 'close'


def calculate(study,v):
    report = steel.validate(read(steel.OUT))
    ref = src.validate(read(src.OUT))
    directory = study/'实据校核_20261225'
    levels = rows(directory/('库存月数'+v)/'levels.csv',ref['local_sha256']['levels.csv'])
    supports = rows(directory/('库存月数'+v)/'support.csv',ref['local_sha256']['support.csv'])
    path = study/'真实校准_20261225'/('工艺'+v)/'routes.csv'
    routes = mapped(rows(path,read(src.PIN['emp_routes'])['local_sha256']['routes.csv']),'month')
    items = [x for x in levels if x['survey']=='steel']
    require([x['month'] for x in items]==src.DATES,'Same long window')
    history = rows(directory/('同源周转'+v)/'bounds.csv',report['local_sha256']['bounds.csv'])
    ledger = []
    lookup = {}
    for group,scope,mode in full.grid():
        cap = max(float(x['upper']) for x in supports if group=='all' or int(x['dynamic']))
        data = full.extend(prior.inputs(items,routes,scope),routes,scope)
        low,high,q,a,b,pos = data
        keep = len(months('2024-07','2026-06'))
        short = low,high,q,a[-keep:],b[-keep:],pos-(len(a)-keep)
        require(short[-1][0]==1 and short[-1][-1]==23,'Match the production start')
        lookup[group,scope,mode] = short,cap
    counts = {(h,o):Counter() for h in steel.P['horizons'] for o in (False,True)
              if not o or h in steel.P['omit']}
    expected = {(g,s,m,h,d) for g,s,m in full.grid() for h in steel.P['horizons']
                for d in (['']+src.DATES if h in steel.P['omit'] else [''])}
    for row in history:
        g,s,m,h,d = row['group'],row['scope'],row['mode'],int(row['h']),row['dropped']
        expected.remove((g,s,m,h,d))
        require(row['unknown']==str(h>2),'Earlier production cutoff')
        x,cap = lookup[g,s,m]
        data = prior.omit(x,src.DATES.index(d)) if d else x
        ans = full.solve(data,cap,h,m,h>2)
        old,new = ans['status'],row['status']
        change = compare(ans,row)
        bucket = counts[h,bool(d)]
        bucket['open' if 'open' in (old,new) else old+'_'+new] += 1
        bucket[change] += 1
        ledger.append(dict(group=g,scope=s,mode=m,h=h,dropped=d,steel=new,change=change,**ans))
    require(not expected,'Each comparison exactly once')
    cases = [dict(h=h,omissions=d,counts=dict(c)) for (h,d),c in counts.items()]
    return dict(sha256_lf=fingerprints(FILES),checks=len(ledger),cases=cases),{'bounds.csv':ledger}


def validate(report):
    check_hashes(report,FILES)
    current = steel.validate(read(steel.OUT))
    upstream = read(full.OUT)
    groups = [(h,o) for h in steel.P['horizons'] for o in (False,True) if not o or h in steel.P['omit']]
    labels = {'excluded_excluded','excluded_possible','possible_excluded','possible_possible','open'}
    signs = {'smaller','larger','close'}
    size = 0
    for row,(h,o) in zip(report['cases'],groups,strict=True):
        n = 176 if o else 8
        c = Counter(row['counts'])
        require(row['h']==h and row['omissions']==o and set(c)<=labels|signs and
                all(type(v) is int and v>=0 for v in c.values()) and sum(c[k] for k in labels)==n
                and sum(c[k] for k in signs)==n,'Paired histories')
        if not c['open']:
            i = steel.P['horizons'].index(h)
            num = sum(t['omissions'][str(h)][1] if o else int(t['status'][i]=='possible')
                      for t in current['cases'])
            require(num==c['excluded_possible']+c['possible_possible'],'Survey marginal')
            if h<=2 and not o:
                require(sum(t['status'][i]=='possible' for t in upstream['cases'])==
                        c['possible_possible']+c['possible_excluded'],'Fully observed output history')
        size += n
    require(size==report['checks']==760,'Paired total')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Detailed dated certificates')
    result,tables = calculate(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
