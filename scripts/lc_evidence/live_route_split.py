"""#476b. Restrict the historical change in retention to one production route."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import live_vintage_split as split
from .record import (ROOT, VERIFY, read, rows, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)
from .live_market_release import check_private

DOC = ROOT/'references/lc_evidence_live_route_split_20261225.json'
OUT = VERIFY/DOC.name
FILES = [*split.FILES,split.OUT,DOC,Path(__file__).resolve()]
ROUTES = split.prior.previous.ROUTES
DIR = ('down','up','free')


def restrict(route,direction):
    require(route in ROUTES and direction in DIR,'Single route and direction')
    # Late minus early for each of four routes and two ages; last column is extra months.
    D = np.eye(17)[8:16]-np.eye(17)[:8]
    selected = np.repeat(np.array(ROUTES)==route,2)
    A = np.vstack([D[~selected],-D[~selected]])
    if direction!='free':
        A = np.vstack([A,D[selected]*(1 if direction=='down' else -1)])
    return A


def calculate(study,v):
    split.validate(read(split.OUT))
    ledger,cases = [],[]
    for origin,group,scope,mode,data,cap,base in split.scenarios(study,v):
        if mode!='routes':
            continue
        for r in ROUTES:
            tag = dict(source=origin,group=group,scope=scope,route=r)
            answers = []
            for direction in DIR:
                ans = split.solve(data,cap,2,mode,'joint',restrict(r,direction))
                ledger.append(dict(**tag,direction=direction,**ans))
                answers.append(ans)
            ref = base[group,scope,mode,2]
            require(max(a['lower'] for a in answers)<=float(ref['upper'])+split.EPS
                    and answers[-1]['lower']<=min(a['upper'] for a in answers)+split.EPS,
                    'Single route relaxation')
            cases.append(dict(**tag,status=[a['status'] for a in answers],
                              floor_days30=[int(np.floor(300.*a['lower']))/10. for a in answers]))
    return dict(sha256_lf=fingerprints(FILES),checks=len(ledger),cases=cases),{'bounds.csv':ledger}


def validate(report):
    check_hashes(report,FILES)
    split.validate(read(split.OUT))
    for r,key in zip(report['cases'],product(split.SOURCES,split.src.GROUPS,split.prior.SCOPES,ROUTES),
                     strict=True):
        require((r['source'],r['group'],r['scope'],r['route'])==key,'Design order')
        st,d = r['status'],r['floor_days30']
        require(len(st)==len(d)==3 and all(z in split.prior.STATES and np.isfinite(x) and x>=0 and
                (z=='excluded' or x==0) for z,x in zip(st,d,strict=True)),'Screen and floors')
        require(d[-1]==min(d) and (st[-1]!='excluded' or 'possible' not in st),'Weak inequalities')
    require(report['checks']==3*len(report['cases'])==96,'Single-route tests')
    return report


def audit(study=None):
    validate(read(OUT))
    if study is not None:
        directory = study/'实据校核_20261225'
        require(not directory.resolve().is_relative_to(ROOT),'Authorized archive outside repository')
        for module,folder,n in [(split,'分期留存核',4),(None,'分线时变',3)]:
            result = read(OUT if module is None else split.OUT)
            check_private(directory,folder,read(DOC if module is None else split.DOC)['id'],result)
            detail = rows(directory/(folder+'A')/'bounds.csv',result['local_sha256']['bounds.csv'])
            require(len(detail)==result['checks'],'Detail count')
            for i,z in enumerate(result['cases']):
                batch = detail[i*n:(i+1)*n]
                key,order = ('direction',DIR) if n==3 else ('step',split.STEPS)
                require(tuple(a[key] for a in batch)==order and
                        all(str(z[k])==a[k] for a in batch for k in z if k not in ('status','floor_days30'))
                        and z['status']==[a['status'] for a in batch]
                        and z['floor_days30']==[int(np.floor(300*float(a['lower'])))/10 for a in batch],
                        'Published aggregation')
    return dict(checks=352,private='A and B verified' if study is not None else 'not requested')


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
