"""#733–734. Double replay of signed forecast scores, plans and release clocks."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_forecast_inputs as src, dispatch_forecast_score as scores, dispatch_production_errors as prod
from .dispatch_renew_release import canonical
from .record import ROOT, fingerprints, read, write_json, require

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_forecast_20261229.json'
FILES=list(dict.fromkeys([*src.FILES,*scores.FILES,*prod.FILES,Path(src.opening.__file__).resolve(),
                          Path(__file__).with_name('dispatch_renew_release.py'),Path(__file__).resolve()]))


def signature():
    return canonical(fingerprints(FILES))


def information(d):
    records = [d['clock'][m] for m in d['dates']]
    def audit(seq):
        return dict(n=len(seq), dated=[sum(r['actual'][i] is not None for r in seq) for i in range(4)],
                    plan_confirmed=sum(r['plan_public'] is not None for r in seq),
                    plan_before_score=sum(r['plan_public'] is not None and r['plan_public'] < r['score_day']
                                          for r in seq),
                    printed_before_score=sum(r['plan_printed'] < r['score_day'] for r in seq),
                    plan_before_month=sum(r['plan_public'] is not None and r['plan_public'] < r['month_start']
                                          for r in seq))
    return dict(full=audit(records), early=audit(records[:8]), later=audit(records[8:]))


def verify(data):
    require(set(data)=={'experiments','source','forecast','production','information'}
            and data['experiments']==[733,734] and data['source']==signature()
            and read(prod.REG)['id']==734 and read(prod.REG)['source']==733, 'Signed studies')
    scores.check(data['forecast'])
    prod.check(data['production'])
    info = data['information']
    for k, n in (('full',22), ('early',8), ('later',14)):
        r=info[k]
        require(r['n']==n and 0<=r['plan_before_score']<=r['plan_confirmed']<=n
                and 0<=r['plan_before_month']<=r['plan_confirmed'] and 0<=r['printed_before_score']<=n
                and len(r['dated'])==4 and all(type(i) is int and 0<=i<=n for i in r['dated']),
                'Dated outcome coverage')
    for k,val in info['full'].items():
        np.testing.assert_array_equal(val,np.asarray(info['early'][k])+np.asarray(info['later'][k]))
    whole=data['forecast']['full']
    for rule,rmse,hits in (('model','d_rmse','d_hits'), ('simple','announcement_rmse','plan_hits')):
        require(abs(whole[rule]['rmse'][1]-data['production']['all'][rmse])<1.e-10
                and abs(22*whole[rule]['direction'][1]-data['production']['all'][hits])<1.e-10,
                'Same output metric in both studies')
    return canonical(data)


def project(study,edition):
    stamp=signature()
    d=src.load(study,edition)
    print('Authenticated original branches and clocks',edition,flush=True)
    body=dict(experiments=[733,734],source=stamp,forecast=scores.calculate(d),
              production=prod.calculate(d),information=information(d))
    verify(body)
    return dict(summary=body,seals=d['sha256'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--edition',choices=['A','B'])
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    require(len(set(map(bool,(args.study,args.out,args.edition))))==1
            and (not args.publish or args.edition=='B'),'All private arguments or portable validation')
    if not args.study:
        print('Validated aggregate',verify(read(PUBLIC)))
        return
    require(not args.out.resolve().is_relative_to(ROOT),'Private signed files outside working tree')
    data=project(args.study,args.edition)
    path=args.out/(args.edition+'.json')
    if not path.exists():
        write_json(path,data)
    require(read(path)==data,'Original edition unchanged')
    if args.edition=='B':
        require(data==read(args.out/'A.json'),'Identical independent A/B evidence')
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC,data['summary'])
        if PUBLIC.exists():
            require(data['summary']==read(PUBLIC),'Same aggregate as private edition')
    print('Replayed',canonical(data['summary']))


if __name__=='__main__':
    main()
