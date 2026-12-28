"""#706. Compare the fixed target to D and isolate the gains from choosing h."""
import argparse
from pathlib import Path
from . import dispatch_booking_market as choice, dispatch_appointment_release as prior
from .record import ROOT, read, require, write_json

REG=ROOT/'references/lc_evidence_dispatch_appointment_market_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_appointment_market_20261228.json'
FILES=list(dict.fromkeys([*choice.FILES,choice.PUBLIC,*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve()]))


def verify(body):
    chosen=read(choice.PUBLIC)
    choice.verify(chosen)
    require(chosen['diagnostics']['D']==body['diagnostics']['D'] and
            body['chosen_vs_fixed']==choice.compare(chosen,'candidate',body,'candidate'),
            'Same original decision tree and both fixed-control tests')
    return choice.check(body,prior,705,FILES,REG)


def project(base,root):
    chosen=read(choice.PUBLIC)
    choice.verify(chosen)
    result=choice.aggregate(base,root,prior,705,FILES)
    result['chosen_vs_fixed']=choice.compare(chosen,'candidate',result,'candidate')
    verify(result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
