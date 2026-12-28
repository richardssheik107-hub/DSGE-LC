"""#660. Test level identities before averaging the second-period outcomes."""
import argparse
from pathlib import Path
from . import dispatch_flow_replay as audit
from .record import ROOT, read, write_json, fingerprints, require
REG=ROOT/'references/lc_evidence_dispatch_flow_replay_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_flow_replay_20261228.json'
FILES=list(dict.fromkeys([*audit.FILES, REG, Path(__file__).resolve()]))
hash_object=audit.trace.dist.clock.timing.prior.hash_object


def signature():
    return hash_object(fingerprints(FILES))


def project(base,root):
    stamp=signature()
    require(not root.resolve().is_relative_to(ROOT),'Private storage')
    info=audit.verify(base,root,*audit.trace.load(root))
    data=dict(id=660,source=stamp,summary=info)
    verify(data)
    return data


def verify(data):
    audit.trace.verify(read(audit.trace.PUBLIC))
    s=data['summary']
    require(read(REG)['id']==data['id']==660 and data['source']==signature() and
            set(s)=={'arms','months','trees','roots','children','error'} and
            s['arms']==8 and s['months']==22 and s['trees']==8*22*8 and
            s['roots']==8*(21*64+512) and s['children']==16*s['roots'] and
            0<=s['error']<=audit.trace.EPS,'Complete comparison before reduction')
    return hash_object(data)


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
