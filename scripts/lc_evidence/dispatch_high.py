"""#636. Complete all opening shock pairs at one frozen high-cover anchor."""
import argparse
from pathlib import Path
from . import dispatch_six_release as release
from .record import ROOT, digest, read, require, fingerprints, write_json, private_directory

REG=ROOT/'references/lc_evidence_dispatch_high_20261228.json'
P=read(REG)
FILES=list(dict.fromkeys([*release.FILES,release.PUBLIC,REG,Path(__file__).resolve()]))
six=release.six


def prepare(base,root,pair,edition):
    arm=P['arm']
    require(type(pair) is int and pair in range(8) and arm=='both' and
            P['rule']==six.P['rule'] and not root.resolve().is_relative_to(ROOT) and
            not root.resolve().is_relative_to(base.resolve()),'Registered conditional experiment')
    t,get,days,origin=six.roll.obtain(base,root,arm,pair,edition)
    ref=root/'runs627'/arm/'rank0'
    root0=read(ref/'registration.json')
    require(root0['rank']==0 and root0['arm']==arm and root0['sha256_lf']==fingerprints(six.FILES)
            and six.signed(ref,root0)['passed'],'Same signed high-cover opening')
    pos=root0['position']
    _,inputs,_=six.solver.prepare(base,P['rule'],edition)
    require(six.order([inputs(d,0)[0]['cover'] for d in days])[0]==pos and
            days[pos]==root0['day'],'Preselected highest coverage')
    key,x,v,parent,seals=get(pos)
    require(key['sign']==2*pair+1 and parent is not None and
            read(root/'depth_review.json')['receipts'][arm+str(pair)]==origin,
            'Paired five-step incumbent')
    a,b=parent
    t.s=a[0][0].copy()
    with six.d5.model.installed(t,arm):
        four=six.d5.snapshot(t,x,v,key)
        five=six.d5.snapshot(t,a,b,key)
    if pair==0:
        require(five==root0['before'],'Same signed d5 parent at pair zero')
    head=dict(id=636,arm=arm,pair=pair,reference=digest(ref/'review.json'),
              origin=origin,seals=seals,sha256_lf=fingerprints(FILES),four=four,five=five)
    return t,key,b,head


def inspect(t,folder,key):
    trial=read(folder/'trial.json')
    require(('sha' in trial)!=('error' in trial),'Exactly one numerical result')
    six.trace(trial)
    result=dict(trial=digest(folder/'trial.json'),kernel=digest(folder/'kernel.json'))
    if 'error' in trial:
        return dict(result,passed=False,error=trial['error'])
    x,v=six.load(folder/'tree.npz',trial['sha'])
    checks=six.solver.screen.verify(t,x,v,key)
    ok=release.review.check_pair(checks,key['sign']//2,six.EDGES)
    for z in checks:
        release.margins_check(z)
    require(checks[0]['limit']==trial['trace'][-1]['limit'],'Independent terminal norm')
    return dict(result,checks=checks,passed=ok,after=six.d5.snapshot(t,x,v,key) if ok else None)


def run(base,root,pair,action,workers):
    require(pair in range(1,8) and action in ('run','verify'),'New registered pairs only')
    verify=action=='verify'
    t,key,seed,head=prepare(base,root,pair,'B' if verify else 'A')
    folder=root/'runs636'/f'pair{pair}'
    require(folder.resolve()==root.resolve()/'runs636'/f'pair{pair}','Independent pair directory')
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',head)
    require(read(folder/'registration.json')==head,'Same registered pair')
    with six.d5.model.installed(t,P['arm']):
        if not verify and not (folder/'trial.json').exists():
            with six.parallel.installed(t,base,P['arm'],workers) as counts:
                six.correct(t,folder,seed)
            write_json(folder/'kernel.json',dict(workers=workers,counts=counts))
        del seed
        record=inspect(t,folder,key)
    require(head['sha256_lf']==fingerprints(FILES),'Same program')
    if not verify and not (folder/'audit.json').exists():
        write_json(folder/'audit.json',record)
    require(record==read(folder/'audit.json'),'Replayed every signed dynamic and terminal layer')
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',dict(edition='B',source=digest(folder/'registration.json'),
                       audit=digest(folder/'audit.json'),passed=record['passed']))
        six.signed(folder,head)
    print(pair,action,record['passed'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('base','root'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--action',choices=('run','verify'),required=True)
    parser.add_argument('--pair',type=int,choices=range(1,8),required=True)
    parser.add_argument('--workers',type=int,default=6)
    run(**vars(parser.parse_args()))
