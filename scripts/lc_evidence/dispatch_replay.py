"""Ordered authorized replay. Defaults to a dry run. Does not fetch private inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from .record import ROOT, read, require


def plan(base,out):
    rules=read(ROOT/'references/lc_evidence_dispatch_20261227.json')
    start=['--base',base]
    p4=out/'runs607'
    pg=out/'runs611'
    args=['--base',base,'--root',out]
    def both(module,params):
        for mode in ('run','verify'):
            yield module,[*params,'--action',mode]
    for arm in rules['arms']:
        for rule in rules['rules']:
            key=['--arm',arm,'--rule',rule]
            for lane in range(4):
                yield from both('solve605',start+['--dest',p4,*key,'--lane',lane])
            yield 'market605',start+['--dest',p4,'--out',out/'score608',*key]
    yield 'receipts',start+['--dest',p4,'--out',out/'census607.json']
    for rule in rules['rules']:
        for arm in ('quarter','half'):
            key=['--arm',arm,'--rule',rule]
            for lane in range(4):
                yield from both('guard_solve',start+['--root',p4,'--dest',pg,*key,'--lane',lane])
            yield 'market605',start+['--dest',pg,'--out',out/'score612','--predecessor',p4,*key]
        for lane in range(4):
            yield from both('opening',start+['--root',p4,'--old',pg,'--dest',out/'runs620',
                                          '--rule',rule,'--lane',lane])
    yield 'opening_review',args+['--out',out/'census620.json']
    for rule in rules['rules']:
        yield 'hull',args+['--rule',rule,'--out',out/'hull617'/(rule+'.json')]
    yield 'pool',['--root',out,'--out',out/'pool625.json']
    for arm in ('identity','both'):
        for j in range(8):
            yield from both('depth',start+['--root',p4,'--dest',out/'runs613full',
                                           '--arm',arm,'--pair',j])
    yield 'depth_review',args+['--out',out/'depth_review.json']
    for arm in ('identity','both'):
        for j in range(8):
            yield from both('roll',args+['--dest',out/'runs618','--arm',arm,'--pair',j])
        for pos in range(7):
            yield from both('long',args+['--dest',out/'runs619','--arm',arm,'--position',pos])
        yield from both('seed',args+['--arm',arm])
    yield 'roll_review',['--root',out,'--out',out/'roll_review.json']
    yield 'renewal',args+['--out',out/'renewal622.json']


def environment():
    return dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                NUMEXPR_NUM_THREADS='1',BLIS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')


def invoke(entries,execute):
    for module,args in entries:
        cmd=[sys.executable,'-B','-X','utf8','-W','error','-u','-m',
             'scripts.lc_evidence.dispatch_'+module,*map(str,args)]
        print(subprocess.list2cmdline(cmd),flush=True)
        if execute:
            subprocess.run(cmd,cwd=ROOT,env=environment(),check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--execute',action='store_true')
    a=cli.parse_args()
    base,out=a.base.resolve(),a.out.resolve()
    require(base.parent==out.parent and base!=out and not out.is_relative_to(ROOT),
            'New sibling outside checkout')
    if a.execute:
        require((base/'前期载荷571').is_dir() and (base/'载荷核查572').is_dir(),
                'Signed parent required')
        out.mkdir(exist_ok=False)
    invoke(plan(base,out),a.execute)
