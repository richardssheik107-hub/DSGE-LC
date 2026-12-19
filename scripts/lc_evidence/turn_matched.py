"""Matched economic sensitivity to the numerical update. First full B replicate, no resampling."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

from . import turn_replay as replay
from .record import check_hashes,digest,fingerprints,private_directory,read,require,write_json

FILES = [*replay.FILES,Path(__file__).resolve()]
path,st = replay.path,replay.st
SEED = path.PLAN['seeds'][0]
PLAN = dict(seed=SEED,version='d7802efef26af78447fad8e543d14d37d96920eb1f5c4804f1378be1a8df63fe',
    purpose='Post hoc matched B vs D. One whole first balanced 256-pair cohort with 7 starts; exact same exogenous history and calendar for each comparison. Not independent evidence for B. Full nonlinear D replay. Preserve all failures; no summaries of selected survivors. Compare all six correlation windows and P,Q,I,F,C,J levels, raw slack and timing. No changes to equilibrium or tolerances.')


def tasks():
    for mode,k,pair,group,tape in path.streams():
        if mode!='strata' or group:
            continue
        for arm in range(7):
            yield 'paired',arm,k,pair,SEED,tape[:1]


def init(base,lab,out,sig):
    require(fingerprints(FILES)==sig,'Source')
    replay.init(base,lab,lab/'转向重解/验证',fingerprints(replay.FILES))
    replay.folder = out
    st.sig = digest(Path(__file__))


def run(base,lab,out,workers):
    source = lab/'转向重解/验证/design.json'
    sig = fingerprints(FILES)
    start = datetime.now().astimezone().isoformat()
    a = read(source)
    check_hashes(a,replay.FILES)
    require(a['weights']==PLAN['version'] and SEED==202612201001,'Fixed D and first B panel')
    rec = dict(sha256_lf=sig,source=digest(source),plan=PLAN)
    if not (out/'design.json').exists():
        private_directory(out)
        write_json(out/'design.json',rec)
    require(rec==read(out/'design.json') and not (out/'index.json').exists(),'Only same checkpoint')
    blocks = {}
    with ProcessPoolExecutor(workers,initializer=init,initargs=(base,lab,out,sig)) as pool:
        for tag,stats in pool.map(replay.work,tasks()):
            blocks[tag] = stats
            if len(blocks)%256==0:
                print(tag,len(blocks),datetime.now().isoformat(),flush=True)
    n = sum(v['stats']['n'] for v in blocks.values())
    failed = sum(v['stats']['failed'] for v in blocks.values())
    require(len(blocks)==1792 and n==118272 and sig==fingerprints(FILES),'Panel size')
    write_json(out/'index.json',dict(parts=blocks,design=digest(out/'design.json'),n=n,failed=failed,
                                      start=start,end=datetime.now().astimezone().isoformat()))
    print(n,failed,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('base','lab','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=10)
    run(**vars(p.parse_args()))
