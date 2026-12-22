"""Out-of-sample transfer of the same numerical scheme to the two distinct-cost policies.

Run one stage at a time in a fresh process. No change to degrees, tolerances,
exposures, timing, training distribution, sample size or regression cutoff.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path

from . import feed_projected_tail as pt
from .record import require

pa,pr,fp = pt.pa,pt.pa.pr,pt.pa.fp
KEYS = [k for k in fp.a.fj.CASES if k.startswith('214_')]
FILES = [*pt.FILES,Path(__file__).resolve()]
STAGES = ['draw','fit','freeze','stress']
PLAN = dict(designs=KEYS,training=fp.PLAN['seed'],audit=202612236173,length=120,count=16,
            other_seeds=[202612236101,202612236102,pr.PLAN['seed'],fp.PLAN['seed'],*fp.PLAN['reserved']],
            purpose='Same basis and training shocks across costs. New holdout. Retain T6 failure.')


@contextmanager
def settings():
    """Bind experiment metadata only. All four numerical routines stay identical."""
    require(PLAN['audit'] not in PLAN['other_seeds'] and len(KEYS)==2,'Independent test')
    original = [(mod,mod.PLAN,mod.FILES) for mod in (fp,pr,pa,pt)]
    try:
        fp.PLAN = dict(fp.PLAN,cases=KEYS,reserved=[*fp.PLAN['reserved'],*PLAN['other_seeds'][:3]])
        pr.PLAN = dict(pr.PLAN,points=fp.PLAN,seed=PLAN['audit'],new_horizon=PLAN['length'],
                       new_paths=PLAN['count'])
        pa.PLAN = dict(pa.PLAN,projected=pr.PLAN)
        pt.PLAN = dict(pt.PLAN,base=pa.PLAN)
        for mod,_,files in original:
            mod.FILES = [*files,Path(__file__).resolve()]
        yield
    finally:
        for mod,plan,files in original:
            mod.PLAN,mod.FILES = plan,files


def run(root,key,stage):
    require(key in KEYS and stage in STAGES,'Known design and stage')
    lib,src,fit,check,tail = [root/p for p in ('原料随机','原料投影输入','原料投影政策','原料投影冻结','投影扩展')]
    with settings():
        if stage=='draw':
            fp.generate(lib,key,src/key)
        elif stage=='fit':
            pr.train(key,src,fit/key)
        elif stage=='freeze':
            pa.run(lib,src,fit,key,check/key)
        else:
            pt.run(root,key,tail/key)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--key',choices=KEYS,required=True)
    cli.add_argument('--stage',choices=STAGES,required=True)
    args = cli.parse_args()
    run(args.root,args.key,args.stage)
