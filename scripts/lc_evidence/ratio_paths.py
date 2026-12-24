"""Run the same independent audits with the ratio-based policy on every call."""
import argparse
from types import SimpleNamespace
import importlib.util
from pathlib import Path

from . import joint_paths as jp, ratio_project as rp
from .record import require

FILES = list(dict.fromkeys([*rp.FILES,*jp.FILES,Path(__file__).resolve()]))
DESIGNS = dict(jp.DESIGNS,fresh=[16,120,202612250003],reference=[16,120,jp.ext.PLAN['seed']])
PLAN = dict(jp.PLAN,designs=DESIGNS,training=rp.PLAN,
            starts=dict(jp.PLAN['starts'],fresh=jp.PLAN['starts']['first'],
                        reference=jp.PLAN['starts']['first']))


def location(root,s,label,design):
    return root/'ratio_paths'/f's{s}_{label}'/design


def driver():
    # An isolated instance keeps both the old path hashes and the new origin explicit.
    spec = importlib.util.spec_from_file_location(__package__+'._ratio_paths',jp.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.jp,engine.FILES,engine.location = SimpleNamespace(PLAN=rp.PLAN['base'],load=rp.load),FILES,location
    engine.PLAN,engine.DESIGNS = PLAN,DESIGNS
    new_tape = engine.tape
    engine.tape = lambda design: jp.ext.tape() if design=='reference' else new_tape(design)
    require((engine.tape('first')==jp.tape('first')).all(),'Paired audit')
    return engine


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('base','old','root'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--s',type=int,choices=jp.ja.FACTORS,required=True)
    p.add_argument('--label',choices=jp.ja.LABELS,required=True)
    p.add_argument('--design',choices=DESIGNS,required=True)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    driver().run(a.base,a.old,a.root,a.s,a.label,a.design,a.resume)
