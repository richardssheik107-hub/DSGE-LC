"""All six projected-ratio variants, paired with ordinary paths on both tapes."""
import argparse
from pathlib import Path

from . import joint_comparison as jc
from .record import VERIFY, read, require, write_json

OUT = VERIFY/'lc_evidence_ratio_joint_20261225.json'
DESIGNS = ('first','long')
FILES = [*jc.FILES,*map(jc.certificate,DESIGNS),jc.certificate('ratio'),Path(__file__).resolve()]
CASES = [('ratio',s,label,d) for d in DESIGNS for _,s,label,_ in jc.groups(d)]


def validate(v):
    jc.validate(v,CASES,FILES)
    old = [jc.validate(read(jc.certificate(d)),jc.groups(d)) for d in DESIGNS]
    ref = jc.validate(read(jc.certificate('ratio')),jc.groups('ratio'))
    require(v['cases'][0]==ref['cases'][0] and all(a['observed']==v['observed'] for a in old),
            'Previous R6 anchor or market envelope')
    for u,r in zip([row for a in old for row in a['cases']],v['cases'],strict=True):
        require(all(u[k]==r[k] for k in ('s','label','design','points','paths','policy','k','h','link'))
                and u['correction']!=r['correction'] and u['ratio'] is None and
                len(r['ratio'])==64,'Matched economic policy')
    for a,b in zip(v['cases'][:6],v['cases'][6:],strict=True):
        require(all(a[k]==b[k] for k in ('policy','correction','ratio','training','metadata')),
                'Changed rule between lengths')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','old','root','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(jc.compare(a.base,a.old,a.root,CASES,a.out,FILES))
    for u in v['cases']:
        print(u['s'],u['label'],u['design'],u['complete'],u['failures'],u['first'],u['peak'],
              u['market']['criteria'])
    if a.publish:
        write_json(OUT,v)
