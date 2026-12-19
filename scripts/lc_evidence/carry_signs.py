"""Repeat the three-date extension for the complete 25% sign quartet from 35c."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from . import carry_tree_check as audit
from .record import check_hashes, digest, fingerprints, private_directory, read, require

t = audit.t
d, c = t.d, t.c
PLAN = dict(draws=d.PLAN['draws'], ratio=.25, timing=t.PLAN['label'],
            purpose='Include all four shocks, including the one two-date success. '
                    'Known two-date failures were at E35 on the continuation. '
                    'Test identical preassigned inventory and one extra decision date.')
FILES = [*audit.FILES, Path(__file__).resolve()]


def start(m, prior, idx, draw):
    key = d.name(draw, PLAN['ratio'])
    r = read(prior/key)
    check_hashes(r,c.FILES)
    require(idx['files'][key]==digest(prior/key) and r['draw']==draw and r['ratio']==PLAN['ratio'] and
            r['target'] and r['controls'][t.K]>0, 'Two-date signed root')
    u = np.array(r['controls'])
    x, _ = c.s.initial(m, draw)
    joint = c.Joint(m,x,r['ratio']*m.c0.q)
    require(t.peak(joint(u))<=c.PLAN['target'], 'Replayed controls')
    head,y = c.split(u)
    require(t.peak(y[::2]-y[1::2])<1e-8,'Collateral symmetry')
    _, first, b = joint.top(u)
    second = m.successors(first,b)[::2,::2].reshape(-1,m.ns)
    leaf = np.vstack([d.normalize(m, second[j:j+t.B]) for j in range(0,len(second),t.B)])
    seed = np.vstack([head, np.c_[np.vstack([y[::2],leaf]),np.zeros(t.B+t.B*t.B)]])
    return key, x, seed


def run(base, root, source, prior, out, mode):
    m, meta = d.header(base,root,source)
    verify = mode=='audit'
    sig = fingerprints(FILES)
    idx = read(prior/'index.json')
    check_hashes(idx,FILES if verify else c.FILES)
    require(meta['policy']==idx['policy'],'B identity')
    dest = private_directory(out)
    files = {}
    stamp = monotonic()
    for draw in PLAN['draws']:
        name = d.name(draw,PLAN['ratio'])
        row = dict(draw=draw,ratio=PLAN['ratio'],policy=meta['policy'],sha256_lf=sig)
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                if verify:
                    row['solution'] = digest(prior/name)
                    case = read(prior/name)
                    check_hashes(case,FILES)
                    require(case['draw']==draw and case['ratio']==PLAN['ratio'] and
                            idx['files'][name]==row['solution'],'Shift pairing')
                    row.update(audit.check(m,case))
                else:
                    row['seed'] = idx['files'][name]
                    _, x, u = start(m,prior,idx,draw)
                    row.update(t.regime(m,x,PLAN['ratio']*m.c0.q,t.active_set(True,[False]*t.B),u))
        except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError) as ex:
            row.update(error=str(ex))
            row['passed' if verify else 'target'] = False
        d.dump(dest/name,row)
        files[name] = digest(dest/name)
        print(name,round(monotonic()-stamp,2),row.get('passed' if verify else 'target'),row.get('error'),
              row.get('failures'),flush=True)
    require(sig==fingerprints(FILES),'Input drift')
    rec = dict(sha256_lf=sig,plan=PLAN,policy=meta['policy'],files=files)
    rec['solves' if verify else 'initial'] = digest(prior/'index.json')
    d.dump(dest/'index.json',rec)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','root','source','prior','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--mode',choices=('solve','audit'),required=True)
    run(**vars(p.parse_args()))
