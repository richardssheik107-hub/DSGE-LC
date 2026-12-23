"""Contiguous mica constraints and a separate hard ceiling on owned SC receipts."""
import argparse
from pathlib import Path
import numpy as np

from . import operating_tree as ot, extension_read as er, stock_ladder as sl
from .record import digest, fingerprints, private_directory, read, require, write_json

FILES = list(dict.fromkeys([*ot.FILES,*er.FILES,er.OUT,*sl.FILES,sl.OUT,Path(__file__).resolve()]))
PLAN = dict(roles=ot.parent.PLAN['roles'],signs=[0,14],limits=ot.parent.PLAN['limits'],
            cases={'baseline':[0,0.,None,0.],'loss1':[1,.15,None,0.],'loss2':[2,.15,None,0.],
                   'loss3':[3,.15,None,0.],'cap3':[3,0.,.99,0.],'joint3':[3,.15,.99,0.],
                   'tight3':[3,.20,.95,0.],'stock02':[0,0.,None,.02],'stock04':[0,0.,None,.04]},
            horizon=3,probe=er.audit.PROBE,tail='Original G6 from date 3',rounds=[8,4],
            note='Synthetic calendar known before date 0. Limit relative to steady owned ore, '
                 'independent of toll supplies. No receipt rescheduling beyond existing reserve decisions. '
                 'The two inherited stocks have zero offset. No history is re-estimated.')


def calendar(tag):
    d,a,b,_ = PLAN['cases'][tag]
    return [(a,b)]*d+[(0.,None)]*(PLAN['horizon']-d)


def state(m,tag,sign):
    x = ot.parent.exp.setup(m,'base',sign)[0][None]
    x[0,18] += PLAN['cases'][tag][3]*m.c0.q
    return x


def initial(src,role,sign):
    label = f'{role}_{sign}'
    path = src/'延长A'/label/'receding.npz'
    signature = read(er.OUT)['records'][label]['controls']
    require(signature==digest(path),'Unchanged baseline')
    with np.load(path,allow_pickle=False) as raw:
        return np.split(raw['base_known'],[1,9]),signature


def solve(root,src,out,role,sign):
    private_directory(out)
    base,signature = initial(src,role,sign)
    m,f = ot.c.load(root,PLAN['roles'][role])
    cheap,guess = [ot.rule(m,ot.c.tangent_policy(m,f,degree=k)) for k in [3,2]]
    tail = ot.rule(m,f)
    saved = {}
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),role=role,sign=sign,base=signature,cases={})
    for tag in PLAN['cases']:
        if tag=='baseline':
            saved[tag] = np.vstack(base)
            result['cases'][tag] = dict(inherited=True)
            continue
        x = state(m,tag,sign)
        case = calendar(tag)
        levels,prep = ot.improve(m,cheap,guess,x,case,base,PLAN['rounds'][0])
        levels,log = ot.improve(m,tail,guess,x,case,levels,PLAN['rounds'][1],1.e-10,1.e-8)
        saved[tag] = np.vstack(levels)
        result['cases'][tag] = dict(inherited=False,preparation=prep,trace=log)
        print(role,sign,tag,len(prep),len(log),max(log[-1]['raw']),flush=True)
    path = out/'duration.npz'
    with path.open('xb') as stream:
        np.savez(stream,**saved)
    result['policy'] = digest(path)
    write_json(out/'solve.json',result)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','src','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--role',choices=PLAN['roles'],required=True)
    cli.add_argument('--sign',type=int,choices=PLAN['signs'],required=True)
    cfg = cli.parse_args()
    solve(cfg.root,cfg.src,cfg.out/f'{cfg.role}_{cfg.sign}',cfg.role,cfg.sign)
