"""Continue each archived anchor pairing from h=60; never redraw a prefix."""
import argparse
from pathlib import Path

import numpy as np

from . import operating_report as prior
from .record import (check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

ir = prior.ir
FILES = [*prior.FILES,ir.OUT,Path(__file__).resolve()]
PLAN = dict(start=61,end=180,seed=202612205902,initial=1.,blocks=ir.PLAN['blocks'],
            models=ir.PLAN['models'],limit=ir.PLAN['limit'],settlement=ir.PLAN['settlement'],
            note='Second stage initiated after viewing h=60. Same paired anchor prefixes, '
                 'same independent innovations at future dates in both experiments.')


def draws():
    return np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['blocks'],PLAN['end']-60))


def replay(m,f,mod,x,last,tape):
    states,levels,raw,fail,slack,settlement = [],[],[],[],[],[]
    z,y,diagnostics = ir.step(m,f,mod,x)
    bridge = float(abs(z-last).max())
    require(bridge<1.e-12 and not any(r['reason'] for r in diagnostics),'Join at month 60')
    keys = sorted(diagnostics[0]['values'])
    for h,j in enumerate(tape,61):
        x = y[:,j]
        z,y,info = ir.step(m,f,mod,x)
        states.append(x)
        levels.append(z)
        for k,r in enumerate(info):
            if r['reason']:
                fail.append(dict(h=h,sign=k,**r))
            if not r['stop']:
                require(sorted(r['values'])==keys,'Incomplete residual')
        raw.append([[r['values'].get(k,np.nan) for k in keys] for r in info])
        slack.append([np.nan if r['stop'] else r['floor'] for r in info])
        settlement.extend([r['settlement'] for r in info if not r['stop']])
        if any(r['stop'] for r in info):
            break
    a = np.asarray(raw)
    s = np.asarray(slack)
    finite = a[np.isfinite(a)]
    values = s[np.isfinite(s)]
    audit = dict(bridge=bridge,failed=fail,attempted=int(s.size),requested=len(tape)*16,
                 peak=float(np.max(abs(finite))) if finite.size else None,
                 floor=float(np.min(values)) if values.size else None,
                 settlement=max(settlement,default=None))
    payload = dict(states=np.stack(states),levels=np.stack(levels),residuals=a,slack=s,keys=keys)
    return payload,audit


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['case'] in PLAN['models'] and v['signs']==draws().tolist(),
            'Design')
    parent = prior.validate(read(ir.OUT))['reports'][v['case']]
    require(parent['weights']==v['policy'] and len(v['blocks'])==16,'Lineage')
    ok = True
    for i,r in enumerate(v['blocks']):
        require(parent['states'][0]['packets'][i]==r['prefix'] and r['id']==i and
                r['attempted']<=r['requested']==1920 and r['bridge']<1.e-12,'Prefix')
        ok &= not r['failed']
        if not r['failed']:
            require(r['attempted']==1920 and r['floor']>0 and r['peak']<=PLAN['limit'] and
                    r['settlement']<=PLAN['settlement'],'Gate')
    require(v['passed']==ok,'Flag')
    return v


def run(base,e,name,out,resume):
    v = prior.validate(read(ir.OUT))
    require(v['passed'] and ir.PLAN['dates']==61,'Earlier gate')
    info = v['reports'][name]
    src = e/('改排响应' if name=='R116' else '产线响应')
    file = ir.core.files(base,e)[ir.core.PLAN['cases'].index(name)]
    m,f,mod = ir.core.policy(file,name)
    prior.checked_header(src,m,file,name)
    require(info['weights']==digest(file) and info['states'][0]['initial']==1.,'Anchor')
    meta = dict(case=name,plan=PLAN,policy=digest(file),signs=draws().tolist(),
                sha256_lf=fingerprints(FILES))
    if resume:
        require(read(out/'start.json')==meta and not (out/'audit.json').exists(),'Resume')
    else:
        private_directory(out)
        write_json(out/'start.json',meta)
    blocks = []
    for i,tape in enumerate(draws()):
        prefix = src/f'packet0_{i:02}.npz'
        require(digest(prefix)==info['states'][0]['packets'][i],'Prefix digest')
        dest = out/f'next{i:02}.npz'
        record = dest.with_suffix('.json')
        if not record.exists():
            with np.load(prefix,allow_pickle=False) as h:
                payload,r = replay(m,f,mod,h['states'][-1],h['levels'][-1],tape)
            with dest.open('xb') as stream:
                np.savez_compressed(stream,**payload)
            write_json(record,dict(id=i,prefix=digest(prefix),digest=digest(dest),**r))
        r = read(record)
        require(r['digest']==digest(dest) and r['prefix']==digest(prefix),'Tail digest')
        blocks.append(r)
        print(name,i,r['peak'],len(r['failed']),flush=True)
    report = dict(**meta,blocks=blocks,passed=all(not r['failed'] for r in blocks))
    return finish(out,validate(report),{})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['base','e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--name',choices=PLAN['models'],required=True)
    cli.add_argument('--resume',action='store_true')
    run(**vars(cli.parse_args()))
