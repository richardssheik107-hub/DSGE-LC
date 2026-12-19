"""Re-use the archived numerical derivatives and add a common extended stress grid."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from model.dsge.state import next_state
from . import carry_suffix as path, region_policy as policy
from .record import HERE,check_hashes,digest,fingerprints,private_directory,read,require,write_json

SCOPE = HERE/'stress_extend_scope.json'
PLAN = read(SCOPE)
FILES = list(dict.fromkeys([*path.FILES,*policy.FILES,SCOPE,Path(__file__).resolve()]))
fit = policy.fit


def inputs(m,lab):
    folder = lab/'持货路径'
    design = read(folder/'design.json')
    check_hashes(design,path.FILES)
    require(design['plan']==path.PLAN and design['policy']==path.run.PLAN['weights'] and
            all(r['eligible'] for r in design['rules']) and
            [r['ratio'] for r in design['rules']]==PLAN['arms'],'Source tapes')
    hashes,points,expansion = {},[],[]
    peak,nfail = 0.,0
    for mode,arm,g,pair,group,tape in path.jobs(design['rules']):
        if mode!='stress':
            continue
        tag = f'stress{arm:02d}_0_{g:04d}'
        p = folder/tag
        record = read(p/'audit.json')
        require(record['spec']==dict(tag=tag,kind=tag[:-5],group=g,seed=0,weights=design['policy'],
                code=digest(Path(path.__file__))) and record['history']==digest(p/'history.npz') and
                record['bad']==digest(p/'failures.json') and record['stats']['domain']==0,'Stress archive')
        hashes[tag] = digest(p/'audit.json')
        nfail += record['stats']['failed']
        peak = max(peak,record['stats']['peak'])
        if g%2:
            continue
        with np.load(p/'history.npz',allow_pickle=False) as src:
            require(np.array_equal(src['seq'],tape),'Original signs')
            cols = list(src['fields'])
            x = src['data'][:,[cols.index(f'state{i}') for i in range(m.ns)]].reshape(2,66,m.ns)
            for row in x:
                points.extend(row[np.asarray(PLAN['dates'])-3])
                for k in PLAN['expand']:
                    st = m.unpack_state(row[k-3])
                    z = path.s.frozen.unpack(m,m.controls(None,row[k-3:k-2]),0)
                    require(z.inventory==0.,'B regime')
                    for e in m.eps[::2]:
                        expansion.append(m.pack_state(next_state(st,z,e,m.p)))
    require(len(hashes)==112 and (len(points),len(expansion))==(3472,2688),'Prespecified blocks')
    return np.vstack([points,expansion]),dict(design=digest(folder/'design.json'),blocks=hashes,
            policy=design['policy'],training=12840,stress=len(points),expanded=len(expansion),
            prior_failed=nfail,prior_peak=peak)


def run(base,root,lab,out):
    tic = monotonic()
    sig = fingerprints(FILES)
    m,_ = policy.load(base,root)
    x,info = inputs(m,lab)
    print(x.shape,info['prior_failed'],flush=True)
    if not (out/'plan.json').exists():
        private_directory(out)
        write_json(out/'plan.json',dict(sha256_lf=sig,inputs=info))
    design = read(out/'plan.json')
    require(design==dict(sha256_lf=sig,inputs=info) and not (out/'index.json').exists(),'Grid drift')
    files = {}
    for i,rows in enumerate(np.array_split(x,32)):
        key = f'block{i:02d}.npz'
        if (out/(key+'.json')).is_file():
            stamp = digest(out/key)
            require(read(out/(key+'.json'))['hash']==stamp,'Restart')
        else:
            name,stamp = fit.nodes.sn.part((base,out,i,rows))
            require(key==name,'New block name')
            write_json(out/(key+'.json'),dict(hash=stamp))
        files[key] = stamp
        print(i,round(monotonic()-tic,1),flush=True)
    require(sig==fingerprints(FILES),'Grid code changed')
    write_json(out/'index.json',dict(**design,files=files))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base','root','lab','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    run(**vars(cli.parse_args()))
