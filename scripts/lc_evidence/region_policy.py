"""Freeze one common rule using strictly development evidence."""
import argparse
from pathlib import Path

import numpy as np

from . import region_compare as compare
from .record import HERE,private_directory,check_hashes,write_json,digest,fingerprints,read,require

fit = compare.fit
ck = fit.nodes.prev.ck
SPEC = HERE/'region_scope.json'
PLAN = read(SPEC)
FILES = [*compare.FILES,SPEC,Path(__file__).resolve()]


def freeze(base,root,candidates):
    hashes = fingerprints(FILES)
    scores = []
    seed = digest(root/'开发对照.npy')
    for name in candidates:
        folder = root/('核对_'+name)
        v = read(folder/'audit.json')
        check_hashes(v,compare.FILES)
        require(digest(folder/'errors.npy')==v['errors'] and v['design']==seed
                and v['step']==4 and v['variant']==name,'Development records')
        _,_,desc = fit.candidate(base,root,name,4)
        item = desc['steps'][3]
        require(item['training']['peak']==v['node_peak'] and item['development']['peak']==v['probe_peak']
                and v['extra']==fit.peaks(np.load(folder/'errors.npy',allow_pickle=False)),
                'Inconsistent scores')
        scores.append(dict(variant=name,dev_peak=max(v['node_peak'],v['probe_peak'],v['extra']['peak']),
                           fit=desc['steps'],additional=v['extra'],n=v['n'],ridge=desc['ridge']))
    winner = min(scores,key=lambda r:r['dev_peak'])
    variant = winner['variant']
    _,coef,desc = fit.candidate(base,root,variant,4)
    folder = private_directory(root/'统一冻结')
    with (folder/'weights.npy').open('xb') as f:
        np.save(f,coef,allow_pickle=False)
    require(hashes==fingerprints(FILES),'Changed code')
    rec = dict(plan=PLAN,sha256_lf=hashes,parent=desc['parent'],seed=seed,
               nodes=desc['inputs'],groups=read(root/'开发网格/index.json')['groups'],
               weights=digest(folder/'weights.npy'),winner=variant,development=scores,
               selection='Smallest maximum reduced residual across three development sets after four steps.',
               numpy=np.__version__,scipy=fit.scipy.__version__,economic_change=False)
    write_json(folder/'freeze.json',rec)
    print('Frozen',variant,rec['weights'],winner['dev_peak'])


def load(base,root):
    path = root/'统一冻结'
    info = read(path/'freeze.json')
    check_hashes(info,FILES)
    src,pol,_ = fit.nodes.sn.locations(base)
    require(info['plan']==PLAN and digest(path/'weights.npy')==info['weights'] and
            digest(pol/'policy.json')==info['parent'],'Policy integrity')
    a = np.load(path/'weights.npy',allow_pickle=False)
    m = fit.Region(fit.w.original(src,pol),a,info['winner'])
    require(np.isfinite(a).all() and m.branch_count==16 and np.all(m.prob==1/16)
            and list(m.p.shock_scales)==PLAN['scales'] and list(m.p.shock_persistence)==PLAN['persistence']
            and list(m.p.shock_names)==PLAN['mechanism']['responses'] and
            PLAN['raw']==ck.F.TOL==ck.sample.PLAN['tolerance']
            and PLAN['settlement']==ck.sample.PLAN['settlement'],'Law or tolerances')
    return m,info


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('base','root'):
        cli.add_argument('--'+flag,type=Path,required=True)
    cli.add_argument('--candidates',nargs='+',default=['R','B'])
    args=cli.parse_args()
    freeze(args.base,args.root,args.candidates)
