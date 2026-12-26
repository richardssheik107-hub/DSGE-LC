"""#528: change only opening saleable stock relative to the signed survey runs."""
import argparse
from pathlib import Path
import numpy as np
from . import delivery_horizon_signs as horizon, delivery_parent_optimum as opt
from .record import ROOT, digest, fingerprints, private_directory, read, require, write_json

a,b = horizon.a,horizon.b
DOC = ROOT/'references/lc_evidence_delivery_anchor_signs_20261226.json'
FILES = list(dict.fromkeys([*horizon.FILES,*opt.FILES,DOC,Path(__file__).resolve()]))


def measure(v):
    y = np.asarray(v)
    require(y.ndim==2 and y.shape in ((64,7),(512,7)) and np.isfinite(y).all(),'All parents and children')
    a.rr.close(y[:,4]-y[:,5],y[:,6],1.e-11)
    return dict(n=len(y),mean=y.mean(0).tolist(),down=(y < -1.e-10).sum(0).tolist(),
                up=(y > 1.e-10).sum(0).tolist())


def collect(t,cover,entries):
    require(len(entries)==8,'No missing root pair')
    controls,initial,levels = [],[],[[],[]]
    for j,(x,v) in enumerate(entries):
        for k in (2*j,2*j+1):
            state = a.root(t,cover,k,1.)
            a.rr.close(state[4:],t.center[4:],1.e-11)
            initial.append(state)
            controls.append(v[0][0])
        for layer,bands in enumerate(levels):
            bands.append(horizon.contrast._outcomes(t,x,v,layer))
    return dict(prior=opt.necessary(t,np.array(initial),np.array(controls)),
                layers=[measure(np.vstack(z)) for z in levels])


def experiment(study,base,dest,ix,mode,action):
    require(not dest.resolve().is_relative_to(ROOT) and dest.resolve().is_relative_to(base.resolve())
            and read(DOC)['id']==528,'Separate private controls')
    folder = dest/f'i{ix}_{mode}'
    phase = action in ('run','resume')
    verify = action=='verify'
    edition = 'B' if verify else 'A'
    require(action!='run' or not folder.exists(),'New run')
    t,info = a.setup(study,base,edition,ix,mode)
    cover = b.inventory_anchor(t)
    a.rr.close(b.inherited(t,cover,0),t.center,1.e-11)
    src = b.group(base/'交付树A',ix,mode,4)
    neutral = read(src/'index.json')['attempts'][0]
    old,init = b.read_trial(t,src/'base',cover,0,t.origin,verify)
    require(old['passed'] and neutral['path']=='base' and neutral['artifact']==old['artifact']
            and digest(src/'base'/'audit.json')==neutral['audit'],'Signed #480 center')
    stamp = fingerprints(FILES)
    proof = horizon.certificate(t,base)
    t.stamp.update(control=528,sha256_lf=stamp,candidate=old['artifact'])
    runs = []
    for depth in (4,5):
        t.depth = depth
        roots,events = [],[]
        for j in range(8):
            k = 2*j+1
            y = folder/f'd4/pair{j}'
            if depth==4 and phase and not (action=='resume' and (y/'audit.json').exists()):
                rec,v = a.one(t,y,cover,k,1.,[z.copy() for z in init],old['artifact'])
            else:
                rec,v = a.load(t,y,cover,k,1.,old['artifact'],depth==4 and verify)
            if depth==5:
                parent = (b.states(t,v),v,rec['artifact']) if v is not None else None
                y = folder/f'd5/pair{j}'
                identity = dict(control=528,branch=k,ix=ix,mode=mode,amount=cover,depth=5,
                                sha256_lf=stamp,prior=digest(folder/f'd4/pair{j}/audit.json'),
                                policy=t.artifact,leaf_check=proof,dates=[])
                if phase and not (action=='resume' and (y/'audit.json').exists()):
                    rec = horizon.trial(t,y,identity,parent)
                else:
                    rec,_ = horizon.replay(t,y,identity,parent,verify)
                    if rec['passed']:
                        with np.load(y/'solution.npz',allow_pickle=False) as z:
                            v = [z['v'+str(i)] for i in range(6)]
            if not phase and rec['passed']:
                t.s = a.root(t,cover,k,1.)
                roots.append((b.states(t,v),v))
            if rec['passed']:
                require([u['sign'] for u in rec['checks']]==[k,k-1] and
                        all(u['passed'] for u in rec['checks']),'Two collateral twins')
            events.append(dict(receipt=digest(y/'audit.json'),pair=j,passed=rec['passed'],
                               branches=sum(u['scan']['branches'] for u in rec['checks']) if rec['passed'] else 0))
            print(action,ix,mode,depth,j,rec['passed'],flush=True)
        report = collect(t,cover,roots) if len(roots)==8 else None
        runs.append(dict(depth=depth,events=events,report=report))
    require(fingerprints(FILES)==stamp,'Solver or rules changed')
    if not phase:
        note = dict(id=528,ix=ix,mode=mode,cover=cover,runs=runs,sha256_lf=stamp,
                    high=sum(row['amount']>cover for row in info.values()),
                    low=sum(row['amount']<cover for row in info.values()))
        write_json(folder/('replay'+edition+'.json'),note)
        if verify:
            require(read(folder/'replayA.json')==read(folder/'replayB.json'),'Separate replays differ')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('study','base','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--action',choices=('run','resume','read','verify'),required=True)
    experiment(**vars(cli.parse_args()))
