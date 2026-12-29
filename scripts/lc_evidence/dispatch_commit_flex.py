"""#791. Lift the off-history freeze on 56 later dispatch decisions, all other terms common."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_commit_joint as mod, dispatch_commit_distance as distance
from .record import ROOT, read, digest, fingerprints, require


old = mod.old
REG = mod.REG
TOL = old.solver.TOL
FILES = list(dict.fromkeys([*mod.FILES,Path(distance.__file__).resolve(),Path(__file__).resolve()]))


def signature():
    spec = read(REG)
    require(spec['id']==791 and spec['tolerance']==dict(gate=1.e-8,lp=TOL,band=.01),
            'Off-history release and lower bound')
    return old.canonical(fingerprints(FILES))


def inputs(lab,edition):
    public = read(mod.prior.PUBLIC)
    mod.prior.verified(public)
    proof = lab/'commit790'/'manifest.json'
    require(digest(proof)==public['archive'],'Original P0 and P1 margins')
    archived = read(proof)['decisions']
    ledger = old.sources(lab,edition)
    return {k:(v,np.array(archived[k]['flags'],dtype=bool)) for k,v in ledger.items()}


def one(entry,i,s,t,edition):
    (raw,panel,box,prices,targets,known),flags = entry
    previous = flags[:,:,i,s,t]
    require(previous[0,0] and previous[1,0]==(known[i,s,t]>0),'Original physical status')
    record = dict(address=[i,s,t],cases=[])
    proofs = []
    z = old.item(raw,i)
    b = None
    for k in range(2):
        base,owner,_,joint = previous[k]
        if not base:
            record['cases'].append(dict(code='physical'))
            continue
        if joint:
            record['cases'].append(dict(code='prior'))
            continue
        if k and record['cases'][0]['code']=='owner':
            record['cases'].append(dict(code='owner',subset=True))
            continue
        if b is None:
            f,h = [old.item(panel[w],i) for w in ('first','second')]
            bands = old.cap.box_rows(old.item(prices,8*i+s),targets,t)
            b = mod.bundle(z,f,h,s,t,box,bands)
        data = {}
        if not owner:
            rows = mod.constraints(b,bool(k),False)
            ok,w,stats = old.solver.solve(rows,edition)
            data['holding'] = stats
            proofs.append(w)
            if not ok:
                record['cases'].append(dict(data,code='owner'))
                continue
        if k and record['cases'][0]['code']=='joint':
            record['cases'].append(dict(data,code='joint',subset=True))
            continue
        rows = mod.constraints(b,bool(k),True)
        ok,w,stats = old.solver.solve(rows,edition)
        proofs.append(w)
        data['coupled'] = stats
        if not ok:
            record['cases'].append(dict(data,code='joint'))
            continue
        system,c = mod.objective(b,rows)
        val,x,y,quality = distance.minimum(system,c,edition)
        proofs.extend([x,y])
        old_h = np.r_[x[:mod.D-1],1.]
        movement = b['other']@old_h
        require(abs(np.mean(abs(movement))-val)<=TOL and val>=-TOL,
                'Absolute changes on the 56 original shipments')
        test = mod.nonlinear(z,b['system'],x)
        record['cases'].append(dict(data,code='open',value=val,minimum=quality,actual=test))
    return record,proofs


def confirm(first,second):
    require(first['address']==second['address'] and len(first['cases'])==len(second['cases'])==2,
            'One declared address')
    for a,b in zip(first['cases'],second['cases']):
        require(a['code']==b['code'] and
                abs(a.get('value',0.)-b.get('value',0.))<=TOL,'Matched decisions and lower bound')
    return True


def run(lab,edition,lane):
    path = lab/'flex791_verified'
    require(path.resolve()==path and not path.is_relative_to(ROOT) and lane in range(8)
            and edition in ('A','B'),'Authorized local LP certificates')
    sig = signature()
    all_data = inputs(lab,edition)
    start = perf_counter()
    for d,entry in all_data.items():
        directory = path/d
        directory.mkdir(parents=True,exist_ok=True)
        p = directory/f'{edition}{lane}.json'
        cert = p.with_suffix('.npz')
        ids = [(i,s,t) for i in range(lane,len(entry[0][0]['Q']),8) for s in range(8) for t in range(8)]
        if not p.exists():
            out = []
            proof = []
            for i,s,t in ids:
                try:
                    item,weights = one(entry,i,s,t,edition)
                except Exception:
                    print('Uncertified',edition,lane,d,i,s,t,flush=True)
                    raise
                out.append(item)
                proof.extend(weights)
            require(sig==signature(),'Identical frozen scripts')
            values = np.concatenate(proof) if proof else np.empty(0)
            ends = np.cumsum([len(w) for w in proof])
            if not cert.exists():
                with cert.open('xb') as stream:
                    np.savez_compressed(stream,values=values,ends=ends)
            with np.load(cert,allow_pickle=False) as a:
                require(np.array_equal(a['values'],values) and np.array_equal(a['ends'],ends),
                        'Identical compressed certificates')
            old.store(p,dict(id=791,source=sig,edition=edition,lane=lane,date=d,
                         proof=digest(cert),data=out))
        b = read(p)
        require(b['source']==sig and b['proof']==digest(cert)
                and [tuple(r['address']) for r in b['data']]==ids,'Complete lane')
        if edition=='B':
            baseline = read(directory/f'A{lane}.json')
            require(baseline['source']==sig and all(confirm(a,v)
                    for a,v in zip(baseline['data'],b['data'],strict=True)),'Two-sided decisions agree')
        print(edition,lane,d,len(ids),round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    cli.add_argument('--lane',type=int,choices=range(8),required=True)
    run(**vars(cli.parse_args()))
