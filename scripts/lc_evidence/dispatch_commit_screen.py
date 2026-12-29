"""#790. Preserve every address, independently certify both LP formulations and replay nonlinear terms."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import (dispatch_commit_outer as outer, dispatch_commit_solver as solver,
               dispatch_commit_exact as exact)
from .record import ROOT, read, require, write_json, digest, fingerprints


REG = outer.REG
cap = outer.market
pair = cap.pair
DAYS = pair.DAYS
FILES = list(dict.fromkeys([*outer.FILES,*exact.FILES,Path(solver.__file__).resolve(),
                            Path(__file__).resolve()]))
ARMS = ((True,False),(False,True),(True,True))
CASES = ('owner','buyer','joint')
NAMES = ('base',*CASES)
canonical = cap.canonical


def signature():
    p = read(REG)
    require(p['id']==790 and len(DAYS)==20 and p['precision']==dict(
        accept=outer.TOL,market=.01,lp=solver.TOL) and solver.TOL==1.e-9 and outer.TOL==1.e-8,
        'Original timing, gate and bound')
    return canonical(fingerprints(FILES))


def item(arr,i):
    return {k:u[i] for k,u in arr.items()}


def sources(lab,edition):
    proof = read(cap.PUBLIC)
    cap.verify(proof)
    physical = read(pair.PUBLIC)
    pair.verify(physical)
    flags = read(lab/'carry761'/f'details{edition}.json')
    old = read(lab/'pair759'/f'masks{edition}.json')
    require(canonical(flags)==proof['private_sha'] and pair.one.canonical(old)==physical['private_sha']
            and physical['totals']['installed_free']['paths']==13824,'Original pair references')
    price = pair.data.prior.prior.forecast.load(lab.parent.parent,edition)
    require(tuple(price['dates'])==cap.CAL,'Same observed months')
    obs = pair.one.get_panel(lab,edition)
    levels = [v for _,v,_ in pair.one.stock.src.load(lab/'absorption726')]
    market = dict(cap.source.load(lab,edition))
    result = {}
    for (d,z),(q,a) in zip(outer.inputs.load(lab,edition),pair.data.load(lab,edition),strict=True):
        i = cap.CAL.index(d)
        require(d==q and d not in result and np.array(old[d][3]).all(),'Same unrestricted support')
        f = market[d]
        cap.aligned(f,a['first'],a['second'])
        status = np.array([r['code'] for r in flags[d]]).reshape(-1,8,8)
        result[d] = (z,a,pair.observations(obs,levels,d),f,price['actual'][i:i+2],status)
    require(tuple(result)==DAYS and sum(len(v[0]['P']) for v in result.values())==216
            and sum(int((v[-1]>0).sum()) for v in result.values())==6343,'All paired paths')
    return result


def original(z,s):
    identity = outer.order.identity(z)
    a = exact.exact(z,s,z['Q1'],z['flex1'],z['Q2'][s],z['flex2'][s])
    require(a['flow_ok'] and a['owner_ok'] and a['buyer_ok']
            and abs(a['xi']-identity['xi'])<=1.e-10 and abs(a['g_parent']-z['E18'])<=1.e-10
            and abs(np.asarray(a['g_first'])-z['E181']).max()<=1.e-10,'Direct D conditions')


def calculate(raw,r,s,plan,both,band,ed):
    owner,buyer = both
    rows = outer.stack(plan,owner,buyer,band)
    passed,w,stats = solver.solve(rows,ed)
    out = dict(ok=bool(passed),quality=stats)
    if passed:
        base = np.r_[w[:outer.D-1],1.]
        a = plan['balance']
        q1,f1,q2,f2 = (raw['Q']*(a[name]@base) for name in ('q1','f1','q2','f2'))
        o = exact.exact(raw,s,q1,f1,q2,f2)
        require(np.isfinite([o['xi'],o['g_error']]).all(),'Complete nonlinear certificate')
        out['actual'] = o
    r.append(w)
    return out


def one(entry,i,s,t,ed):
    z,panel,box,prices,targets,known = entry
    f,h = (item(panel[tag],i) for tag in ('first','second'))
    a = item(z,i)
    original(a,s)
    window = cap.box_rows(item(prices,8*i+s),targets,t)
    plan = outer.outer(a,f,h,s,t,box,window)
    proofs,results = [],[]
    for band in (False,True):
        accepted = not band or bool(known[i,s,t]>0)
        record = dict(base=accepted)
        for name,both in zip(CASES,ARMS,strict=True):
            if not accepted:
                continue
            if band and not results[0][name]['ok']:
                record[name] = dict(ok=False,subset='without_log')
            elif name=='joint' and not (record['owner']['ok'] and record['buyer']['ok']):
                record[name] = dict(ok=False,subset='individual')
            else:
                record[name] = calculate(a,proofs,s,plan,both,band,ed)
        results.append(record)
    return dict(address=[i,s,t],near=plan['uncertain'],rows=results),proofs


def pattern(a):
    return [[v['base']]+[v.get(k,{}).get('ok',False) for k in CASES] for v in a['rows']]


def store(path,a):
    if not path.exists():
        write_json(path,a)
    require(read(path)==a,'Same saved record')


def run(lab,edition,lane):
    path = lab/'commit790'
    require(path.resolve()==path and not path.is_relative_to(ROOT) and lane in range(8)
            and edition in ('A','B'),'Authorized local LP certificates')
    sig = signature()
    inputs = sources(lab,edition)
    start = perf_counter()
    for d,entry in inputs.items():
        directory = path/d
        directory.mkdir(parents=True,exist_ok=True)
        p = directory/f'{edition}{lane}.json'
        cert = p.with_suffix('.npz')
        ids = [(i,s,t) for i in range(lane,len(entry[0]['Q']),8) for s in range(8) for t in range(8)]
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
            values = np.concatenate(proof)
            ends = np.cumsum([len(w) for w in proof])
            if not cert.exists():
                with cert.open('xb') as stream:
                    np.savez_compressed(stream,values=values,ends=ends)
            with np.load(cert,allow_pickle=False) as a:
                require(np.array_equal(a['values'],values) and np.array_equal(a['ends'],ends),
                        'Identical compressed certificates')
            store(p,dict(id=790,source=sig,edition=edition,lane=lane,date=d,
                         proof=digest(cert),data=out))
        b = read(p)
        require(b['source']==sig and b['proof']==digest(cert)
                and [tuple(r['address']) for r in b['data']]==ids,'Complete lane')
        if edition=='B':
            old = read(directory/f'A{lane}.json')
            require(old['source']==sig and all(pattern(a)==pattern(v)
                    for a,v in zip(old['data'],b['data'],strict=True)),'Two-sided decisions agree')
        print(edition,lane,d,len(ids),round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    cli.add_argument('--lane',type=int,choices=range(8),required=True)
    run(**vars(cli.parse_args()))
