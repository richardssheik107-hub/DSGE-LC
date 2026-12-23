"""Disk-only valuation, full endogenous positions and full 16 x 16 post-event audit."""
import argparse
from pathlib import Path
import numpy as np

from . import contingent_solve as experiment, contingent_audit as ca
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

c = experiment.c
OUT = VERIFY/'lc_evidence_contingent_read_20261223.json'
FILES = list(dict.fromkeys([*experiment.FILES,*ca.FILES,Path(__file__).resolve()]))
METRICS = ['spot','forward','q','inv','c','j','planned','physical','toll','q_sc','q_mica',
           'q_salt','a_mica','temporary_mica','rush','use','gap','standby','fee',
           'expected_spot','premium','basis','position_I','position_D','opening']
PLAN = dict(solve=experiment.PLAN,metrics=METRICS,labels=list(experiment.GRID),scope=
            'One period of transitory availability or early dispatch, then ordinary G6. '
            'Check the full period-one policy against all period-two branches. '
            'No concatenation, residual repair, or sign deletion.')


def read_frozen(path,role):
    rec = read(path/'solve.json')
    check_hashes(rec,experiment.FILES)
    require(rec['role']==role and rec['key']==PLAN['solve']['roles'][role] and
            rec['plan']==PLAN['solve'] and rec['event_policy']==digest(path/'policy.npz'),
            'Frozen event controls')
    with np.load(path/'policy.npz',allow_pickle=False) as f:
        require(f.files==PLAN['labels'],'Cases')
        return rec,{k:f[k] for k in f.files}


def stats(z,first,info):
    return dict(**{k:float(z[k][0]) for k in METRICS[:13]},
                temporary_mica=float(z['temporary'][0,1]),rush=float(z['hurry'][0]),
                use=float(info['window_used'][0]),gap=float(z['rush_gap'][0]),
                standby=float(z['standby_cost'][0]),fee=float(z['fee'][0]),
                expected_spot=first['forecast'],premium=first['premium'],basis=first['basis'],
                position_I=float(z['h'][0,0]),position_D=float(z['h'][0,1]),
                opening=float(z['raw_start'][0,1]))


def repeat_controls(m,f,state,indices):
    """Only the decision rule ignores the collateral coordinate. Recover every balance separately."""
    arr = state.reshape(-1,m.ns)
    unique,back = np.unique(indices,return_inverse=True)
    require(np.array_equal(unique,np.arange(len(unique))),'Branch index')
    ids = np.unique(indices,return_index=True)[1]
    mask = np.arange(m.ns)!=3
    require(np.array_equal(arr[:,mask],arr[ids][back][:,mask]),'All noncollateral coordinates')
    vals = [f.adjusted(arr[ix]) for ix in np.array_split(ids,max(1,len(ids)//16))]
    y,h,err = [np.vstack(v)[back] for v in zip(*vals,strict=True)]
    out = m.recover(arr,y,h)
    out['settlement_error'] = abs(err).max(1)
    return out


def audited(m,x,z,y,w):
    # Do not extrapolate a nonpositive-consumption solution into a pass.
    # The canonical evaluator deliberately refuses this domain. Preserve its
    # reason and the reduced equations, without asserting an original FOC result.
    try:
        return ca.audit(m,x,z,y,w)
    except ValueError as exc:
        if 'domain violated' not in str(exc):
            raise
        parent = ca.detail(m,x,z)
        child = ca.detail(m,y.reshape(-1,m.ns),w)
        raw = c.equations(m,x,z,w,False)
        result = []
        for i in range(len(x)):
            sl = slice(16*i,16*(i+1))
            forecast = float(m.prob@w['spot'][sl])
            fwd = float(z['forward'][i])
            cash = float(z['spot'][i])
            low = min(parent['floor'][i],child['floor'][sl].min())
            error = max(abs(raw[i]).max(),parent['peak'][i],child['peak'][sl].max())
            require(low<=0. or error>1.e-8,'Unexplained domain stop')
            result.append(dict(binding='domain_stop',raw=raw[i].tolist(),
                reason=str(exc),peak=float(error),floor=float(low),forecast=forecast,
                premium=forecast-fwd,basis=fwd-cash,
                settlement=float(max(z['settlement_error'][i],np.max(w['settlement_error'][sl])))))
        return result


def attach(m,f,y,one):
    flat = y.reshape(-1,m.ns)
    future = m.successors(flat,one)
    require(future.shape==(32,16,27),'Settlement pair')
    group = ((np.arange(32)%16//2)[:,None]*8+np.arange(16)[None,:]//2).ravel()
    leaf = repeat_controls(m,f,future,group)
    checks = audited(m,flat,one,future,leaf)
    return future,checks


def accepted(v):
    a,b = PLAN['solve']['limits']
    return max(v['current'],v['following'])<=a and v['slack']>0 and v['settlement']<=b


def run(root,role,solve,out):
    private_directory(out)
    report,arrays = read_frozen(solve,role)
    m,f = c.load(root,report['key'])
    record = dict(plan=PLAN,sha256_lf=fingerprints(FILES),role=role,solve=digest(solve/'solve.json'),
                  policy=report['event_policy'],cases={})
    points,raw,states = [],[],[]
    for name,values in arrays.items():
        signs = experiment.signs(name)
        require(values.shape==(len(signs)//2,26),'All dated equilibria')
        for j,v in enumerate(values):
            indexes = signs[2*j:2*j+2]
            block = [experiment.setup(m,name,i) for i in indexes]
            x = np.stack([b[0] for b in block])
            z = c.recover(m,x,*c.control(m,np.repeat(v[None],2,0)),*block[0][1:])
            y = m.successors(x,z)
            one = repeat_controls(m,f,y,np.arange(32)%16//2)
            here = audited(m,x,z,y,one)
            book = ca.detail(m,x,z)
            future,both = attach(m,f,y,one)
            require(len(both)==32 and len(here)==2,'Complete tree')
            moment = stats(z,here[0],book)
            for index,trial in zip(indexes,here,strict=True):
                checks = both[index%2*16:index%2*16+16]
                peak = max(checks,key=lambda g:g['peak'])
                summary = dict(case=name,sign=index,current=trial['peak'],following=peak['peak'],
                    slack=min(g['floor'] for g in [trial,*checks]),
                    settlement=max(abs(g['settlement']) for g in [trial,*checks]),
                    domain=trial['binding']=='domain_stop' or any(d['binding']=='domain_stop' for d in checks),
                    binding=peak['binding'],critical=checks.index(peak),**moment)
                summary.update(valid=accepted(summary))
                points.append(summary)
            for h,t in enumerate(here):
                raw.append(dict(case=name,initial=indexes[h],node=-1,**t))
            for i,t in enumerate(both):
                raw.append(dict(case=name,initial=indexes[i//16],node=i%16,**t))
            states.append(dict(case=name,initial=indexes,current=x.tolist(),controls=v.tolist(),
                               after=y.tolist(),children=future.tolist()))
        parts = [r for r in points if r['case']==name]
        record['cases'][name] = summarize(parts)
        print(role,name,sum(t['valid'] for t in parts),len(parts),max(t['following'] for t in parts),
              flush=True)
    write_json(out/'raw.json',raw)
    write_json(out/'state.json',states)
    record['raw'] = {k:digest(out/k) for k in ['raw.json','state.json']}
    return finish(out,record,{'outcomes.csv':points})


def summarize(items):
    n = len(items)
    x = np.array([[r[k] for k in METRICS] for r in items])
    return dict(n=n,domain=sum(r['domain'] for r in items),accepted=sum(bool(r['valid']) for r in items),
                failures=[int(r['sign']) for r in items if not r['valid']],
                root=max(r['current'] for r in items),child=max(r['following'] for r in items),
                lowest=min(r['slack'] for r in items),settlement=max(r['settlement'] for r in items),
                rush=sum(r['gap']>0. for r in items),reserve=sum(r['standby']>0. for r in items),
                mean=x.mean(0).tolist(),low=x.min(0).tolist(),high=x.max(0).tolist(),
                worst=max(items,key=lambda v:v['following'])['binding'])


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['results'])==list(PLAN['solve']['roles']),'Roles')
    for role,rec in v['results'].items():
        check_hashes(rec,FILES)
        require(rec['plan']==PLAN and rec['role']==role and list(rec['cases'])==PLAN['labels'],'Cases')
        for name,r in rec['cases'].items():
            signs = experiment.signs(name)
            n = r['n']
            require(n==len(signs) and n==r['accepted']+len(r['failures']) and
                    len(set(r['failures']))==len(r['failures']) and set(r['failures'])<=set(signs) and
                    min(r['rush'],r['reserve'])>=0 and max(r['rush'],r['reserve'])<=n,'Counts')
            require((r['accepted']==n)==accepted(dict(current=r['root'],following=r['child'],
                    settlement=r['settlement'],slack=r['lowest'])),'Limits')
            lo,mid,hi = map(np.array,[r['low'],r['mean'],r['high']])
            require(lo.shape==mid.shape==hi.shape==(len(METRICS),) and
                    np.all((lo<=mid+1.e-13)&(hi>=mid-1.e-13)),'Untrimmed levels')
            a = dict(zip(METRICS,mid,strict=True))
            close(a['basis'],a['forward']-a['spot'],1.e-11)
            close(a['premium'],a['expected_spot']-a['forward'],1.e-11)
            close(a['q'],a['q_sc']+a['q_mica']+a['q_salt'],1.e-11)
    return v


def collect(folder):
    results = {}
    for role in PLAN['solve']['roles']:
        d = folder/role
        rec = read(d/'audit.json')
        require(all(digest(d/k)==h for k,h in {**rec['raw'],**rec['local_sha256']}.items()),'Output')
        results[role] = rec
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),results=results))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path)
    cli.add_argument('--solve',type=Path)
    cli.add_argument('--role',choices=PLAN['solve']['roles'])
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    cfg = cli.parse_args()
    if cfg.publish:
        write_json(OUT,collect(cfg.out))
    else:
        run(cfg.root,cfg.role,cfg.solve,cfg.out/cfg.role)
