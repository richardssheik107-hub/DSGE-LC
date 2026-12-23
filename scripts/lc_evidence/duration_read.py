"""Replay frozen operating calendars with a physical cap and a shadow-price check."""
import argparse
from pathlib import Path

import numpy as np

from . import duration_solve as ds
from .record import (VERIFY, check_hashes, close, digest, fingerprints, private_directory,
                     read, require, write_json)

ot,ea = ds.ot,ds.er.audit
fa,ca = ea.fa,ea.ca
OUT = VERIFY/'lc_evidence_duration_read_20261223.json'
FILES = [*ds.FILES,Path(__file__).resolve()]
PLAN = dict(solve=ds.PLAN,counts=ea.COUNTS,
            scope='Full dynamics up to month 2. All 4096 month 3 ledgers, eight fixed month 3 '
                  'Euler checks and their 128 successors. Unmodified G6 from month 3.')
FIELDS = ['spot','forward','q','inv','planned','hurry','rush_gap','q_sc','q_mica','q_salt',
          'toll','a_mica','temporary_mica','c','j','basis','physical']


def receipt_errors(buy,pressure,k,cap):
    slack = cap-buy
    # Stationarity and dual feasibility with nonnegative multiplier.
    mu = np.maximum(pressure-k*(buy-1.),0.)
    return dict(arrival_foc_sc=pressure-k*(buy-1.)-mu,arrival_excess_sc=np.minimum(slack,0.),
                arrival_dual_sc=np.minimum(mu,0.),arrival_product_sc=slack*mu,
                arrival_choice_sc=buy-np.minimum(1.+pressure/k,cap))


def detail(m,x,z,cap):
    book = ca.detail(m,x,z)
    if cap is not None:
        e = book['errors']
        e.update(receipt_errors(z['raw_buy'][:,0],z['raw_rho'][:,0],m.kR,cap))
        book['error'] = np.maximum.reduce([abs(v) for k,v in e.items()
                                          if not k.startswith(('E33.', 'E38.'))])
        book['peak'] = np.maximum.reduce([abs(v) for v in e.values()])
    return book


def summary(rr):
    r = max(rr,key=lambda z:z['peak'])
    return dict(n=len(rr),peak=r['peak'],critical=rr.index(r),binding=r['binding'],
                slack=min(v['floor'] for v in rr),cash=max(v['settlement'] for v in rr),
                failed=[i for i,v in enumerate(rr) if
                        not ea.accepted(v['peak'],v['floor'],v['settlement'])])


def levels(m,x,z,cap,reports):
    v = ea.levels(m,x,z)
    coeff = z['raw_rho'][:,0]-m.kR*(z['raw_buy'][:,0]-1.)
    mult = np.maximum(coeff,0.) if cap is not None else np.zeros_like(coeff)
    ans = {k:float(v[k].mean()) for k in FIELDS}
    ans.update(on_rush=int((v['rush_gap']>0.).sum()),temp=int((v['temporary_mica']>0.).sum()),
               rationed=int((mult>1.e-12).sum()),mu=float(mult.mean()),
               premium=float(np.mean([r['premium'] for r in reports])),
               expected=float(np.mean([r['forecast'] for r in reports])))
    for i,kind in enumerate(['sc','mica']):
        for name,key in [('buy','raw_buy'),('start','raw_start'),('end','raw_end'),('use','raw_use')]:
            ans[name+'_'+kind] = float(np.mean(z[key][:,i]))
        ans['toll_'+kind] = float(np.mean(z['toll_'+kind]))
    return ans


def replay(m,f,tag,sign,v):
    require(v.shape==(73,26) and np.isfinite(v).all(),'Tree')
    start = ds.state(m,tag,sign)
    span,loss,cap,stock = ds.PLAN['cases'][tag]
    close(start[0,18],m.base[18]+stock*m.c0.q,1.e-14)
    states,z,books,ys = [start],[],[],[]
    for t in range(3):
        x = states[t]
        idx = ea.groups(t)
        ids = np.unique(idx,return_index=True)[1]
        mask = np.arange(m.ns)!=3
        require(np.array_equal(x[:,mask],x[ids[idx]][:,mask]),'Collapsed state mismatch')
        u = ot.operation(m,ds.calendar(tag),t,x,v[idx+(0,1,9)[t]])
        load = [0.,loss if t<span else 0.,0.]
        require(np.all(u['availability']==m.usable*(1.-np.array(load))) and
                np.all(u['window']==0.),'Physical inputs')
        z.append(u)
        books.append(detail(m,x,u,cap if t<span else None))
        ys.append(m.successors(x,u))
        states.append(ys[t].reshape(-1,m.ns))
    z.append(ot.old.repeat_controls(m,f,states[3],ea.groups(3)))
    books.append(fa.detail(m,states[3],z[3]))
    raw,metrics = {},[]
    for t in range(3):
        rr = list(fa.branches(m,states[t],z[t],ys[t],z[t+1],books[t],books[t+1]))
        raw['t'+str(t)] = rr
        metrics.append(levels(m,states[t],z[t],cap if t<span else None,rr))
    raw['t3'] = ea.static(books[3],z[3])
    ids = ea.PROBE
    xp = states[3][ids]
    p = {k:a[ids] for k,a in z[3].items()}
    y = m.successors(xp,p)
    states.append(y.reshape(-1,m.ns))
    zz = ot.old.repeat_controls(m,f,y,np.arange(len(states[-1]))//2)
    last = fa.detail(m,states[-1],zz)
    raw['probes'] = list(fa.branches(m,xp,p,y,zz,fa.detail(m,xp,p),last))
    raw['t4'] = ea.static(last,zz)
    groups = {k:summary(a) for k,a in raw.items()}
    result = dict(groups=groups,passed=all(not g['failed'] for g in groups.values()),levels=metrics)
    return result,dict(nodes=[x.tolist() for x in states],raw=raw)


def run(root,src,out,role,sign):
    key = f'{role}_{sign}'
    path,folder = src/key,out/key
    private_directory(folder)
    source = read(path/'solve.json')
    check_hashes(source,ds.FILES)
    require(source['plan']==ds.PLAN and source['policy']==digest(path/'duration.npz') and
            source['role']==role and source['sign']==sign,'Input')
    m,f = ot.c.load(root,ds.PLAN['roles'][role])
    fa.check_model(m)
    rec = dict(plan=PLAN,sha256_lf=fingerprints(FILES),role=role,sign=sign,
               solve=digest(path/'solve.json'),policy=source['policy'],archive={},cases={})
    with np.load(path/'duration.npz',allow_pickle=False) as data:
        require(data.files==list(ds.PLAN['cases']),'Coverage')
        for tag in data.files:
            result,raw = replay(m,f,tag,sign,data[tag])
            rec['cases'][tag] = result
            name = tag+'.json'
            write_json(folder/name,raw)
            rec['archive'][name] = digest(folder/name)
            print(key,tag,result['passed'],[g['peak'] for g in result['groups'].values()],flush=True)
    write_json(folder/'audit.json',rec)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['jobs'])==ds.er.names(),'Jobs')
    for key,item in v['jobs'].items():
        check_hashes(item,FILES)
        require(key==f"{item['role']}_{item['sign']}" and item['plan']==PLAN and
                list(item['cases'])==list(ds.PLAN['cases']),'Fixed cases')
        for tag,d in item['cases'].items():
            n,loss,cap,s = ds.PLAN['cases'][tag]
            groups = d['groups']
            require(list(groups)==list(ea.COUNTS) and len(d['levels'])==3 and
                    d['passed']==all(not r['failed'] for r in groups.values()),'Untrimmed')
            for t,r in groups.items():
                require(r['n']==ea.COUNTS[t] and r['critical'] in range(r['n']) and
                        sorted(set(r['failed']))==r['failed'] and set(r['failed'])<=set(range(r['n']))
                        and (not r['failed'])==ea.accepted(r['peak'],r['slack'],r['cash']),'Original gates')
            for t,a in enumerate(d['levels']):
                close(a['q'],sum(a['q_'+k] for k in fa.ROUTES),1.e-12)
                close(a['premium'],a['expected']-a['forward'],1.e-12)
                close(a['basis'],a['forward']-a['spot'],1.e-12)
                require(0<=a['rationed']<=16**t and a['mu']>=0. and
                        (a['buy_sc']<=cap+1.e-12 if t<n and cap is not None else a['mu']==0.),'Quota')
                for line in ('sc','mica'):
                    close(a['end_'+line],a['start_'+line]+a['buy_'+line]-a['use_'+line],1.e-12)
                    close(a['start_'+line],d['levels'][t-1]['end_'+line] if t else 0.,1.e-12)
                if t:
                    close(a['spot'],d['levels'][t-1]['expected'],1.e-12)
    return v


def collect(out):
    rec = dict(plan=PLAN,sha256_lf=fingerprints(FILES),jobs={})
    for key in ds.er.names():
        r = read(out/key/'audit.json')
        require(all(digest(out/key/k)==h for k,h in r['archive'].items()),'Node archive')
        rec['jobs'][key] = r
    return validate(rec)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','src','out'):
        p.add_argument('--'+k,type=Path,required=k=='out')
    p.add_argument('--role',choices=ds.PLAN['roles'])
    p.add_argument('--sign',type=int,choices=ds.PLAN['signs'])
    p.add_argument('--publish',action='store_true')
    arg = p.parse_args()
    if arg.publish:
        write_json(OUT,collect(arg.out))
    else:
        run(arg.root,arg.src,arg.out,arg.role,arg.sign)
