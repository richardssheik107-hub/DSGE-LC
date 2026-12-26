"""#489. Restore shock support at the first decision after a measured balance."""
import argparse
from datetime import datetime
from pathlib import Path
from itertools import product
import numpy as np

from . import delivery_book_report as rr
from .record import (ROOT, VERIFY, read, require, digest, private_directory, fingerprints,
                     write_json)

b,tail = rr.b,rr.t0
s,ck = b.s,b.check
DOC = ROOT/'references/lc_evidence_delivery_arrival_20261226.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*rr.FILES,DOC,Path(__file__).resolve()]
H = 4


def setup(study,base,v,ix,mode):
    t,unused = b.construct(study,v,ix,mode,H)
    del unused
    rule = rr.position(t)
    data = {}
    stamp = {}
    for src,label,tag in [(b,'book',''),(tail,'tail','后段')]:
        archive = base/('交付树'+tag+'A')
        key = ix,mode,H
        dest,other = [base/('交付复核'+tag+k) for k in 'AB']
        sig = rr.replicas(dest,other,key)
        receipt,tables = rr.record(dest if v=='A' else other,archive,*key)
        require(receipt['scope']==label and sig['origin']==t.origin and sig['actual_rule']==rule and
                sig['timing_source']==t.artifact,'Original position and certificates')
        folder = b.group(archive,*key)
        full = read(folder/'index.json')
        require(full['sha256_lf']==fingerprints(src.FILES),'Seed controls')
        stamp[label] = receipt['index']
        for d,a in src.vintages(study,v).items():
            rec = full['calendar'][d]
            require(rec['target']==a and '0' in rec['keep'],'All neutral roots')
            name = rec['keep']['0']
            entry = next(r for r in full['attempts'] if r['path']==name)
            u = a['month']
            if u in data:
                require(u=='2025-12' and a['layer']==1 and data[u]['amount']==a['opening'] and
                        data[u]['first']==a['root'],'Same opening, different observation dates')
                data[u]['dates'].append(d)
            else:
                data[u] = dict(amount=a['opening'],first=a['root'],dates=[d],where=label,
                               path=name,seed=entry['artifact'],receipt=entry['audit'])
    require(len(data)==26 and sum(len(x['dates']) for x in data.values())==27,'Full calendar')
    t.stamp = dict(ix=ix,mode=mode,depth=H,actual_rule=rule,source=t.artifact,
                   origin=t.origin,seed_index=stamp,sha256_lf=fingerprints(FILES))
    return t,data


def reference(t,base,item):
    name = '交付树A' if item['where']=='book' else '交付树后段A'
    p = b.group(base/name,t.ix,t.mode,H)/item['path']
    require(digest(p/'audit.json')==item['receipt'] and digest(p/'solution.npz')==item['seed']
            and read(p/'audit.json')['passed'],'Immutable initial guess')
    with np.load(p/'solution.npz',allow_pickle=False) as f:
        return [f['v'+str(j)] for j in range(H+1)]


def root(t,cover,k,fraction):
    a = b.inherited(t,cover,0)
    require(k in range(16) and fraction in (.5,1.) and t.lam==1.,'Innovation')
    a[:4] += fraction*t.m.eps[k]*np.array(t.m.p.shock_scales)
    return a


def audit(t,x,v,cover,k,fraction):
    m = t.m
    origin = ck.timed.center(t)
    require(not origin[:4].any() and not origin[23:25].any(),'No inherited news or double counting')
    z = origin.copy()
    signs = list(product([-1.,1.],repeat=4))[k]
    z[:4] = fraction*np.array(signs)*np.array([m.primitive[0]*m.now,*m.primitive[1:]])
    z[18] = cover*m.c0.q-m.e*m.c0.commitment/m.loss
    maximum = dict(initial=ck.peak(t.s-x[0][0],t.s-z))
    minimum = {}
    last = len(v)-1
    require(last==H and len(x)==len(v),'Terminal layer')
    for j,(a,u) in enumerate(zip(x,v,strict=True)):
        require(a.shape==(8**j,27) and u.shape==(8**j,32),'Conditional tree')
        size = 80 if j<last else 768
        for start in range(0,len(a),size):
            stop = min(len(a),start+size)
            state,w = a[start:stop],u[start:stop]
            decision,errors,room,*_ = ck.credit.controls(t,state,w)
            ck.combine(maximum,errors)
            ck.combine(minimum,room,True)
            if j==last:
                ck.combine(maximum,ck.combined.leaf(t,state,w,decision))
            else:
                sl = slice(start*8,stop*8)
                errors,room = ck.parent(t,state,decision,x[j+1][sl],v[j+1][sl],j+1==last)
                ck.combine(maximum,errors)
                ck.combine(minimum,room,True)
    return dict(failed={key:u for key,u in maximum.items() if not u<=ck.threshold(key)},
                bad={key:u for key,u in minimum.items() if not u>0.},minimum=min(minimum.values()),
                raw=maximum['raw'],scaled=maximum['scaled'],initial=maximum['initial'],
                branches=16*(8**last-1)//7)


def test(t,x,v,cover,k,scale):
    records = []
    for h in (k,k-1):
        t.s = root(t,cover,h,scale)
        y = b.states(t,v)
        if h==k:
            for a,z in zip(x,y,strict=True):
                rr.close(a,z,1.e-11)
        else:
            for j,(a,z) in enumerate(zip(x,y,strict=True)):
                delta = np.zeros_like(a)
                delta[:,3] = 2.*scale*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                rr.close(a-z,delta,1.e-11)
        stats = audit(t,y,v,cover,h,scale)
        norm = t.measure(y,v)['limit']
        margins = s.d.margins(t,y,v)
        good = s.d.accepted(stats,norm) and all(not (w['nonpositive'] or w['over']) for w in margins)
        records.append(dict(sign=h,scan=stats,limit=norm,passed=bool(good),margins=margins))
    t.s = root(t,cover,k,scale)
    return records


def one(t,path,cover,k,f,seed,prior):
    private_directory(path)
    t.s = root(t,cover,k,f)
    row = dict(cover=cover,branch=k,scale=f,prior=prior,passed=False,**t.stamp)
    t.trace = []
    try:
        with np.errstate(all='raise',under='ignore'):
            x,v = t.correct(H,seed)
            row['artifact'] = s.deep.snapshot(path/'solution.npz',x,v)
            probes = test(t,x,v,cover,k,f)
            row.update(checks=probes,passed=all(r['passed'] for r in probes))
    except (ValueError,RuntimeWarning,ArithmeticError,np.linalg.LinAlgError,AssertionError) as exc:
        row.update(error=type(exc).__name__,info=str(exc)[:250])
    row['trace'] = t.trace
    write_json(path/'audit.json',row)
    print('trial',t.ix,t.mode,k,path.parent.name,path.name,row['passed'],len(t.trace),
          row.get('error',''),datetime.now().isoformat(),flush=True)
    return row,v if row['passed'] else None


def load(t,path,cover,k,f,prior,verify=False):
    r = read(path/'audit.json')
    require({i:r[i] for i in t.stamp}==t.stamp and
            (r['cover'],r['branch'],r['scale'],r['prior'])==(cover,k,f,prior),'Trial identity')
    t.s = root(t,cover,k,f)
    if r.get('artifact'):
        require(r['artifact']==digest(path/'solution.npz'),'Intact witness')
        with np.load(path/'solution.npz',allow_pickle=False) as a:
            u = [a['v'+str(j)] for j in range(H+1)]
            if verify and r.get('checks'):
                x = [a['x'+str(j)] for j in range(H+1)]
                stats = test(t,x,u,cover,k,f)
                require(stats==r['checks'] and all(z['passed'] for z in stats)==r['passed'] and
                        stats[0]['limit']==r['trace'][-1]['limit'],'Reconstructed trees')
        if r['passed']:
            require(all(z['passed'] for z in r['checks']) and len(r['checks'])==2,'Twins')
            return r,u
    require(not r['passed'],'Missing decision archive')
    return r,None


def group(archive,ix,mode,number):
    return b.group(archive,ix,mode,H)/('pair'+str(number))


def walk(t,data,base,archive,number,action,stop=None):
    require(number in range(8) and action in ('run','resume','verify','read'),'Run type')
    k = 2*number+1
    path = group(archive,t.ix,t.mode,number)
    require(not path.resolve().is_relative_to(ROOT) and (action!='run' or not path.exists()),
            'Separate private location')
    log,ledger = [],{}
    def attempt(name,f,seed,prior):
        p = path/u/name
        if action in ('read','verify') or (action=='resume' and (p/'audit.json').is_file()):
            r,v = load(t,p,a,k,f,prior,action=='verify')
        else:
            r,v = one(t,p,a,k,f,seed,prior)
        log.append(dict(month=u,attempt=name,passed=r['passed'],stamp=digest(p/'audit.json'),
                        artifact=r.get('artifact'),previous=prior))
        return v,r.get('artifact')

    current,guess,origin = None,None,None
    for i,u in enumerate(sorted(data,key=lambda y:(data[y]['amount'],y))):
        if stop and i>=stop:
            return None
        item = data[u]
        a = item['amount']
        warm = current is not None and a-current<=.10
        init = None if warm else reference(t,base,item)
        result,stamp = attempt('direct',1.,guess if warm else init,origin if warm else item['seed'])
        label = 'direct'
        if result is None:
            if init is None:
                init = reference(t,base,item)
            mid,code = attempt('half',.5,init,item['seed'])
            if mid is not None:
                label = 'retry'
                result,stamp = attempt(label,1.,mid,code)
        if result is not None:
            current,guess,origin = a,result,stamp
        ledger[u] = dict(attempt=label if result is not None else None,
                         dates=item['dates'],artifact=stamp if result is not None else None)
    summary = dict(**t.stamp,pair=number,events=log,ledger=ledger)
    if action in ('verify','read') or (path/'index.json').is_file():
        require(read(path/'index.json')==summary,'Frozen order and all witnesses')
    else:
        write_json(path/'index.json',summary)
    print(action,t.ix,t.mode,number,len(log),sum(bool(y['attempt']) for y in ledger.values()),
          datetime.now().isoformat(),flush=True)
    return summary


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('study','base','archive'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--ix',type=int,choices=b.P['timings'],required=True)
    p.add_argument('--mode',choices=b.P['positions'],required=True)
    p.add_argument('--pair',type=int,choices=range(8),nargs='+',required=True)
    p.add_argument('--action',choices=('run','resume','verify','read'),default='run')
    p.add_argument('--stop',type=int)
    args = p.parse_args()
    tree,info = setup(args.study,args.base,'B' if args.action=='verify' else 'A',args.ix,args.mode)
    for pair in args.pair:
        walk(tree,info,args.base,args.archive,pair,args.action,args.stop)
