"""Independent real-valued accounts, kernel and raw residuals for the event experiment."""
import argparse
from pathlib import Path
from types import FunctionType

import numpy as np
from model.dsge import residuals as rr

from . import emp_event as ev, emp_event_ledger as ledger
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

FILES = list(dict.fromkeys([*ev.FILES,*ledger.FILES,Path(__file__).resolve()]))
PLAN = ev.PLAN
a = ledger.audit
OUT = VERIFY/'lc_evidence_emp_event_20261225.json'


def codes(eps):
    """Map six signs one-to-one to four labels for the legacy kernel validator.

    Magnitudes on the last two labels encode extra bits, never economic draws.
    The state transition explicitly decodes the original signs. The first
    component used in the order news audit is unchanged.
    """
    require(eps.shape==(16,4) and np.all(abs(eps)==1)
            and len(np.unique(eps,axis=0))==16,'Original support')
    pairs = np.repeat(np.array([[-1,-1],[-1,1],[1,-1],[1,1]]),16,axis=0)
    eps = np.tile(eps,(4,1)).astype(float)
    eps[:,2:] *= 1.+(pairs>0)
    require(np.array_equal(np.sign(abs(eps[:,2:])-1.5),pairs)
            and len(np.unique(eps,axis=0))==64,'Joint support')
    return eps


def joint(m):
    # All other raw branch checks and domain checks are left in the original evaluator.
    def kernel(p):
        pairs = list(rr.kernel(p))
        require(all(q==1./16 for q,e in pairs),'Uniform base')
        return [(1./64,v) for v in codes(np.array([e for q,e in pairs]))]

    def decoded(s,c,tag,p):
        return rr.next_state(s,c,np.sign(tag),p)

    evaluator = FunctionType(rr.evaluate.__code__,dict(rr.evaluate.__globals__,
                   kernel=kernel,next_state=decoded),argdefs=rr.evaluate.__defaults__)
    checker = FunctionType(a.branches.__code__,dict(a.branches.__globals__,evaluate=evaluator))
    enlarged = object.__new__(type(m))
    enlarged.__dict__.update(vars(m))
    enlarged.eps = codes(m.eps)
    enlarged.prob = np.full(64,1./64)
    enlarged.conditions = lambda x,z,f,scaled:m.conditions(x,z,f,scaled,enlarged.prob)
    return enlarged,checker


def stack(parts):
    return {k:stack([p[k] for p in parts]) if isinstance(v,dict)
            else np.concatenate([p[k] for p in parts],axis=0)
            for k,v in parts[0].items() if k!='unit'}


def book(m,x,z,d):
    detail = ledger.detail(m,x,z,d)
    # Recompute actual cash clearing rather than accepting a placeholder zero.
    z['settlement_error'] = abs(detail['errors']['settlement_zero'])
    return detail


def shift(m,f,X):
    """Evaluate each actual successor, including both collateral signs."""
    pieces = [f(X[j:j+32]) for j in range(0,len(X),32)]
    return stack(pieces)


def gather(m,model,check,X,z,Y,w,now,later,labels):
    records,obs = [],[]
    require(len(labels)==len(X),'Node keys')
    for i,r in enumerate(check(model,X,z,Y,w,now,later)):
        key = labels[i]
        sl = slice(i*len(model.prob),(i+1)*len(model.prob))
        variance = model.prob@((w['spot'][sl]-r['forecast'])**2)
        cash = max(r['settlement'],abs(r['raw']['position_zero']),abs(r['raw']['bonds_zero']),
                   max(abs(later['errors']['bonds_zero'][sl])),max(abs(later['errors']['position_zero'][sl])))
        require(np.isfinite(variance) and variance>0,'Future variance')
        ok = r['peak']<=PLAN['raw'] and r['floor']>0 and cash<=PLAN['cash']
        records.append(dict(key,passed=int(ok),peak=r['peak'],binding=r['binding'],floor=r['floor'],
                            cash=cash,raw=r['raw']))
        out = dict(key,forecast=r['forecast'],variance=variance,premium=r['premium'],basis=r['basis'])
        for k in ('spot','forward','q','q_sc','q_mica','q_salt','planned','j','inv','earmarked',
                  'client','physical','c','capacity','toll','a_sc','a_mica'):
            out[k] = z[k][i]
        for j,owner in enumerate('IDF'):
            out['h_'+owner] = z['h'][i,j]
        for j,k in enumerate(('sc','mica')):
            out['arrival_'+k] = z['raw_buy'][i,j]
            out['reserve_'+k] = 1.+z['raw_end'][i,j]
            out['operating_'+k] = z['raw_rate'][i,j]
            out['use_'+k] = z['raw_use'][i,j]
        obs.append(out)
    require(len(records)==len(X),'All nodes')
    return records,obs


def examine(m,f,joint_pair,name,even,v,U):
    report,observed = [],[]
    model,check = joint_pair
    for t0 in (even,even+1):
        x = ev.start(m,t0)
        z = ev.allocation(m,x,v,ev.ZERO)
        cur = book(m,x,z,ev.ZERO)
        X = m.successors(x,z)[0]
        zz,books = [],[]
        for pair,d in enumerate(ev.calendar(name)):
            child = ev.allocation(m,X,np.repeat(U[pair],2,axis=0),d)
            zz.append(child)
            books.append(book(m,X,child,d))
        key = dict(event=name,t=0,t0=t0,t1=-1,pair=-1,t2=-1)
        r,o = gather(m,model,check,x,z,np.tile(X,(4,1))[None],stack(zz),cur,stack(books),[key])
        report.extend(r)
        observed.extend(o)
        for pair,(child,det) in enumerate(zip(zz,books,strict=True)):
            keys = [dict(key,t=1,t1=j,pair=pair) for j in range(16)]
            Y = m.successors(X,child)
            flat = Y.reshape(-1,m.ns)
            w = shift(m,f,flat)
            later = book(m,flat,w,ev.ZERO)
            r,o = gather(m,m,a.branches,X,child,Y,w,det,later,keys)
            report.extend(r)
            observed.extend(o)
            if t0==even:
                j = np.arange(0,16,2)
                k = (even+j+pair)%16
                sel = Y[j,k]
                picked = [dict(keys[h],t=2,t2=int(t)) for h,t in zip(j,k,strict=True)]
                prev = f(sel)
                for field in ('spot','q','c','inv','forward','h','next_bonds','raw_buy'):
                    np.testing.assert_allclose(prev[field],w[field][16*j+k],atol=1.e-12,rtol=0)
                y = m.successors(sel,prev)
                flat = y.reshape(-1,m.ns)
                follow = shift(m,f,flat)
                r,o = gather(m,m,a.branches,sel,prev,y,follow,book(m,sel,prev,ev.ZERO),
                             book(m,flat,follow,ev.ZERO),picked)
                report.extend(r)
                observed.extend(o)
    return report,observed


def archive(root,source,out,state,signs,events,resume):
    m,f,info = ev.ep.frozen(root,state)
    job = joint(m)
    wanted = dict(sha256_lf=fingerprints(ev.FILES),plan=PLAN,state=state,policy=info['policy'],
                  correction=info['correction'],stock=info['sample'])
    for j in signs:
        for name in events:
            relative = Path(state)/name/str(j)
            src = source/relative
            dst = out/relative
            data = read(src/'audit.json')
            require(data['meta']==wanted and data['name']==name and data['sign']==j
                    and data['file']==digest(src/'controls.npz'),'Policy linkage')
            if resume and (dst/'audit.json').is_file():
                verify_cell(src,dst,state,name,j)
                continue
            private_directory(dst)
            with np.load(src/'controls.npz',allow_pickle=False) as z:
                v,U = z['now'],z['children']
            require(v.shape==(1,26) and U.shape==(4,8,26),'Tree dimensions')
            if name=='none':
                require(np.max(abs(U-U[0]))==0,'No artificial variation')
            r,o = examine(m,f,job,name,j,v,U)
            write_json(dst/'residuals.json',r)
            bad = [w for w in r if not w['passed']]
            info2 = dict(sha256_lf=fingerprints(FILES),source=digest(src/'audit.json'),
                         controls=data['file'],residuals=digest(dst/'residuals.json'),
                         state=state,event=name,sign=j,count=len(r),failed=len(bad))
            finish(dst,info2,{'nodes.csv':o})
            print(state,j,name,'failed',len(bad),'peak',max(w['peak'] for w in r),flush=True)


def verify_cell(src,dst,state,name,j):
    info = read(dst/'audit.json')
    check_hashes(info,FILES)
    data = read(src/'audit.json')
    require(info['state']==state and info['sign']==j and info['event']==name
            and info['source']==digest(src/'audit.json') and info['controls']==data['file']
            and data['file']==digest(src/'controls.npz') and data['meta']['state']==state
            and data['meta']['sha256_lf']==fingerprints(ev.FILES)
            and data['meta']['plan']==PLAN and data['name']==name and data['sign']==j
            and info['residuals']==digest(dst/'residuals.json'),'Linkage')
    residual = read(dst/'residuals.json')
    table = rows(dst/'nodes.csv',info['local_sha256']['nodes.csv'])
    require(len(table)==len(residual)==info['count']==162,'Node count')
    fields = ['t','t0','t1','pair','t2']
    keys = set()
    for row,r in zip(table,residual,strict=True):
        require([int(row[k]) for k in fields]==[r[k] for k in fields]
                and row['event']==r['event']==name,'Keys')
        keys.add(tuple(r[k] for k in fields))
        ok = r['peak']<=PLAN['raw'] and r['floor']>0 and r['cash']<=PLAN['cash']
        require(r['peak']==max(map(abs,r['raw'].values())) and int(ok)==r['passed']
                and abs(float(row['premium'])-(float(row['forecast'])-float(row['forward'])))<1.e-14
                and abs(float(row['basis'])-(float(row['forward'])-float(row['spot'])))<1.e-14,
                'Raw result')
    expected = {(0,h,-1,-1,-1) for h in (j,j+1)}
    expected.update((1,h,b,q,-1) for h in (j,j+1) for b in range(16) for q in range(4))
    expected.update((2,j,b,q,(j+b+q)%16) for b in range(0,16,2) for q in range(4))
    require(keys==expected and sum(not r['passed'] for r in residual)==info['failed'],'Coverage')
    return table,residual


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','source','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--state',choices=PLAN['states'],required=True)
    p.add_argument('--signs',type=int,nargs='+',choices=range(0,16,2),default=range(0,16,2))
    p.add_argument('--events',nargs='+',choices=PLAN['events'],default=list(PLAN['events']))
    p.add_argument('--resume',action='store_true')
    archive(**vars(p.parse_args()))
