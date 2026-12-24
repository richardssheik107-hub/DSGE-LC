"""Paired re-solves of the scheduling experiment. Read every state back before aggregating."""
import argparse
from pathlib import Path

import numpy as np

from . import call_off_return as reentry
from .record import (VERIFY,check_hashes,digest,fingerprints,private_directory,read,
                     require,write_json,finish)

tr = reentry.tr
FILES = [*reentry.FILES,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_call_off_pair_20261224.json'
PLAN = dict(reentry=reentry.PLAN,keys=tr.KEYS,
            units='Treatment minus fixed. Ratio to same-state base times 10000 for bp. '
                  'Premium and log spread differences held separately.')
M = tr.PLAN


def read_pair(folder,returns,record,third,initial,m,active):
    name = record['file']
    require(name==third['file'] and digest(folder/name)==record['hash'] and
            digest(returns/name)==third['hash'],'Archived checks')
    with np.load(folder/name) as path:
        v = path['controls']
        np.testing.assert_array_equal(initial,path['x'])
        z,y,f = tr.dates(m,initial,v[None])
        end = m.successors(y.reshape(16,28),f)
        require((end[:,:,27]==0).all(),'Final book')
        tests = [('y',y),('end',end)]
        for key,obj in [('root',z),('child',f)]:
            tests.append((key,np.column_stack([obj[k] for k in tr.KEYS])))
        for key,value in tests:
            np.testing.assert_allclose(value,path[key],atol=1.e-13,rtol=0)
        raw,labels,slack = tr.au.evaluate(m,initial,z,y,f,active)
        np.testing.assert_allclose(raw[0],path['raw'][0],atol=1.e-13,rtol=0)
        require(path['raw'].shape==(17,len(labels)) and list(path['labels'])==labels and
                path['settle'].shape==(256,) and path['floors'].shape==(17,) and
                abs(path['raw']).max()==record['peak'] and path['floors'].min()==record['floor'] and
                path['settle'].max()==record['settlement'],'All solved branches')
        require(record['passed']==(record['peak']<=M['limit'] and record['floor']>0 and
                record['settlement']<=M['settlement']),'Tree pass flag')
        # Hold prices/SDF fixed. A one-tonne postponement removes use today and restores it next month.
        weights = .99/16*(f['consumption'][:,2]/z['consumption'][0,2])**-2.
        rev = lambda d:d['pb']*d['yb']
        current = .1*rev(z)[0]/z['due'][0]-z['point_price'][0]
        future = .1*rev(f)/f['due']-f['point_price']
        marginal = current-weights@future
        move = z['reschedule'][0]
        curvature = .09*rev(z)[0]/z['due'][0]**2+weights@(.09*rev(f)/f['due']**2)+m.P/m.C
        require(curvature>0 and np.isfinite(curvature),'Interior buyer optimum')
        residual = (m.P/m.C*move+marginal) if active else move
        require(abs(residual)<=record['peak']+1.e-12,'Reported optimality')
        if record['trace'] is None:
            require(len(record['rechecked'])==64,'Missing trace without a recycled control')
        else:
            require(record['rechecked'] is None and len(record['trace']['trace'])==record['trace']['nfev']
                    and np.isfinite(record['trace']['trace']).all(),'Root log')
    with np.load(returns/name) as bank:
        require(bank['raw'].shape==(256,len(bank['names'])) and
                bank['floor'].shape==bank['settlement'].shape==(256,),'Full continuation')
        failed = np.flatnonzero((abs(bank['raw']).max(1)>M['limit'])|(bank['floor']<=0)|
                                (bank['settlement']>M['settlement']))
        require(abs(bank['raw']).max()==third['peak'] and bank['floor'].min()==third['floor'] and
                bank['settlement'].max()==third['settlement'] and len(failed)==third['failures'] and
                np.array_equal(failed,bank['invalid']),'Re-entry pass flag')
    return z,f,move,marginal


def effects(start,one,two,shock):
    a,b,d0,g = one
    u,w,d1,_ = two
    move = d1-d0
    diff = lambda x,y,key:float((y[key]-x[key]).mean())
    bp = lambda x,y,key:float(diff(x,y,key)/x[key].mean()*10000)
    di = diff(a,u,'inv')
    de = diff(a,u,'physical')-di
    price,forward = diff(a,u,'spot'),diff(a,u,'forward')
    q,c = diff(a,u,'q'),diff(a,u,'c')
    next_q = diff(b,w,'q')
    # Separate reversal of the identical old lot from changes to the newly negotiated contract.
    raw = np.array([diff(a,u,'due')+move,diff(b,w,'due')-move-.75*c,
                    de-.25/.99*.75*c, q-di-diff(a,u,'ds')+move-de,
                    diff(a,u,'toll')-.5*(-move+de)])
    require(abs(raw).max()<1.e-12 and abs(de)>1.e-14,'Pair ledger')
    r = dict(cost=int(shock),gap=float(g),move=float(move),move_bp=float(1.e4*move/start[0,5]),
             order=float(c),free=di,prepared=de,all_stock=di+de,half=di+.5*de,
             critical=-di/de,price=price,F=forward,output=q,next_q=next_q,
             combined_q=q+next_q,basis=forward-price,premium=diff(b,w,'spot')-forward,
             old_lot_reversal=diff(b,w,'due')-.75*c,ledger=float(max(abs(raw))))
    for k in ('spot','forward','q','planned','c','inv','physical','ds','toll','point_price'):
        r[k+'_bp'] = bp(a,u,k)
        r['future_'+k+'_bp'] = bp(b,w,k)
    return r


def span(x):
    return [float(min(x)),float(np.mean(x)),float(max(x))]


def summarize(panel):
    col = lambda key:np.array([p[key] for p in panel])
    a = col('move')
    out = dict(n=len(panel),aligned=int(sum(a*col('cost')>0)),predicted=int(sum(a*col('gap')<0)),
               threshold=span(col('critical')),crossover=int(sum((col('critical')>0)&(col('critical')<1))),
               ledger=float(max(col('ledger'))))
    for k in ('free','prepared','half','all_stock','price','F','output','next_q','combined_q',
              'basis','premium','order'):
        out['same_'+k] = int(sum(a*col(k)>0))
    for label,sgn in [('minus',-1),('plus',1)]:
        ix = col('cost')==sgn
        out[label] = dict(n=int(sum(ix)),values={k:span(col(k)[ix]) for k in
                          ('move_bp','spot_bp','q_bp','future_q_bp','planned_bp','c_bp','inv_bp',
                           'physical_bp','forward_bp','premium','basis')}) if ix.any() else dict(n=0)
    return out


def collect(base,original,source,trees,returns,s):
    m,_,_,_ = tr.environment(base,original,source,s)
    first,second = read(trees/'audit.json'),read(returns/'audit.json')
    check_hashes(first,tr.FILES)
    check_hashes(second,reentry.FILES)
    src = read(source/'audit.json')
    check_hashes(src,tr.pickup.FILES)
    ref = tr.pickup.reference(s)[1]
    file = source/'branches.npz'
    require(first['plan']==M and first['keys']==tr.KEYS and second['plan']==reentry.PLAN and
            second['input']==digest(trees/'audit.json') and first['s']==second['s']==s and
            first['record']==digest(file)==src['record']['file'] and
            all(ref[k]==src['record'][k]==first[k] for k in ('policy','correction')),'Inputs')
    path,folder = tr.st.proj.paths(base,original,s,6)
    require(digest(path)==first['policy'] and digest(folder/'rule.npz')==first['correction'],'Frozen rules')
    with np.load(file) as bank:
        X,tape,eps = bank['x'],bank['tape'],bank['eps']
        np.testing.assert_array_equal(tape,tr.pickup.ext.tape())
        np.testing.assert_array_equal(eps,m.eps)
    R,S = first['cases'],second['cases']
    require(len(R)==len(S)==2*len(tr.starts()),'Event count')
    panel = []
    for j,(t,i) in enumerate(tr.starts()):
        pair = []
        initial = np.r_[X[t,i],0.][None]
        for a in (False,True):
            k = 2*j+int(a)
            require((R[k]['time'],R[k]['path'],R[k]['active'])==(t,i,a) and
                    R[k]['file']==f't{t}_p{i}_d{int(a)}.npz','Pair order')
            pair.append(read_pair(trees,returns,R[k],S[k],initial,m,a))
        r = effects(initial,*pair,eps[tape[i,t],1])
        panel.append(dict(s=s,t=t,i=i,**r))
    rec = dict(s=s,source=digest(trees/'audit.json'),continuation=digest(returns/'audit.json'),
               policy=first['policy'],correction=first['correction'],trees=len(R),
               optimizer_non_success=sum(not r['trace']['success'] for r in R if r['trace']),
               rechecked_without_optimizer_trace=sum(r['trace'] is None for r in R),
               failed=sum(not r['passed'] for r in R),terminal_failures=sum(u['failures'] for u in S),
               root_peak=max(r['peak'] for r in R),return_peak=max(u['peak'] for u in S),
               floor=min(r['floor'] for r in R+S),settlement=max(r['settlement'] for r in R+S),
               initial=summarize(panel[:16]),later=summarize(panel[16:]),total=summarize(panel))
    # Pair cost signs at the physical anchor, fixing the other three signs.
    diff = []
    for j,h in enumerate(eps):
        if h[1]==-1:
            k = np.flatnonzero((eps==h*[1,-1,1,1]).all(1)).item()
            diff.append(panel[k]['move_bp']-panel[j]['move_bp'])
    rec['paired_cost_bp'] = span(diff)
    return rec,panel


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [r['s'] for r in v['cases']]==M['factors'],'Factors')
    for r in v['cases']:
        require(r['trees']==56 and 0<=r['failed']<=56 and 0<=r['terminal_failures']<=56*256 and
                r['total']['ledger']<1.e-12 and
                (r['failed']==r['terminal_failures']==0)==
                (max(r['root_peak'],r['return_peak'])<=M['limit'] and r['floor']>0 and
                 r['settlement']<=M['settlement']),'Audit aggregate')
        for name,n in [('initial',16),('later',12),('total',28)]:
            a = r[name]
            require(a['n']==n==a['plus']['n']+a['minus']['n'] and
                    all(0<=a[k]<=n for k in a if k.startswith('same_') or k in
                        ('predicted','aligned','crossover')),'Subgroups')
        for k in r['total']:
            if k.startswith('same_') or k in ('predicted','aligned','crossover'):
                require(r['initial'][k]+r['later'][k]==r['total'][k],'Group sum')
    return v


def run(args):
    private_directory(args.out)
    records,rows = [],[]
    for s in M['factors']:
        case,panel = collect(args.base,args.original,args.source/str(s),args.trees/str(s),
                             args.returns/str(s),s)
        records.append(case)
        rows.extend(panel)
        print(s,case['failed'],case['terminal_failures'],case['total']['threshold'],flush=True)
    audit = finish(args.out,dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=records),{'pairs.csv':rows})
    validate(audit)
    if args.publish:
        write_json(OUT,audit)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for arg in ('base','original','source','trees','returns','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    run(parser.parse_args())
