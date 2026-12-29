"""#853. Same-address quote envelopes conditional on the next real spot prices."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_industry_kernel as k
from .record import ROOT, VERIFY, digest, fingerprints, read, require

seq,prior,basis = k.seq,k.prior,k.basis
REG = ROOT/'references/lc_evidence_dispatch_industry_envelope_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*k.FILES,k.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_envelope.py']))
PROFILES = {'current':('forward','forward'),'ratio':('lower','upper'),
            'hull':('lo','hi_price'),'no_last':('lo','hi_price')}
BAND = prior.BAND
TINY = 1.e-12


def signature():
    require(read(REG)['id']==853 and BAND==.01,'Original error band')
    return basis.canonical(fingerprints(FILES))


def direct(lo,hi,cost,fixed):
    """Interval propagation after subtracting cumulative spot-growth differences."""
    left = right = np.zeros(len(lo))
    ok = np.ones(len(lo),bool)
    for j in range(lo.shape[1]):
        if not fixed and j==0:
            left,right = lo[:,0]-cost,hi[:,0]+cost
        else:
            left = np.maximum(left-cost,lo[:,j]-cost)
            right = np.minimum(right+cost,hi[:,j]+cost)
        ok &= left<=right
    return ok


def costs(lo,hi):
    """Smallest uniform log-error tolerance at each unaltered state history."""
    require(lo.ndim==2 and lo.shape==hi.shape and min(lo.shape)>0 and
            np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo<=hi),'Ordered interval')
    free = np.zeros(len(lo))
    roll = np.zeros(len(lo))
    for j in range(1,lo.shape[1]):
        for i in range(j):
            gap = np.maximum(lo[:,j]-hi[:,i],lo[:,i]-hi[:,j])
            free = np.maximum(free,gap/(j-i+2))
            roll = np.maximum(roll,gap/(j-i))
    initial = np.maximum(lo,-hi)/np.arange(2,2+lo.shape[1])
    fixed = np.maximum(free,initial.max(1))
    for flag,v in ((False,free),(True,fixed)):
        require(np.array_equal(v<=BAND,direct(lo,hi,BAND,flag))
                and direct(lo,hi,v+TINY,flag).all()
                and not np.any((v>TINY)&direct(lo,hi,np.maximum(0.,v-TINY),flag)),
                'Independent interval test at and around minimum')
    return dict(free=free,fixed=fixed,roll=roll)


def levels(lab,ed):
    ref = read(k.PUBLIC)
    h = k.private(lab)
    path = h/f'kernel{ed}.npy'
    require(digest(path)==ref['private'],'Original conditional pricing bounds')
    z = np.load(path,allow_pickle=False)
    require(k.summarize(z)==ref['layers'],'Signed levels')
    out = {}
    for i,d in enumerate(k.source.DAYS):
        cells = np.split(z[8*i:8*i+8],[8,72],axis=1)
        data = np.stack([np.repeat(q,8**(2-j),axis=1) for j,q in enumerate(cells)],axis=2)
        out[d] = dict(zip(k.FIELDS,data.reshape(-1,3,len(k.FIELDS)).transpose(2,0,1),strict=True))
    return out


def test_window(quote,obs,panel,tag):
    low,high = [np.log(quote[v]/quote['spot']) for v in PROFILES[tag]]
    p,b = obs[:,0],obs[:,3]
    if tag=='no_last' and quote['last']:
        # For an unrestricted last quote the spot level puts no bound on B;
        # it also imposes no restriction in the free-spot comparison.
        low[:,-1],high[:,-1] = b[-1],b[-1]
    sign = seq.trace.old.prior.directions
    same = sign(panel[:,:,0])==sign(p)
    spot_close = same & (abs(panel[:,:,0]-p)<=BAND)
    near = np.maximum(low-b,b-high)<=BAND
    # Nearest admissible basis to the signed target. If its sign is wrong
    # the entire interval is on the wrong side of the sign threshold.
    possible = sign(np.clip(b,low,high))==sign(b)
    p_gap = panel[:,:,0]-p
    center = p_gap.cumsum(1)-b
    a,r = center+low,center+high
    if tag=='no_last' and quote['last']:
        a,r = a[:,:-1],r[:,:-1]
    scores = costs(a,r) if a.shape[1] else {key:np.zeros(len(a)) for key in ('free','fixed','roll')}
    flags = dict(direction=(same&possible).all(1),close=(spot_close&near&possible).all(1),
                 band=((abs(p_gap)<=BAND)&near).all(1),
                 fixed=scores['fixed']<=BAND,free=scores['free']<=BAND)
    if len(obs)>1:
        flags.update(roll_exact=scores['roll']==0.,roll_band=scores['roll']<=BAND)
    require(not np.any((flags['band']&~flags['fixed'])|(flags['fixed']&~flags['free'])|
                       (flags['close']&~flags['direction'])),'Nested relaxations')
    return scores,flags


def compute_one(lab,ed,truth):
    stock = seq.basis.folder(lab)
    data = levels(lab,ed)
    root,addresses,base = [stock/f'{name}{ed}.json' for name in ('sequence_levels','sequence','numeraire')]
    sref = read(seq.PUBLIC)
    require(digest(root)==sref['levels'] and digest(addresses)==sref['private']
            and digest(base)==read(prior.PUBLIC)['private'],'All original reference cases')
    trees,ids,old = read(root)['levels'],read(addresses)['rows'],read(base)
    results = {}
    for i,(d,n) in enumerate(seq.calendar().items()):
        j = int(d=='2026-03')
        x = {s:np.asarray(v,float) for s,v in trees[d].items()}
        y = seq.original.panel(x)
        for name in ('spot','forward'):
            seq.trace.same(data[d][name],x[name][:,1:])
        for t in range(1,n+1):
            key = d+'_'+str(t)
            step = 8**(3-j-t)
            quote = {s:v[::step,j:j+t] for s,v in data[d].items()}
            quote['last'] = j+t==3
            panel = y[::step,j:j+t]
            require(len(panel)==ids[key]['n'],'Unique prefixes')
            row = dict(n=len(panel),disjoint=ids[key]['disjoint'],last=quote['last'],scores={})
            previous = None
            for tag in PROFILES:
                r,flags = test_window(quote,truth[i:i+t],panel,tag)
                if previous is not None:
                    require(all(not np.any(previous[name]&~v) for name,v in flags.items()),
                            'Raw prices and bounds are nested at every address')
                previous = flags
                if tag=='current':
                    for label in ('direction','close'):
                        require(flags[label].any()==(ids[key]['flags']['PB_'+label]['reason']=='joint'),
                                'Original sign tests')
                    for label in ('free','fixed'):
                        require(abs(float(r[label].min())-old[key][label])<TINY,'Original band')
                row['scores'][tag]=dict(count={s:int(v.sum()) for s,v in flags.items()},
                                        cost={s:float(v.min()) for s,v in r.items()})
            results[key] = row
    return results

def report(batch):
    out = {}
    for m in (1,2,3,4):
        rows = [v for key,v in batch.items() if key.endswith('_'+str(min(m,3))) and
                (m!=4 or v['disjoint'])]
        group = {}
        for tag in PROFILES:
            cases = [v['scores'][tag] for v in rows]
            cols = cases[0]['count']
            group[tag] = dict(hits={s:sum(x['count'][s]>0 for x in cases) for s in cols},
                              addresses={s:sum(x['count'][s] for x in cases) for s in cols},
                              distance={s:[float(f([x['cost'][s] for x in cases]))
                                           for f in (min,np.median,max)] for s in ('fixed','free','roll')})
        out[str(m) if m!=4 else 'disjoint'] = dict(n=len(rows),scores=group)
    return out


def compute(lab):
    stamp = signature()
    k.verify(read(k.PUBLIC))
    truth,_ = seq.trace.load(lab.parent.parent/'交付与货权_20261227')
    paired = []
    for ed in 'AB':
        batch = compute_one(lab,ed,truth)
        file = k.private(lab)/f'envelope{ed}.json'
        basis.seal(file,batch)
        body = dict(id=853,code=stamp,private=digest(file),results=report(batch))
        basis.seal(k.private(lab)/f'envelope_summary{ed}.json',body)
        paired.append(body)
    require(paired[0]==paired[1] and stamp==signature(),'Two complete matched archives')
    return paired[0]


def verify(body):
    k.verify(read(k.PUBLIC))
    ref,old = read(seq.PUBLIC)['results'],read(prior.PUBLIC)['results']
    require(body['id']==853 and signature()==body['code'] and len(bytes.fromhex(body['private']))==32
            and body['results'].keys()==ref.keys(),'Envelope versions')
    output = {}
    for key,g in body['results'].items():
        require(g['n']==ref[key]['n'] and set(g['scores'])==set(PROFILES),'Fixed windows')
        vals = g['scores']
        cur = vals['current']['hits']
        for axis in ('direction','close'):
            require(cur[axis]==ref[key]['outcomes']['PB_'+axis]['joint'],'Original directions')
        for axis in ('fixed','free'):
            require(cur[axis]==old[key]['scores'][axis]['hit'],'Original bounds')
        for label,top in (('hits',g['n']),('addresses',ref[key]['addresses'])):
            for axis in cur:
                c = [vals[t][label][axis] for t in PROFILES]
                require(0<=c[0]<=c[1]<=c[2]<=c[3]<=top,'Necessary comparisons')
        output[key] = {t:v['hits'] for t,v in vals.items()}
    return output


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Private inputs for publication')
    so = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(so))
    if a.publish:
        basis.seal(PUBLIC,so)
