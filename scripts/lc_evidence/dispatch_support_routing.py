"""#981. Can the same pre-existing flexible business merely move between dates?"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_support_pickup as book, dispatch_support_lots as lots
from .record import ROOT, VERIFY, read, require, fingerprints, write_json, digest

REG = ROOT/'references/lc_evidence_dispatch_support_routing_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*book.FILES,book.PUBLIC,REG,Path(lots.__file__).resolve(),
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_support_routing.py']))
KINDS = ('display','hybrid')
SIZES = {'2':[20,13824],'3':[17,69632]}
EXTRA = {2:('2026-02','2026-03'),3:('2026-01','2026-02')}
SEAL,DAYS,EPS = book.a.SEAL,book.a.DAYS,lots.EPS


def signature():
    rec = read(REG)
    require(rec['id']==981 and rec['windows']==SIZES and tuple(rec['observations'])==KINDS and
            tuple(rec['variants'])==lots.VARIANTS and tuple(rec['targets'])==lots.OBJECTIVES and
            rec['cut']==rec['check']==EPS and lots.A==book.A,'Same question')
    book.verify(read(book.PUBLIC))
    return SEAL(fingerprints(FILES))


def folder(lab):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Authorized private area only')
    return lab/'结构续验_20261230/库存端点/跨月发运981'


def join(rows):
    """Duplicating an earlier address is allowed only along its own child suffixes."""
    total = len(rows[-1])
    v = np.stack([np.repeat(a,total//len(a),axis=0) for a in rows],axis=1)
    require([len(a) for a in rows]==[total//8**i for i in reversed(range(len(rows)))],
            'Every one of the eight children')
    # Each old row is in units of the previous month's own q. Cancel those units once.
    v[:,1:] *= v[:,:-1,0].cumprod(axis=1)[:,:,None]
    book.eq(v[:,:-1,1],v[:,1:,2])
    book.eq(v[:,:-1,7],v[:,1:,6])
    book.eq(v[:,:-1,4],v[:,1:,10])
    book.eq(v[:,:-1,1]-v[:,:-1,8]-v[:,:-1,7],v[:,1:,5])
    book.eq(v[:,:,0]+lots.A*v[:,:,2],v[:,:,3]+v[:,:,4]+v[:,:,1])
    return v


def extract(lab,ed):
    bank,obs = book.books(lab,ed)
    values = {}
    for length in SIZES:
        n = int(length)
        cases = 0
        for i,d in enumerate(DAYS):
            if book.a.prev.horizon(d)<n:
                continue
            days = DAYS[i:i+n]
            path = join([bank[m][d] for m in days])
            cases += len(path)
            require(len(path)==8**(n+book.a.prev.depth(d)),'Delayed target retained')
            key = length+'_'+d
            values[key] = path
            for group in KINDS:
                values[key+'_'+group] = np.array([book.limits(obs[t],group) for t in days])
        require(cases==SIZES[length][1],'Complete dynamic sequences')
    return values


def hash_inputs(inputs):
    return SEAL({k:[list(v.shape),sha256(v.tobytes()).hexdigest()] for k,v in inputs.items()})


def prepare(lab):
    start = perf_counter()
    home = folder(lab)
    home.mkdir(exist_ok=True,parents=True)
    source = signature()
    inputs = extract(lab,'A')
    code = hash_inputs(inputs)
    require(code==hash_inputs(extract(lab,'B')) and source==signature(),'Physical and observation matrices')
    path = home/'inputs.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,**inputs)
    write_json(path.with_suffix('.json'),dict(code=source,input=code,archive=digest(path),
                                               seconds=perf_counter()-start))
    print('A/B',code,round(perf_counter()-start,2),flush=True)


def load(lab):
    path = folder(lab)/'inputs.npz'
    stamp = read(path.with_suffix('.json'))
    require(digest(path)==stamp['archive'] and signature()==stamp['code'],'Unmodified preparation')
    with np.load(path,allow_pickle=False) as f:
        bank = {k:f[k] for k in f.files}
    require(hash_inputs(bank)==stamp['input'],'Complete panel')
    return bank,stamp['input']


def groups():
    for n in (2,3):
        for d in DAYS:
            if book.a.prev.horizon(d)<n:
                continue
            for k in KINDS:
                for rule in lots.VARIANTS if d in EXTRA[n] else ('open',):
                    yield str(n)+'_'+d+'_'+k+'_'+rule


def matrices(bank,key):
    n,d,k,_ = key.split('_',3)
    path = n+'_'+d
    return bank[path],bank[path+'_'+k]


def process(job):
    name,v,bands,path = job
    start = perf_counter()
    rule = name.split('_',3)[-1]
    rows = []
    for i,entry in enumerate(v):
        try:
            rows.append(lots.solve(entry,bands,rule))
        except Exception as e:
            write_json(path.with_suffix('.refusal.json'),dict(group=name,address=i,reason=str(e)))
            raise
    with path.open('xb') as f:
        np.savez_compressed(f,rows=np.stack(rows))
    return name,dict(proof=digest(path),rows=len(rows),seconds=perf_counter()-start)


def solve(lab,workers):
    require(1<=workers<=8,'Worker budget')
    start = perf_counter()
    bank,seal = load(lab)
    home = folder(lab)
    jobs = [(g,*matrices(bank,g),home/(g+'.npz')) for g in groups()]
    require(not any(p.exists() for *_,p in jobs),'Preserve prior results')
    with ProcessPoolExecutor(workers) as pool:
        receipts = {}
        for key,entry in pool.map(process,jobs):
            receipts[key] = entry
            print(key,entry['rows'],round(entry['seconds'],1),flush=True)
    write_json(home/'solved.json',dict(input=seal,groups=receipts,workers=workers,
                                        seconds=perf_counter()-start))


def evidence(job):
    name,entry,v,bands,path = job
    rule = name.split('_',3)[-1]
    require(entry['rows']==len(v) and digest(path)==entry['proof'],'Same certificates')
    with np.load(path,allow_pickle=False) as f:
        rows = f['rows']
    require(len(v)==len(rows),'Complete branch records')
    size = len(v)
    feasible = np.zeros(size,bool)
    minimum = np.full((size,3,2),np.inf)
    calls,error,width = 0,0.,0.
    for i,h in enumerate(rows):
        z,count,violation,dist = lots.replay(v[i],bands,rule,h)
        calls += count
        error = max(error,violation)
        width = max(width,dist)
        if z is not None:
            feasible[i] = True
            minimum[i] = z
    row = dict(n=size,calls=calls,feasible=int(feasible.sum()),err=error,width=width)
    for j,target in enumerate(lots.OBJECTIVES):
        if not feasible.any():
            row[target] = None
            continue
        lower,upper = minimum[:,j].min(0)
        zero = int((minimum[:,j,1]<=EPS).sum())
        require(lower>EPS or zero>0,'Threshold not resolved by bounds')
        row[target] = dict(lower=float(lower),upper=float(upper),zero=zero,
                           witness=int(np.argmin(minimum[:,j,1])))
    return name,row


def summary(rows):
    body = {}
    for k in KINDS:
        z = {}
        for n in (2,3):
            for rule in lots.VARIANTS:
                selected = {d:rows[f'{n}_{d}_{k}_{rule}'] for d in DAYS if f'{n}_{d}_{k}_{rule}' in rows}
                usable = [r for r in selected.values() if r['feasible']]
                total = sum(r['n'] for r in selected.values())
                if rule=='open':
                    require([len(selected),total]==SIZES[str(n)],'Full window denominator')
                else:
                    require(tuple(selected)==EXTRA[n],'Registered sensitivity only')
                    for d,row in selected.items():
                        main = rows[f'{n}_{d}_{k}_open']
                        require(row['feasible']<=main['feasible'],'Eligibility monotonicity')
                        for goal in lots.OBJECTIVES:
                            if row[goal] is not None:
                                require(row[goal]['upper']+EPS>=main[goal]['lower'],'Nested bounds')
                group = dict(windows=len(selected),paths=total,infeasible=len(selected)-len(usable),
                             failed=sum(r['n']-r['feasible'] for r in selected.values()))
                for goal in lots.OBJECTIVES:
                    group[goal] = dict(positive=sum(r[goal]['lower']>EPS for r in usable),
                                       zero=sum(r[goal]['zero']>0 for r in usable),
                                       paths_zero=sum(r[goal]['zero'] for r in usable),
                                       peak=max((r[goal]['lower'] for r in usable),default=None))
                # Only the prespecified observed examples. Detailed witnesses stay private.
                group['pressure'] = [None if selected[d]['feasible']==0 else
                                     [selected[d][g]['lower'] for g in lots.OBJECTIVES] for d in EXTRA[n]]
                z[f'{n}_{rule}'] = group
        body[k] = z
    return dict(by=body,lp=sum(z['calls'] for z in rows.values()),addresses=sum(r['n'] for r in rows.values()),
                primal=max(r['err'] for r in rows.values()),duality=max(r['width'] for r in rows.values()))


def compute(lab,publish,workers):
    require(1<=workers<=8,'CPU limit')
    bank,seal = load(lab)
    home = folder(lab)
    records = read(home/'solved.json')
    inputs = records['groups']
    require(records['input']==seal and tuple(inputs)==tuple(groups()),'All registered groups')
    jobs = [(key,inputs[key],*matrices(bank,key),home/(key+'.npz')) for key in groups()]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(evidence,jobs))
    results = summary(rows)
    stamp = dict(inputs=seal,output={k:v['proof'] for k,v in inputs.items()},rows=rows)
    path = home/'primal_dual.json'
    if publish and not path.exists():
        write_json(path,stamp)
    require(read(path)==stamp,'Identical private review')
    out = dict(id=981,code=signature(),private=SEAL(stamp),results=results)
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==981 and r['code']==signature() and len(r['private'])==64 and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],'Public summary')
    x = r['results']
    require(x['primal']<=EPS and x['duality']<=EPS and x['addresses']<=x['lp']<=3*x['addresses'],
            'Reviewed bounds')
    for k in KINDS:
        for n in (2,3):
            for rule in lots.VARIANTS:
                t = x['by'][k][f'{n}_{rule}']
                if rule=='open':
                    require([t['windows'],t['paths']]==SIZES[str(n)],'All open paths')
                else:
                    require(t['windows']==len(EXTRA[n]),'Sensitivity window count')
                for goal in lots.OBJECTIVES:
                    z = t[goal]
                    require(t['windows']==t['infeasible']+z['zero']+z['positive'] and
                            0<=z['paths_zero']<=t['paths']-t['failed'],'No unclassified cells')
    return x['addresses'],x['lp']


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda d:Path(d).resolve())
    cli.add_argument('--workers',type=int,default=6)
    action = cli.add_mutually_exclusive_group()
    for task in ('prepare','solve','publish'):
        action.add_argument('--'+task,action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not (opt.prepare or opt.solve or opt.publish),'Private data needed')
    if opt.prepare:
        prepare(opt.lab)
    elif opt.solve:
        solve(opt.lab,opt.workers)
    else:
        r = compute(opt.lab,opt.publish,opt.workers) if opt.lab else read(PUBLIC)
        print(verify(r))
        if opt.publish and not PUBLIC.exists():
            write_json(PUBLIC,r)
        require(r==read(PUBLIC),'Unchanged public results')
