"""#983. February versus March opening, with one continuous February-to-April goods account."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_support_routing as route, dispatch_support_buyer as demand
from .record import ROOT, VERIFY, require, read, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_february_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*route.FILES,route.PUBLIC,*demand.FILES,demand.PUBLIC,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_support_february.py']))
lp,book = route.lots,demand.book
TREE = ('2026-02','2026-03')
CASES = ('pair','triple','firewall','fixed_paid','same_feb_output','same_feb_stock','buyer_spot')
LABELS,SEAL,TOL,EPS = route.KINDS,route.SEAL,demand.EPS,route.EPS


def signature():
    z = read(REG)
    require(z['id']==983 and tuple(z['trees'])==TREE and z['paths']==4096 and
            tuple(z['cases'])==CASES and tuple(z['physical'])==LABELS and
            (z['tol'],z['identity'])==(EPS,TOL),'Frozen comparisons')
    route.verify(read(route.PUBLIC))
    demand.verify(read(demand.PUBLIC))
    return SEAL(fingerprints(FILES))


def home(lab):
    return route.folder(lab).parent/'二月开端983'


def buyer_ranges(v,base,price,actual,params):
    """Full compound interval, so no future information is inserted into the January state."""
    k,star = params['k'],params['star']
    f = v[:,:,4]
    x = v[:,:,3]
    pi = price[:,1:]+k*np.maximum(0.,f*base-star)
    intervals = []
    for side in (1.,-1.):
        P = price[:,:1]*np.exp(np.cumsum(actual+side*demand.B))
        t = pi/P
        g = P-k*star
        t = np.where(f*base*t>star,2*pi/(g+np.sqrt(g*g+4*pi*k*f*base)),t)
        book.eq((P+k*np.maximum(t*f*base-star,0.))*t,pi)
        require((t>0.).all(),'Positive price index bound')
        intervals.append(np.stack((f*t,x*t**(-1.5)),axis=-1))
    ranges = np.stack(intervals,axis=2)
    ranges[:,:,:,1] = ranges[:,:,::-1,1].copy()
    require((ranges[:,:,0]<=ranges[:,:,1]).all(),'Separate envelopes for f and X')
    return ranges


def extract(lab,ed):
    ref = book.b.two.ref
    signed = ref.book(lab,ed)
    require(ref.canonical([signed[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Same D')
    base,root = (lab.parent.parent/s for s in ('交付与存量_20261226','交付与货权_20261227'))
    h = {d:[] for d in TREE}
    earliest = {}
    params = read(demand.buyer.PUBLIC)['parameters']
    for d,k,j,t,(x,v),seal,_,key in book.b.old.dated.stream(base,root,ed,0,1):
        if d not in TREE:
            continue
        require(j==TREE.index(d)+1 and key['month']=='2025-12' and
                ref.canonical(seal)==signed[d,k]['inputs']['seal'] and key['sign']==2*k+1,
                'Original dual-row openings')
        with ref.control.model.installed(t,'both'):
            require(params==demand.buyer.parameters(t.m),'Same volume threshold')
            p = [t.allocation(x[a],v[a]) for a in range(4)]
            price = np.column_stack([z['spot'].repeat(8**(3-a)) for a,z in enumerate(p)])
            initial = float(p[0]['q'][0])
            flows = route.join([book.rows(t,x,v,a) for a in (1,2,3)])
            book.eq(flows[:,:,4]*initial,
                    np.column_stack([p[a]['ds'].repeat(8**(3-a)) for a in (1,2,3)]))
            h[d].append((flows,price,np.full((512,1),initial)))
        if d==TREE[0]:
            earliest[k] = (x[0][0].copy(),key['delta'][0])
        else:
            old,shift = earliest[k]
            book.b.two.compare_roots(old,x[0][0],shift-key['delta'][0])
    _,market,_ = demand.curve.prior.original(lab,ed)
    realized = np.array([market[d]['close'][0] for d in (*TREE,'2026-04')])
    book.eq(realized,np.array([market[d]['settle'][0] for d in (*TREE,'2026-04')]))
    matrices = {}
    for d,paths in h.items():
        require(len(paths)==8,'All eight pairs')
        v,prices,units = [np.vstack(s) for s in zip(*paths,strict=True)]
        matrices[d] = v
        matrices[d+'_buyer'] = buyer_ranges(v,units,prices,realized,params)
    return matrices


def suffix(v):
    """Only the March and April baseline rows. The physical unit is the original February Q."""
    return v[:,1:,:]/v[:,0:1,0:1]


def setup(lab):
    bank,_ = route.load(lab)
    cases = extract(lab,'A')
    require(route.hash_inputs(cases)==route.hash_inputs(extract(lab,'B')),'Two ordered archives')
    book.eq(cases[TREE[0]],bank['3_2026-02'])
    book.eq(suffix(cases[TREE[1]]),bank['2_2026-03'])
    for tag in LABELS:
        bands = bank['3_2026-02_'+tag]
        book.eq(bands[1:],bank['2_2026-03_'+tag])
        cases[tag] = bands
    return cases


def restrict(v,bands,buy,case):
    M,r,c,cap = lp.conditions(v,bands,'open')
    Y,I,W,plus,cut,K,D = lp.layout(3)
    new,limit = [plus.sum(0)+cut.sum(0)],[0.]
    def eq(vector,val):
        new.extend((vector,-vector))
        limit.extend((val,-val))
    if case=='firewall':
        # No old flexible lot carried through the boundary, no future advance in February.
        new.append(D[:2,1:].sum(axis=(0,1))+D[2:,0].sum(0)+K[0])
        limit.append(0.)
    elif case=='fixed_paid':
        eq(W[0],v[0,7])
    elif case=='same_feb_output':
        eq(Y[0],v[0,0])
    elif case=='same_feb_stock':
        eq(I[0]+W[0],v[0,1]-v[0,8])
    else:
        require(case=='buyer_spot','Only registered restrictions')
        for j in range(3):
            flex = plus[j]+sum(lp.A**max(j+1-i,0)*D[i,j] for i in range(4))
            picked = -W[j]+(lp.A*W[j-1] if j else 0.)
            constant = v[j,3]+v[j,7]-(lp.A*v[j,6] if j else 0.)
            for k,m in enumerate((flex,picked)):
                offset = constant if k else 0.
                new.extend((m,-m))
                limit.extend((buy[j,1,k]-offset,offset-buy[j,0,k]))
    return np.vstack([M,*new]),np.r_[r,limit],cap


def conditional(v,bands,buy,case):
    M,r,cap = restrict(v,bands,buy,case)
    c = np.zeros(M.shape[1])
    test = lp.optimum(M,r,c,cap)
    if test.success:
        return np.r_[1.,test.x,0.,test.ineqlin.marginals]
    require(test.status==2,'Unresolved feasibility')
    G,h,big = lp.slack_model(M,r,cap)
    w = lp.optimum(G,r,h,big)
    require(w.success,'Unresolved phase I')
    return np.r_[-1.,w.x,w.ineqlin.marginals]


def audit(v,bands,buy,case,proof):
    M,r,cap = restrict(v,bands,buy,case)
    n = M.shape[1]
    z,dual = proof[1:n+2],proof[n+2:]
    if proof[0]==1:
        _,_,err = lp.check(M,r,np.zeros(n),cap,z[:n],dual)
        verror = lp.physical(v,bands,'open',z[:n])
        require(z[n]==0. and abs(z[9:15]).max()<=EPS,'No introduced or canceled quantities')
        return True,max(err,verror)
    require(proof[0]==-1,'Unrecognized observation')
    G,h,big = lp.slack_model(M,r,cap)
    p,low,err = lp.check(G,r,h,big,z,dual)
    require(low>EPS,'Positive infeasibility certificate')
    return False,max(err,abs(p-low))

def cache(lab):
    reference = read(route.PUBLIC)
    entries = read(route.folder(lab)/'primal_dual.json')
    require(SEAL(entries)==reference['private'],'Earlier addresses and dual solutions')
    return entries['output']


def prior(lab,case,tree,label):
    if (case,tree) not in (('pair',TREE[1]),('triple',TREE[0])):
        return None
    n = '3' if case=='triple' else '2'
    key = '_'.join((n,tree,label,'open'))
    path = route.folder(lab)/(key+'.npz')
    require(digest(path)==cache(lab)[key],'Original LP witnesses')
    with np.load(path,allow_pickle=False) as data:
        return data['rows']


def process(job):
    lab,tree,label,v,bands,buy,solve = job
    root = home(lab)
    start = perf_counter()
    path = root/(tree+'_'+label+'.npz')
    cert = {}
    if not solve:
        with np.load(path,allow_pickle=False) as raw:
            cert = {k:raw[k] for k in raw.files}
    outcome,counts = {},{}
    total,evaluated,skipped,maximum = 0,0,0,0.
    for case in CASES[:2]:
        data,scope = (suffix(v),bands[1:]) if case=='pair' else (v,bands)
        initial = prior(lab,case,tree,label)
        if initial is not None:
            rows = initial
        else:
            if solve:
                cert[case] = np.stack([lp.solve(flow,scope,'open') for flow in data])
            rows = cert[case]
        flags = []
        floors = []
        for flow,p in zip(data,rows,strict=True):
            z,num,err,width = lp.replay(flow,scope,'open',p)
            maximum = max(maximum,err,width)
            if initial is not None:
                skipped += num
            else:
                evaluated += num
            if z is None:
                flags.append(False)
            else:
                require(z[0,0]>EPS or z[0,1]<=EPS,'Gross ambiguity')
                flags.append(bool(z[0,1]<=EPS))
                floors.append(z[:,0])
        outcome[case] = dict(zero=sum(flags),infeasible=len(v)-len(floors),
                             lower=np.min(floors,axis=0).tolist() if floors else None)
        counts[case] = np.array(flags)
    idx = np.flatnonzero(counts['triple'])
    for case in CASES[2:]:
        hits = np.zeros(len(v),bool)
        if solve:
            seq = [conditional(v[i],bands,buy[i],case) for i in idx]
            cert[case] = np.stack(seq) if seq else np.empty((0,0))
        for i,item in zip(idx,cert[case],strict=True):
            hits[i],err = audit(v[i],bands,buy[i],case,item)
            maximum = max(maximum,err)
            total += 1+int(not hits[i])
        outcome[case] = int(hits.sum())
        counts[case] = hits
    y,s = v[:,0,0],v[:,0,1]/v[:,0,2]
    for k,x in enumerate((y,s)):
        ok = (bands[0,0,k]-TOL<=x)&(x<=bands[0,1,k]+TOL)
        outcome[('output','stock')[k]] = dict(original=int(ok.sum()),among_zero=int(ok[idx].sum()))
        require(not np.any(counts[('same_feb_output','same_feb_stock')[k]]&~ok),
                'Do not attribute a failed February growth test to March pickup')
    if solve:
        with path.open('xb') as out:
            np.savez_compressed(out,**cert)
    result = dict(summary=outcome,cert=digest(path),reused=skipped,new=evaluated,
                  condition_calls=total,error=maximum)
    print(tree,label,len(idx),round(perf_counter()-start,2),flush=True)
    return tree,label,result,counts


def compare(tables):
    out = {}
    for group in LABELS:
        first,second = (tables[t,group] for t in TREE)
        out[group] = {name:int((first[name]&second[name]).sum()) for name in CASES}
    return out


def compute(lab,workers,solve):
    code = signature()
    require(1<=workers<=6,'Worker budget')
    directory = home(lab)
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/'inputs.npz'
    if solve:
        data = setup(lab)
        with path.open('xb') as f:
            np.savez_compressed(f,**data)
        write_json(path.with_suffix('.json'),dict(code=code,archive=digest(path),matrices=route.hash_inputs(data)))
    stamp = read(path.with_suffix('.json'))
    require(stamp['archive']==digest(path) and code==stamp['code'],'Inputs sealed')
    with np.load(path,allow_pickle=False) as archive:
        data = dict(archive.items())
    require(route.hash_inputs(data)==stamp['matrices'],'Unchanged panels')
    jobs = [(lab,t,k,data[t],data[k],data[t+'_buyer'],solve) for t in TREE for k in LABELS]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(process,jobs))
    receipt = {t:{k:s for tree,k,s,_ in results if tree==t} for t in TREE}
    overlap = compare({(t,k):x for t,k,_,x in results})
    require(signature()==code,'Frozen implementation')
    r = dict(id=983,code=code,private=SEAL([stamp,receipt]),overlap=overlap,
             results={t:{k:s['summary'] for k,s in z.items()} for t,z in receipt.items()},
             counts={n:sum(s[n] for _,_,s,_ in results) for n in ('new','reused','condition_calls')},
             error=max(s['error'] for _,_,s,_ in results))
    return dict(r,sha=SEAL(r))


def verify(doc):
    require(doc['id']==983 and doc['code']==signature() and len(doc['private'])==64 and doc['error']<=EPS
            and SEAL({k:v for k,v in doc.items() if k!='sha'})==doc['sha'],'Exact paired replay')
    for t in TREE:
        for group in LABELS:
            row = doc['results'][t][group]
            for case in CASES:
                value = row[case] if case in CASES[2:] else row[case]['zero']
                require(0<=doc['overlap'][group][case]<=value<=4096,'Common addresses')
                if case in CASES[2:]:
                    require(value<=row['triple']['zero'],'Necessary conditions only')
                else:
                    require(row[case]['infeasible']+value<=4096,'No success for physical infeasibility')
    return doc['counts']


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda q:Path(q).resolve())
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--solve',action='store_true')
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    require((args.lab or not (args.solve or args.publish)) and not (args.solve and args.publish),
            'Solve once and validate stored records separately')
    report = compute(args.lab,args.workers,args.solve) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.lab:
        private = home(args.lab)/'review.json'
        if args.solve:
            write_json(private,report)
        require(read(private)==report,'Stored results')
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,report)
    if not args.solve:
        require(report==read(PUBLIC),'Published byte-equivalent object')
