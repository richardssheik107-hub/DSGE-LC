"""#984. What must cross February and which buyer restrictions are already binding?"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import dispatch_support_february as feb
from .record import ROOT, VERIFY, require, read, fingerprints, write_json, digest

REG = ROOT/'references/lc_evidence_dispatch_support_balance_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*feb.FILES,feb.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_balance.py']))
SEAL,EPS,E = feb.SEAL,feb.EPS,feb.TOL
lp,ref = feb.lp,feb.book.b.two.ref
MONTHS = (*feb.TREE,'2026-04')
GROUPS = [(d,g) for d in feb.TREE for g in feb.LABELS]
QUANTITIES = ('old','feb','retained','advance','feb_to_later','flex0','pick0',
              'flex1','pick1','flex2','pick2')
ELIGIBLE = [64,91,256,320]


def signature():
    z = read(REG)
    require(z['id']==984 and z['eligible']==ELIGIBLE and tuple(z['months'])==MONTHS and
            (z['eps'],z['book'])==(EPS,E),'Original scope')
    feb.verify(read(feb.PUBLIC))
    return SEAL(fingerprints(FILES))


def originals(lab,ed):
    signed = ref.book(lab,ed)
    require(ref.canonical([signed[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Frozen data')
    base,root = (lab.parent.parent/s for s in ('交付与存量_20261226','交付与货权_20261227'))
    data = {t:[] for t in feb.TREE}
    params = read(feb.demand.buyer.PUBLIC)['parameters']
    for d,k,j,t,(x,v),seal,_,key in feb.book.b.old.dated.stream(base,root,ed,0,1):
        if d not in data:
            continue
        require(j==feb.TREE.index(d)+1 and key['sign']==2*k+1 and
                ref.canonical(seal)==signed[d,k]['inputs']['seal'],'Twin sign and address')
        with ref.control.model.installed(t,'both'):
            require(feb.demand.buyer.parameters(t.m)==params,'Unchanged marginal cost')
            p = [t.allocation(x[h],v[h]) for h in range(4)]
            price = np.column_stack([z['spot'].repeat(8**(3-h)) for h,z in enumerate(p)])
            data[d].append(np.column_stack((np.full(512,p[0]['q'][0]),price)))
    _,market,_ = feb.demand.curve.prior.original(lab,ed)
    out = {d:np.vstack(rows) for d,rows in data.items()}
    out['spot'] = np.array([market[d]['close'][0] for d in MONTHS])
    feb.book.eq(out['spot'],np.array([market[d]['settle'][0] for d in MONTHS]))
    return out


def volume_terms(v):
    """Every vector is in physical January-output units."""
    Y,I,W,add,cut,K,D = lp.layout(3)
    old = lp.A*D[0,1:].sum(0)
    delayed = D[1,1:].sum(0)
    feb_hold = delayed+K[0]
    early = D[2:,0].sum(0)
    rows = [old,feb_hold,old+feb_hold,early,delayed]
    constant = np.zeros(len(QUANTITIES))
    for m in range(3):
        f = add[m]+sum(lp.A**max(m+1-i,0)*D[i,m] for i in range(4))
        pick = -W[m]+(lp.A*W[m-1] if m else 0.)
        constant[6+2*m] = v[m,3]+v[m,7]-(lp.A*v[m,6] if m else 0.)
        rows.extend((f,pick))
    return np.stack(rows),constant


def full(v,bands):
    M,r,c,cap = lp.conditions(v,bands,'open')
    return np.vstack((M,c[0])),np.r_[r,0.],cap


def narrow(v,bands,buy,month,cols):
    M,r,cap = full(v,bands)
    H,k = volume_terms(v)
    rows = [5+month*2+j for j in cols]
    R = H[rows]
    bounds = buy[month][:,list(cols)]
    return np.vstack([M,R,-R]),np.r_[r,bounds[1]-k[rows],k[rows]-bounds[0]],cap


def prove(M,r,cap,obj):
    test = lp.optimum(M,r,obj,cap)
    if test.success:
        return np.r_[1.,test.x,0.,test.ineqlin.marginals]
    require(test.status==2,'Unresolved restricted LP')
    G,h,big = lp.slack_model(M,r,cap)
    alt = lp.optimum(G,r,h,big)
    require(alt.success,'Unresolved phase I')
    return np.r_[-1.,alt.x,alt.ineqlin.marginals]


def validate(proof,M,r,cap,obj,v,bands):
    n = M.shape[1]
    if proof[0]==1.:
        z = proof[1:n+1]
        require(proof[n+1]==0. and abs(z[9:15]).max()<=EPS,'No changes to business')
        value,low,error = signed(M,r,obj,cap,z,proof[n+2:])
        residual = lp.physical(v,bands,'open',z)
        return value,low,max(error,residual)
    require(proof[0]==-1,'Phase flag')
    G,h,big = lp.slack_model(M,r,cap)
    val,low,err = lp.check(G,r,h,big,proof[1:n+2],proof[n+2:])
    require(low>EPS,'Actual separation')
    return None,None,max(err,abs(val-low))


def signed(M,r,obj,cap,z,u):
    # Negative objectives and constants require the untruncated dual.
    require(np.isfinite(z).all() and np.isfinite(u).all(),'Finite bounds')
    mult = np.minimum(0.,u)
    lower = float(r@mult+cap*np.minimum(0.,obj-mult@M).sum())
    value = float(obj@z)
    err = max(float(np.max(M@z-r)),float(-z.min()),float(z.max()-cap),abs(value-lower))
    require(err<=EPS,'Primal-dual equality for signed objective')
    return value,lower,err


def adjustment(z,bands,price,params):
    """Separate marginal extremes form a superset, never a joint solution."""
    q0 = price[0]
    f,x = z[:,4]*q0,z[:,3]*q0
    origin = feb.demand.rhs(price[2:5],f,x,params)
    low,high = bands[:,0],bands[:,1]
    lower = np.stack((low[5::2],low[6::2]),axis=1)*q0
    upper = np.stack((high[5::2],high[6::2]),axis=1)*q0
    require((lower[:,1]>0.).all() and (upper[:,0]>0.).all(),'Positive contract, possible flexible purchases')
    L = feb.demand.rhs(price[5:8],np.maximum(lower[:,0],E),upper[:,1],params)-origin
    U = feb.demand.rhs(price[8:11],upper[:,0],lower[:,1],params)-origin
    L = np.where(lower[:,0]<=E,-np.inf,L)
    require((U>=L-EPS).all(),'Ordered Z bounds')
    return np.column_stack((L,U))


def solve_one(v,bands,buy,rows=None):
    M,r,cap = full(v,bands)
    H,k = volume_terms(v)
    certs,limits,ok,errors = [],[],[],[]
    def process(M,r,cap,obj):
        item = prove(M,r,cap,obj) if rows is None else rows[len(certs)]
        certs.append(item)
        value,lo,eps = validate(item,M,r,cap,obj,v,bands)
        errors.append(eps)
        return value,lo
    for a,b in zip(H,k,strict=True):
        u,lo = process(M,r,cap,a)
        v0,negative = process(M,r,cap,-a)
        require(u is not None and v0 is not None and u<=-v0+EPS,'Same no-change history')
        limits.append((max(0.,lo+b),-negative+b))
    for m in range(3):
        yes = []
        for cols in ((0,),(1,),(0,1)):
            matrix,rhs,big = narrow(v,bands,buy,m,cols)
            value,_ = process(matrix,rhs,big,np.zeros(matrix.shape[1]))
            yes.append(value is not None)
        require(not yes[2] or all(yes[:2]),'Joint buyer restriction')
        ok.append(yes)
    require(len(certs)==31,'All marginal and simultaneous checks')
    return np.asarray(limits),ok,max(errors),certs

def home(lab):
    return feb.home(lab).parent/'跨界对照984'


def proof_inputs(lab):
    root = feb.home(lab)
    p = root/'inputs.npz'
    stamp = read(p.with_suffix('.json'))
    require(stamp['archive']==digest(p) and stamp['code']==feb.signature(),'Original pressure matrices')
    with np.load(p,allow_pickle=False) as f:
        data = dict(f.items())
    require(feb.route.hash_inputs(data)==stamp['matrices'],'Address inputs')
    groups = {}
    receipts = {t:{} for t in feb.TREE}
    for j,(tree,tag) in enumerate(GROUPS):
        args = (lab,tree,tag,data[tree],data[tag],data[tree+'_buyer'],False)
        _,_,rec,checks = feb.process(args)
        receipts[tree][tag] = rec
        ix = np.flatnonzero(checks['triple'])
        require(len(ix)==ELIGIBLE[j] and not checks['buyer_spot'].any(),'No result filtering')
        groups[tree+'_'+tag] = ix
    require(SEAL([stamp,receipts])==read(feb.PUBLIC)['private'],'Authenticated comparison')
    return data,groups


def stats(gaps,sides,eligible,flags):
    deltas = {}
    for name,col in zip(('flex','contract'),(0,1),strict=True):
        results = []
        for j in range(3):
            xy = sides[:,5+2*j+col]-eligible[:,j,4-col,None]
            results.append([float(xy[:,0].min()),float(xy[:,1].max())])
        deltas[name] = results
    return dict(n=len(gaps),floor=sides[:,:5,0].min(0).tolist(),changes=deltas,
                hits=flags.sum(0).tolist(),all_individually=int(flags[:,:,2].all(1).sum()),
                index=[dict(above=int((lo>EPS).sum()),below=int((hi< -EPS).sum()),
                            unexcluded=int(((lo<=EPS)&(hi>=-EPS)).sum()),
                            up=float(max(0.,lo.min())),down=float(max(0.,-hi.max())))
                       for lo,hi in gaps.transpose(1,2,0)])


def process(job):
    root,name,original,v,bands,buy,ix,solve = job
    p = root/(name+'.npz')
    params = read(feb.demand.buyer.PUBLIC)['parameters']
    q0 = original[:,:1]
    curve = original[:,1:5]
    feb.book.eq(feb.buyer_ranges(v,q0,curve,original[0,5:],params),buy)
    low = curve[:,:1]*np.exp((original[:,5:]-feb.demand.B).cumsum(1))
    high = curve[:,:1]*np.exp((original[:,5:]+feb.demand.B).cumsum(1))
    price = np.column_stack((q0,curve,low,high))
    lhs = {}
    if not solve:
        with np.load(p,allow_pickle=False) as prior:
            lhs = dict(prior.items())
        require(np.array_equal(lhs['address'],ix),'All prior zero-gross cases')
    qty,gaps,hits,values = [],[],[],[]
    largest = 0.
    for h,i in enumerate(ix):
        old = None if solve else [lhs[f'c{a}'][h] for a in range(31)]
        terms,ok,err,cert = solve_one(v[i],bands,buy[i],old)
        diff = adjustment(v[i],terms,price[i],params)
        qty.append(terms)
        gaps.append(diff)
        hits.append(ok)
        largest = max(largest,err)
        if solve:
            values.append(cert)
    quantities = np.asarray(qty)
    index = np.asarray(gaps)
    passed = np.asarray(hits)
    if solve:
        certificates = {f'c{j}':np.stack(s) for j,s in enumerate(zip(*values,strict=True))}
        with p.open('xb') as f:
            np.savez_compressed(f,address=ix,levels=quantities,Z=index,hits=passed,**certificates)
    else:
        require(np.array_equal(lhs['levels'],quantities) and np.array_equal(lhs['Z'],index)
                and np.array_equal(lhs['hits'],passed),'Unchanged extrema and exclusions')
    return name,stats(index,quantities,v[ix],passed),digest(p),largest


def compute(lab,solve):
    code = signature()
    data,groups = proof_inputs(lab)
    root = home(lab)
    root.mkdir(exist_ok=True,parents=True)
    p = root/'prices.npz'
    if solve:
        first = originals(lab,'A')
        require(feb.route.hash_inputs(first)==feb.route.hash_inputs(originals(lab,'B')),'Same prices and units')
        with p.open('xb') as f:
            np.savez_compressed(f,**first)
    with np.load(p,allow_pickle=False) as f:
        copy = dict(f.items())
    jobs = []
    for tree,tag in GROUPS:
        price = np.column_stack((copy[tree],np.tile(copy['spot'],(4096,1))))
        label = tree+'_'+tag
        jobs.append((root,label,price,data[tree],data[tag],data[tree+'_buyer'],groups[label],solve))
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(process,jobs))
    require(code==signature(),'Unchanged scope')
    row = dict(id=984,code=code,private=SEAL([digest(p),*[h for _,_,h,_ in results]]),
               results={k:m for k,m,_,_ in results},error=max(v for _,_,_,v in results))
    return dict(row,sha=SEAL(row))


def verify(r):
    require(r['id']==984 and r['code']==signature() and len(r['private'])==64 and r['error']<=EPS and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],'Original check')
    for (tree,tag),n in zip(GROUPS,ELIGIBLE,strict=True):
        z = r['results'][tree+'_'+tag]
        require(z['n']==n and len(z['floor'])==5 and min(z['floor'])>=0. and
                len(z['hits'])==len(z['index'])==3,'Aggregate dimensions')
        for (f,x,both),u in zip(z['hits'],z['index'],strict=True):
            require(0<=z['all_individually']<=both<=min(f,x)<=max(f,x)<=n and
                    u['above']+u['below']+u['unexcluded']==n and
                    min(u['above'],u['below'],u['unexcluded'])>=0,'Monthly comparisons')
    return sum(ELIGIBLE)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda q:Path(q).resolve())
    selection = cli.add_mutually_exclusive_group()
    selection.add_argument('--solve',action='store_true')
    selection.add_argument('--publish',action='store_true')
    arg = cli.parse_args()
    require(arg.lab or not (arg.solve or arg.publish),'Private matrices required')
    result = compute(arg.lab,arg.solve) if arg.lab else read(PUBLIC)
    print(verify(result))
    if arg.lab:
        path = home(arg.lab)/'private.json'
        if arg.solve:
            write_json(path,result)
        require(result==read(path),'New-process verification')
    if arg.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if not arg.solve:
        require(result==read(PUBLIC),'Public receipt')
