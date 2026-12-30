"""#980. Which flexible departures are unavoidable even if both paid lots may move?"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import dispatch_support_separation as a, dispatch_bridge_states as b
from .record import ROOT, VERIFY, read, require, write_json, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_support_pickup_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*a.FILES,*b.FILES,a.PUBLIC,b.PUBLIC,b.two.ref.PUBLIC,
                            REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_support_pickup.py']))
A,L,E,R = .99,.25,.25,.09375
TOL = 1.e-10
KINDS = ('display','center','alternate','hybrid')
CASES = ('fixed','retitle','carry')
MODES = ('start','widest')
FIELDS = ('q','s','s0','x','f','i0','w0','w1','reserve','batch','f0')
SIDES = ('up','down','flat','disjoint','none')
eq = a.prev.equal


def signature():
    r = read(REG)
    require(r['id']==980 and r['constant']==dict(keep=A,late=L,reserve=E,held=R,band=a.BAND)
            and tuple(r['observations'])==KINDS and tuple(r['cases'])==CASES and
            r['tolerance']==dict(book=TOL,comparison=TOL,lp=1.e-8) and
            A==a.KEEP and a.EPS==TOL and R*2==E*(1-L),'Paid first batch and fixed gates')
    return a.SEAL(fingerprints(FILES))


def rows(t,X,V,j):
    """Recover dated commitments independently of reported stocks and observed growth."""
    m = t.m
    require((m.loss,m.late,m.e)==(A,L,E) and 1<=j<=3,'Same vintage')
    state = X[j]
    mother = X[j-1].repeat(8,axis=0)
    current = m.positive_anchor*np.exp(V[j][:,:24])
    previous = (m.positive_anchor*np.exp(V[j-1][:,:24])).repeat(8,axis=0)
    q,order,i = current[:,0],current[:,2],current[:,17]-m.qref
    q0,last,i0 = previous[:,0],previous[:,2],previous[:,17]-m.qref
    older = mother[:,5]
    due = (1-L)*last+L*older
    nxt = (1-L)*order+L*last
    eq(i0,state[:,18])
    eq(last,state[:,5])
    eq(due,state[:,19])
    eq(order,X[j+1][::8,5])
    eq(nxt,X[j+1][::8,19])
    w0,w1 = R*older,R*last
    x = due-w1+A*w0
    reserve0,reserve = E*due/A,E*nxt/A
    s0,s = i0+reserve0+w0,i+reserve+w1
    batch = (1-E)*due+reserve
    f = q+A*i0-batch-i
    f0 = q0+A*mother[:,18]-(1-E)*mother[:,19]-reserve0-i0
    eq(q+A*s0,x+f+s)
    require(min(q0.min(),w0.min(),w1.min(),order.min(),f0.min(),f.min())>0 and
            min(i.min(),i0.min(),(q-batch).min())>=-TOL,'Nonnegative original physical inputs')
    return np.column_stack((q,s,s0,x,f,i0,w0,w1,reserve,batch,f0))/q0[:,None]


def books(lab,ed):
    trees,obs = a.prev.archive(lab,ed)
    bank = a.read_paths(lab,ed,trees)
    parent = read(a.PUBLIC)
    a.verify(parent)
    recorded = read(lab/'结构续验_20261230/库存端点'/f'separation{ed}.json')
    require(a.SEAL(recorded)==parent['private'],'Prior monthly classification')
    ref = b.two.ref
    signed = ref.book(lab,ed)
    require(ref.canonical([signed[u] for u in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Original #816')
    panel,_ = b.load(lab,ed,'D')
    base,root = (lab.parent.parent/v for v in ('交付与存量_20261226','交付与货权_20261227'))
    pieces = {d:{o:[] for o in bank[d]} for d in a.DAYS}
    seen = []
    for origin,k,j,t,(x,v),seal,_,key in b.old.dated.stream(base,root,ed,0,1):
        require(signed[origin,k]['inputs']['seal']==ref.canonical(seal) and
                key['sign']==2*k+1 and j==a.prev.depth(origin),'Frozen D, signed openings')
        seen.append((origin,k))
        for h in range(len(trees[origin])):
            d = a.DAYS[a.DAYS.index(origin)+h]
            pieces[d][origin].append(rows(t,x,v,j+h))
    require(tuple(seen)==ref.PAIRS,'All 176 pairs')
    count = 0
    for d in a.DAYS:
        for o,stack in pieces[d].items():
            u = np.vstack(stack)
            eq(u[:,:5],bank[d][o])
            count += len(u)
            h = a.DAYS.index(d)-a.DAYS.index(o)
            if h<=1:
                z = panel[('first' if h==0 else 'second')+o]
                eq(u[:,5],z[:,16]/z[:,12])
                eq(u[:,8]+u[:,7],(z[:,11]-z[:,15])/z[:,12])
                eq(u[:,3],z[:,14]/z[:,12])
                eq(u[:,4],np.exp(z[:,8]))
                eq(u[:,9],2*z[:,17]/z[:,12])
            pieces[d][o] = u
    require(count==85312 and sum(len(pieces[d][d]) for d in a.DAYS)==1856,'Address count')
    return pieces,obs


def limits(obs,label):
    if label!='hybrid':
        return a.limits(obs,label)[:2]
    lo,hi,_ = a.limits(obs,'display')
    sl,sh,_ = a.limits(obs,'alternate')
    lo[1],hi[1] = sl[1],sh[1]
    return lo,hi


def bounds(v,lo,hi,case):
    """Return a closed interval of changes to f, or crossed endpoints for no possible ledger."""
    require(case in CASES and np.all(lo>0) and np.all(hi>=lo),'Observed ratios')
    q,s,s0,x,f,i0,w0,w1,reserve,batch,f0 = v.T
    k = int(case=='carry')
    ylo = np.maximum(lo[0],batch)
    left,right = -w0,w0
    if case=='fixed':
        left = right = np.zeros_like(w0)
    elif case=='retitle':
        # Offsetting early pickup by previous flexible departures leaves total stock unchanged.
        left,right = np.maximum(-w0,-f0),np.minimum(w0,i0)
    else:
        left = np.maximum(left,reserve/hi[1]-s0)
    valid = (ylo<=hi[0]+TOL)&(left<=right+TOL)&(hi[1]*(s0+k*right)>=reserve-TOL)
    # Minimize f at largest feasible previous paid lot and maximal closing stock.
    # Maximize f at smallest previous paid lot and minimal nonnegative free stock.
    lower = ylo+A*s0-x-f-A*(1-k)*right-w1-hi[1]*(s0+k*right)
    upper = hi[0]+A*s0-x-f-A*(1-k)*left+np.minimum(w1-lo[1]*(s0+k*left),-reserve-w1)
    lower = np.maximum(lower,-f)
    # Independently use the free-stock equation, entirely cancelling the paid pickup.
    def free_interval(d):
        z0 = s0+k*d
        free0 = i0-(1-k)*d
        free1min = np.maximum(0.,lo[1]*z0-reserve-2*w1)
        free1max = hi[1]*z0-reserve
        return A*free0+ylo-batch-free1max-f,A*free0+hi[0]-batch-free1min-f
    ll,lh = free_interval(left)
    rl,rh = free_interval(right)
    if valid.any():
        eq(np.maximum(rl[valid],-f[valid]),lower[valid])
        eq(lh[valid],upper[valid])
        require((ll[valid]>=rl[valid]-TOL).all() and (lh[valid]>=rh[valid]-TOL).all(),
                'Endpoints cannot reverse')
    same = (lo[1]*s0<=hi[0]+A*s0-x+TOL)&(hi[1]*s0>=reserve+w1-TOL)&(hi[0]>=batch-TOL)
    # With both lots unchanged and free f, the end stock must cover reserve and paid lots.
    same &= (hi[0]+A*s0-x>=reserve+w1-TOL)
    return np.where(valid,lower,1.),np.where(valid,upper,-1.),same


def lp(row,lo,hi,case):
    """Use five explicit levels y, f*, W0*, W1*, S1* and a signed physical balance."""
    q,s,s0,x,f,i0,w0,w1,reserve,batch,f0 = row
    k = int(case=='carry')
    base = s0-k*w0
    due = x+w1-A*w0
    limits0 = dict(fixed=(w0,w0),retitle=(max(0.,w0-f0),min(2*w0,w0+i0)),carry=(0.,2*w0))
    if hi[0]<batch-TOL:
        return None
    params = dict(A_eq=[[1,-1,A*(k-1),1,-1]],b_eq=[due-A*base],
                  A_ub=[[0,0,-hi[1]*k,0,1],[0,0,lo[1]*k,0,-1],[0,0,0,1,-1]],
                  b_ub=[hi[1]*base,-lo[1]*base,-reserve],
                  bounds=[(min(hi[0],max(lo[0],batch)),hi[0]),(0,None),
                          limits0[case],(0,2*w1),(0,None)],
                  method='highs',options={'dual_feasibility_tolerance':1.e-10,
                                          'primal_feasibility_tolerance':1.e-10})
    r = [linprog([0,j,0,0,0],**params) for j in (1,-1)]
    if all(z.status==2 for z in r):
        return None
    require(all(z.success for z in r),'Independent LP converged')
    return np.array([z.x[1]-f for z in r])

def evaluate(v,lo,hi,case):
    l,h,stable = bounds(v,lo,hi,case)
    good = l<=h+TOL
    distance = np.where(good,np.maximum(0.,np.maximum(l,-h)),np.inf)
    effect = a.movement(l,h)
    chosen = {0}
    if good.any():
        chosen.update((int(np.argmin(distance)),int(np.argmin(np.where(good,l,np.inf))),
                       int(np.argmax(np.where(good,h,-np.inf)))))
    if not good.all():
        chosen.add(int(np.nonzero(~good)[0][0]))
    for i in sorted(chosen):
        check = lp(v[i],lo,hi,case)
        require((check is not None)==good[i],'Same feasibility in levels')
        if check is not None:
            require(abs(check-[l[i],h[i]]).max()<=1.e-8,'Independent extrema')
    require((~stable|good).all(),'Original contracts feasible under relaxation')
    return dict(effect=effect,valid=int(good.sum()),unchanged=int(stable.sum()),checked=sorted(chosen),
                excluded=int((~good).sum()),positive=int((good&(l>TOL)).sum()),
                negative=int((good&(h< -TOL)).sum()),zero=int((good&(l<=TOL)&(h>=-TOL)).sum()))


def summarize(records,case):
    rows = [z[case] for z in records.values()]
    counts = {k:sum(int(z['effect']['side']==k) for z in rows) for k in SIDES}
    return dict(sides=counts,unchanged=sum(int(z['unchanged']>0) for z in rows),
                addresses=sum(z['valid']+z['excluded'] for z in rows),
                lp_checks=sum(len(z['checked']) for z in rows),
                march=[records[d][case]['effect']['bound'] for d in ('2025-03','2026-03')],
                signs=[records[d][case]['effect']['side'] for d in ('2025-03','2026-03')])


def edition(lab,ed):
    data,obs = books(lab,ed)
    private,result = {},{}
    for mode in MODES:
        private[mode],result[mode] = {},{}
        for name in KINDS:
            records = {}
            for d,parts in data.items():
                origins = [d] if mode=='start' else list(parts)
                v = np.vstack([parts[o] for o in origins])
                lo,hi = limits(obs[d],name)
                r = {c:evaluate(v,lo,hi,c) for c in CASES}
                for row in r.values():
                    require(row['positive']+row['negative']+row['zero']==row['valid'] and
                            row['valid']+row['excluded']==len(v),'Every original branch retained')
                for c in CASES[1:]:
                    old,new = (r[t]['effect']['bound'] for t in ('fixed',c))
                    require(old is None or (new is not None and new<=old+TOL),'Frozen opening nested')
                records[d] = dict(origins=[[o,len(parts[o])] for o in origins],**r)
            result[mode][name] = {c:summarize(records,c) for c in CASES}
            private[mode][name] = records
    return result,private


def verify(r):
    require(r['id']==980 and r['code']==signature() and len(r['private'])==64 and
            r['sha']==a.SEAL({k:v for k,v in r.items() if k!='sha'}),'Original signature')
    for mode,num in zip(MODES,(1856,85312),strict=True):
        for name in KINDS:
            row = r['results'][mode][name]
            for case in CASES:
                z = row[case]
                require(z['addresses']==num and 22<=z['lp_checks']<=110 and
                        0<=z['unchanged']<=22 and z['unchanged']==row['fixed']['unchanged'] and
                        sum(z['sides'].values())==22 and set(z['sides'])==set(SIDES) and
                        min(z['sides'].values())>=0 and z['sides']['flat']>=row['fixed']['sides']['flat']
                        and len(z['march'])==len(z['signs'])==2,'Scope, constraints, exclusions')
                for dist,sign in zip(z['march'],z['signs'],strict=True):
                    require(sign in SIDES and (dist is None if sign=='none' else
                            0<=dist<=TOL if sign=='flat' else dist>TOL),'Signed minimum adjustment')
    return r['results']['widest']['display']['carry']


def compute(lab,publish):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private inputs')
    code = signature()
    rows = [edition(lab,ed) for ed in 'AB']
    require(rows[0]==rows[1] and code==signature(),'Independent dated books and code')
    for ed,(_,table) in zip('AB',rows,strict=True):
        p = lab/'结构续验_20261230/库存端点'/f'paid_bounds{ed}.json'
        if publish and not p.exists():
            write_json(p,table)
        require(read(p)==table,'Same private failures and witnesses')
    result,private = rows[0]
    out = dict(id=980,code=code,private=a.SEAL(private),results=result)
    return dict(out,sha=a.SEAL(out))


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda d:Path(d).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Two private audits required')
    report = compute(args.lab,args.publish) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,report)
    require(read(PUBLIC)==report,'Signed summary')
