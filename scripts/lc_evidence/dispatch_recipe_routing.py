"""#923. Same-order dedicated routing screens, with no new policy or equilibrium."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_industry_routes as tables, dispatch_industry_sequence as seq,
               dispatch_industry_scale as scale, emp_anchor as anchor, contract_pool as pools)
from .record import ROOT, VERIFY, read, require, digest, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_recipe_routing_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*seq.FILES, seq.PUBLIC, *scale.FILES, scale.PUBLIC,
                            anchor.DOC, Path(anchor.__file__).resolve(), Path(pools.__file__).resolve(),
                            REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_recipe_routing.py']))
ref, trace, basis = seq.ref, seq.trace, seq.basis
D = ref.signed
W = np.array(anchor.PLAN['shares'])
MIX = np.array(pools.TOLL)
K = np.array([.1875/.99, .5625+.0625/.99, .1875])
EPS = 1.e-12
WIDTH = dict(printed=.5, wide=5.)
MULT = dict(gross=.875, net=1.)
SIZES = (17, 4096, 3)
N = SIZES[0]*SIZES[1]


def signature():
    p = read(REG)
    require(p['id']==923 and p['half']==list(WIDTH.values()) and p['eta']==list(MULT.values())
            and pools.CASE['headroom']==MULT['gross'] and pools.CASE['advance']==.25
            and pools.CASE['second']==.25 and np.array_equal(MIX,[.6,.2,.2])
            and (W>0).all() and abs(W.sum()-1.)<EPS and scale.NAMES==tuple(anchor.PLAN['primary']),
            'Frozen design, routing, and scale cases')
    seq.verify(read(seq.PUBLIC))
    scale.verify(read(scale.PUBLIC))
    return basis.canonical(fingerprints(FILES))


def tree(study, run, lanes, hashes, record, day, k):
    """Read only the converged raw controls with the authenticated #816 ancestry."""
    folder = run/D.ARM/D.RULE/f'lane{k%4}'/day/f'pair{k}'
    row = read(folder/'audit.json')
    require(digest(folder/'audit.json')==hashes[day,k] and row['passed'], 'Accepted #607 tree')
    last = row['steps'][-1]
    month,h = D.source.market.market.opening(day)
    seal = dict(id=607,arm=D.ARM,rule=D.RULE,day=day,pair=k,sign=2*k+1,month=month,layer=h-1,
                source=row['source'],audit=hashes[day,k],tree=last['sha'],step=last['label'],**lanes[k%4])
    require(h==2 and record['inputs']['seal']==ref.canonical(seal),'One dynamic origin, no static third month')
    key = D._key(study/'交付与存量_20261226',day,k,1,seal)
    D.source.clock._accepted(row,key,row['source'])
    return D.solver.load(folder/(last['label']+'.npz'),last['sha'])


def batch(c, prior, older):
    """Current fresh lot plus early production, before partitioning by ownership."""
    due = .75*prior+.25*older
    fresh = .75*due
    early = .25*(.75*c+.25*prior)/.99
    b = fresh+early
    trace.same(b, K[0]*c+K[1]*prior+K[2]*older)
    return b


def expand(x, v, levels, old):
    q0,c0,p0 = x[0][0,[4,5,16]]
    require(q0>c0>0 and p0>0 and x[0][0,19]==c0,'Positive native anchors')
    cols = []
    for j in (1,2,3):
        prev,due = x[j][:,[5,19]].T
        older = (due-.75*prev)/.25
        c = c0*np.exp(v[j][:,2])
        trace.same(prev,np.repeat(c0*np.exp(v[j-1][:,2]),8))
        trace.same(older,np.repeat(x[j-1][:,5],8))
        sign = np.tile(ref.state.SIGNS[1::2,0],8**(j-1))
        require((sign*(x[j][:,0]-x[j][:,23])>0).all(),'First innovation and address order')
        b = batch(c,prev,older)
        q = q0*np.exp(v[j][:,0])
        picked = due-.09375*prev+.99*.09375*older
        require((np.minimum.reduce([c,prev,older,b,q-b,picked])>0).all(),'Positive cohorts')
        for name,z in [('q',q),('picked',picked),('spot',p0*np.exp(v[j][:,4]))]:
            trace.same(np.repeat(z,8**(3-j)),levels[name][:,j])
        if j==1:
            for name,z in [('q',q),('batch',b),('c',c),('c_prev',prev),('c_prev2',older)]:
                trace.same(z/levels['q'][::64,0],old[:,4+trace.FIELDS.index(name)])
        cols.append(np.repeat(np.column_stack([c,b,prev,older]),8**(3-j),axis=0))
    c,b,prev,older = np.stack(cols,axis=1).transpose(2,0,1)
    trace.same(prev[:,1:],c[:,:2])
    trace.same(older[:,2],c[:,0])
    return np.stack([c,b],axis=-1), (float(q0),float(c0))


def archive(lab, ed):
    study = lab.parent.parent
    run = study/'交付与货权_20261227'/'runs607'
    old = trace.load(run.parent)[1]['both_i1_near']
    source = basis.folder(lab)/f'sequence_levels{ed}.json'
    require(digest(source)==read(seq.PUBLIC)['levels'],'Complete #850 archive')
    book,_,proof = seq.source.production._source(lab,ed)
    seq_data = read(source)
    require(proof==seq_data['proof'],'Same input signs and histories')
    lanes = D.source._lanes(run,D.RULE)
    origin = read(run/D.ARM/D.RULE/'lane0/index.json')['origin']
    hashes = D.source.clock._sealed(run,D.RULE,origin,set(ref.PAIRS))
    windows = [d for d,n in seq.calendar().items() if n==3]
    arrays,anchors = [],set()
    for day in windows:
        levels = {n:np.asarray(a,float) for n,a in seq_data['levels'][day].items()}
        seq.source._check_path(levels,{k:a[::64,:2] for k,a in levels.items()})
        parts = []
        for k in range(8):
            x,v = tree(study,run,lanes,hashes,book[day,k],day,k)
            part,center = expand(x,v,{n:a[512*k:512*(k+1)] for n,a in levels.items()},
                                 old[ref.DAYS.index(day)][8*k:8*(k+1)])
            parts.append(part)
            anchors.add(center)
        arrays.append(np.dstack([levels['q'][:,1:],levels['spot'][:,1:],np.concatenate(parts)]))
    raw = np.stack(arrays)
    require(len(anchors)==1 and raw.shape==SIZES+(4,) and D.source._lanes(run,D.RULE)==lanes,
            'One D calibration for all signed arrays')
    q0,c0 = anchors.pop()
    d = .5*(.75+.25/.99)*c0/q0
    require((W-d*MIX>0).all(),'Positive own slots')
    return windows,raw,d,proof


def limits(lo, hi, g):
    """Exact max min_i y_i/g_i / sum(y), and the separate tonnes cap.

    For z=min y_i/g_i the smallest compatible y is max(lo,g*z).
    Its sum divided by z is nonincreasing. Hence take the largest possible z.
    """
    require(lo.shape==hi.shape==g.shape and lo.shape[-1]==3
            and np.isfinite([lo,hi,g]).all() and (lo>0).all() and (lo<=hi).all()
            and (g>0).all(),'Same three positive route intervals and weights')
    cap = (hi/g).min(axis=-1)
    y = np.maximum(lo,g*cap[...,None])
    require(np.all(y<=hi*(1+EPS)),'Attained at one vector of reported quantities')
    return cap/y.sum(axis=-1), cap


def fixed(q1, toll, lo, hi, g, cap):
    """Prefix feasibility with one tonnes/unit ratio fixed by the first total only.

    Let z be the reciprocal observed first total. First route shares r must sum
    to one, satisfy lo*z <= r <= hi*z and r >= g*T1/q1. At j>1 the only
    extra lower bound on z is Tj/(q1*cap_j). Take the smallest admissible z.
    """
    share = toll[:,:1]*g/q1[:,None]
    z = toll/(q1[:,None]*cap)
    z[:,0] = np.maximum(1./hi.sum(),(share/hi).max(axis=1))
    z = np.maximum.accumulate(z,axis=1)
    need = np.maximum(lo*z[...,None],share[:,None,:]).sum(axis=2)
    return need>1.+EPS


def first(failed):
    require(failed.shape[-1]==3 and failed.dtype==bool,'Three dated flags')
    return np.where(failed.any(-1),failed.argmax(-1)+1,0)


def direct(q, b, c):
    """Mechanical removal, not a reallocation of the prepurchased or held stock."""
    original = .5*b
    remove = .5*c[:,:1]*K
    residual = original-remove
    require(q.shape==b.shape==c.shape and q.shape[-1]==3 and np.isfinite([q,b,c]).all()
            and (c>0.).all() and (q>b).all() and (residual>0.).all(),'Intact signed order history')
    return original,residual,remove


def screens(q, c, b, lo, hi, g):
    original,residual,removal = direct(q,b,c)
    share,cap = limits(lo,hi,g)
    flags = {}
    for prefix,t in (('original',original),('removed',residual)):
        month = t/q>share+EPS
        anchored = fixed(q[:,0],t,lo[0],hi[0],g[0],cap)
        require(np.array_equal(month[:,0],anchored[:,0]),'Identical first monthly test')
        flags[prefix] = np.column_stack([first(month),first(anchored)])
    cut = ((original-q*share)/removal).max(axis=1)
    a,r = flags['original'],flags['removed']
    require(np.all((r==0)|((a>0)&(a<=r))),'No new violations on mechanical removal')
    return a,r,cut,share,cap


def paired(spot,c,flag,first_hit):
    """Flip only first demand. Each row retains its opening, ore, other sign and suffix."""
    require(spot.shape==c.shape==flag.shape==first_hit.shape and spot.ndim==2 and spot.shape[1]==4096
            and np.isin(first_hit,[0,1,2,3]).all() and (first_hit[flag]>1).all()
            and flag.dtype==bool and (spot>0).all() and (c>0).all(),'Complete paired histories')
    low = np.arange(4096).reshape(8,8,64)[:,:4].ravel()
    high = low+256
    increase = c[:,high]>c[:,low]+EPS
    diff = np.log(spot[:,high]/spot[:,low])
    plus,minus = flag[:,high],flag[:,low]
    out = {}
    for key,m in [('up',diff>EPS),('flat',abs(diff)<=EPS),('down',diff < -EPS)]:
        # Post-screen accounting: a move from current failure to later
        # failure does not create an additional exclusion.
        transitions = np.zeros((4,4),dtype=int)
        np.add.at(transitions,(first_hit[:,low][m],first_hit[:,high][m]),1)
        out[key] = dict(n=int(m.sum()),orders_up=int((m&increase).sum()),
                        original_transitions=transitions.tolist(),
                        both=int((m&plus&minus).sum()),negative_only=int((m&minus&~plus).sum()),
                        positive_only=int((m&plus&~minus).sum()),
                        positive_only_orders_up=int((m&plus&~minus&increase).sum()))
    return out


def counts(f):
    return [int((f==i).sum()) for i in range(4)]


def summary(a, r, spot, c):
    restored = (a>1)&(r==0)
    first_free = (a!=1).all(axis=1)
    blocked = (a>0).all(axis=1)
    return dict(original=counts(a),removed=counts(r),future_only_removed=counts(a*restored),
                original_no_path=int(blocked.sum()),removed_no_path=int((r>0).all(axis=1).sum()),
                first_all_clear_then_no_path=int((blocked&first_free).sum()),
                first_some_clear_then_no_path=int((blocked&(a!=1).any(axis=1)).sum()),
                windows_with_removable_future=int(restored.any(axis=1).sum()),
                pairs=paired(spot,c,restored,a))


def overlap(q, lo, hi):
    """D quantities at all three dates, one conversion, no capacity restrictions."""
    return (lo.sum(axis=1)/q).max(1)<=(hi.sum(axis=1)/q).min(1)*(1.+EPS)


def evaluate(raw, windows, table, d, width):
    q,spot,c,b = np.moveaxis(raw,-1,0)
    ix = np.array([table['month'].index(day) for day in windows])[:,None]+np.arange(3)
    days = np.array(table['month'])[ix]
    require(all(list(row)==list(ref.DAYS[ref.DAYS.index(day):ref.DAYS.index(day)+3])
                for day,row in zip(windows,days,strict=True)),'All 51 dates from the same edition')
    y = table['q'][ix]
    lo,hi,u = y-width,y+width,(table['rate'][ix]-.5)/100.
    same = np.array([overlap(q[i],lo[i],hi[i]) for i in range(len(windows))])
    direct_bound = limits(lo,hi,np.broadcast_to(MIX,lo.shape))[0]
    exceeds = .5*b/q>direct_bound[:,None,:]+EPS
    result = dict(totals_overlap=int(same.sum()),totals_windows=int(same.any(1).sum()),
                  direct_only=counts(first(exceeds)))
    data = dict(total_overlap=same, direct_fail=first(exceeds), lo=lo,hi=hi,u=u)
    for name,eta in MULT.items():
        g = W*u/(eta*d)
        values = [screens(q[i],c[i],b[i],lo[i],hi[i],g[i]) for i in range(len(windows))]
        a,r,cut,share,cap = [np.stack(v) for v in zip(*values,strict=True)]
        data.update({name+'_'+k:v for k,v in dict(original=a,removed=r,cut=cut,
                     share=share,tonnes=cap,bottleneck=(hi/g).argmin(-1)).items()})
        outcome = {m:summary(a[:,:,i],r[:,:,i],spot[:,:,0],c[:,:,0])
                   for i,m in enumerate(('monthly','fixed'))}
        future = (a>1)&(r==0)
        cuts = cut[future[:,:,0]]
        require(not cuts.size or (cuts.min()>0 and cuts.max()<=1.+1.e-9),'Removable share range')
        bottleneck = (hi/g).argmin(-1)
        route = [sum(int(((a[:,:,0]==h+1)&(bottleneck[:,h,None]==i)).sum())
                     for h in range(3)) for i in range(3)]
        outcome.update(first_monthly_route=route,
                       rate_conflict_windows=int((u>eta+EPS).any((1,2)).sum()),
                       shared_future=int(future.all(2).sum()),
                       cut_range=[float(cuts.min()),float(cuts.max())] if cuts.size else [])
        result[name] = outcome
    return result,data


def save(path,arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with path.open('xb') as f:
            np.savez_compressed(f,**arrays)
    with np.load(path,allow_pickle=False) as f:
        require(set(f.files)==set(arrays) and all(np.array_equal(f[k],v) for k,v in arrays.items()),
                'No change to sealed private arrays')
    return digest(path)


def run(lab, ed):
    target = lab/'结构续验_20261230'/'实物新证'/'连续批次'
    require(target.resolve()==target and not target.is_relative_to(ROOT) and ed in ('A','B'),
            'Private routing receipts only')
    empirical = anchor.verify_source()
    panels,source = tables.load(lab)
    windows,raw,d,proof = archive(lab,ed)
    arrays = dict(windows=np.array(windows),raw=raw,d=np.array(d))
    public = {}
    for label,width in WIDTH.items():
        public[label],private = evaluate(raw,windows,panels['single29'],d,width)
        arrays.update({label+'_'+k:v for k,v in private.items()})
    result = dict(input=basis.canonical([source,empirical,proof,read(seq.PUBLIC)['levels']]),
                  private=save(target/f'paths{ed}.npz',arrays),cases=public)
    basis.seal(target/f'paired{ed}.json',result)
    return result


def build(lab):
    stamp = signature()
    a,b = [run(lab,ed) for ed in 'AB']
    require(a==b and signature()==stamp,'A/B controls, report and checks must agree')
    return dict(id=923,code=stamp,windows=17,paths=N,**a)


def check_case(row):
    for field in ('original','removed','future_only_removed'):
        a = row[field]
        require(len(a)==4 and sum(a)==N and all(type(i) is int and 0<=i<=N for i in a),
                'Exhaustive address accounting')
    f = row['future_only_removed']
    n = sum(f[2:])
    require(f[1]==0 and all(i<=j for i,j in zip(f[2:],row['original'][2:]))
            and row['removed'][0]-row['original'][0]>=n and
            0<=row['removed_no_path']<=row['original_no_path']<=17 and
            0<=row['first_all_clear_then_no_path']<=row['first_some_clear_then_no_path']
            <=row['original_no_path'] and 0<=row['windows_with_removable_future']<=min(17,n)
            and n<=4096*row['windows_with_removable_future']
            and bool(n)==bool(row['windows_with_removable_future']),'Monotonic subtraction and window counts')
    pairs = row['pairs']
    require(set(pairs)=={'up','flat','down'} and sum(p['n'] for p in pairs.values())==N//2
            and sum(2*p['both']+p['positive_only']+p['negative_only'] for p in pairs.values())==n,
            'All matching control and treatment nodes')
    pooled = np.zeros((4,4),dtype=int)
    for p in pairs.values():
        m = np.array(p['original_transitions'])
        require(m.shape==(4,4) and m.dtype.kind=='i' and m.min()>=0 and m.sum()==p['n'],
                'First failure transitions, negative to positive')
        pooled += m
        require(0<=p['positive_only_orders_up']<=min(p['positive_only'],p['orders_up'])
                and p['orders_up']<=p['n'] and min(p['both'],p['negative_only'],p['n'])>=0
                and p['positive_only']+p['negative_only']+p['both']<=p['n'],'Matched switches')
    require(np.array_equal(pooled.sum(0)+pooled.sum(1),row['original']),'Every original path once')
    return n


def verify(z):
    require(z['id']==923 and z['code']==signature() and z['windows']==17 and z['paths']==N
            and len(bytes.fromhex(z['private']))==len(bytes.fromhex(z['input']))==32
            and set(z['cases'])==set(WIDTH),'Signed two-edition routing audit')
    old = {}
    for label in WIDTH:
        case = z['cases'][label]
        require(0<=case['totals_windows']<=min(17,case['totals_overlap']) and
                case['totals_overlap']<=4096*case['totals_windows'] and
                len(case['direct_only'])==4 and sum(case['direct_only'])==N
                and min(case['direct_only'])>=0,'Pure total and direct ceilings')
        for mode in MULT:
            a = case[mode]
            m,f = [check_case(a[k]) for k in ('monthly','fixed')]
            cuts = a['cut_range']
            require(0<=a['rate_conflict_windows']<=17 and 0<=a['shared_future']<=min(m,f)
                    and ((not cuts and not m) or (len(cuts)==2 and m>0 and 0<cuts[0]<=cuts[1]<=1.+1.e-9))
                    and len(a['first_monthly_route'])==3 and min(a['first_monthly_route'])>=0
                    and sum(a['first_monthly_route'])==N-a['monthly']['original'][0],
                    'Coverage of cuts, branches and limiting route')
            for k in ('monthly','fixed'):
                for t in ('original','removed'):
                    v = a[k][t]
                    require(v[0]>=old.get((mode,k,t),0) and
                            v[0]>=case['gross'][k][t][0] and v[1]==a['monthly'][t][1],
                            'No losses from more measurement room, same initial failure')
                    old[mode,k,t] = v[0]
    return {n:{k:[z['cases'][n][k][i]['original'] for i in ('monthly','fixed')] for k in MULT}
            for n in WIDTH}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda x:Path(x).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Both local archives required for release')
    report = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.publish:
        basis.seal(PUBLIC,report)
    if PUBLIC.exists():
        require(report==read(PUBLIC),'Exact aggregate replication')
