"""#858. Matched early decisions from already signed finite D equilibria."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_depth_review as five, dispatch_industry_sequence as seq,
               dispatch_six_release as six, dispatch_warm_release as projected)
from .record import ROOT, VERIFY, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_dispatch_industry_depth_20261229.json'
PUBLIC = VERIFY/REG.name
PARENT = VERIFY/'lc_evidence_dispatch_rolling_review_20261229.json'
FILES = list(dict.fromkeys([*seq.FILES, *five.FILES, *six.FILES, *projected.FILES,
                            seq.PUBLIC, six.PUBLIC, projected.PUBLIC, PARENT, REG,
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_depth.py']))
DAYS = ('2025-07', '2026-01', '2026-02', '2026-03', '2026-04', '2026-05', '2026-06')
CORRECTED = (4, 5)
LEVEL = ('P','F','B','H','Q','I','hI','hD','hF')
directions = seq.trace.old.prior.directions
canonical = seq.basis.canonical


def signature():
    require(read(REG)['id']==858 and seq.trace.old.BAND==.01 and
            [seq.calendar()[d] for d in DAYS]==[3,3,3,2,3,2,1], 'Registered calendar')
    return canonical(fingerprints(FILES))


def headers(root,origin):
    review = read(root/'depth_review.json')
    require(review['id']==613 and review['sha256_lf']==fingerprints(five.FILES)
            and review['summary']['both']['passed']==56, 'Signed #613 aggregate')
    stamp = fingerprints(five.d5.FILES)
    for k in range(8):
        p = root/'runs613full/both'/f'pair{k}'
        head = dict(id=613,arm='both',pair=k,origin=origin,sha256_lf=stamp)
        entries = [dict(day=d,passed=True,sha=digest(p/d/'audit.json')) for d in DAYS]
        require(read(p/'registration.json')==head and read(p/'index.json')==dict(head,entries=entries)
                and read(p/'review.json')==dict(index=digest(p/'index.json'),edition='B',passed=7)
                and digest(p/'review.json')==review['receipts'][f'both{k}'], 'Complete B receipts')
    ranks = {}
    stamp = fingerprints(six.six.FILES)
    for i in range(7):
        p = root/'runs627/both'/f'rank{i}'
        h = read(p/'registration.json')
        d = h['day']
        require(h['id']==627 and h['rank']==i and h['arm']=='both' and h['sha256_lf']==stamp
                and h['position']==DAYS.index(d) and h['layer']==1+int(d=='2026-03')
                and h['reference']==digest(root/'runs619/both'/f"position{h['position']}"/'review.json')
                and h['before']==read(root/'runs613full/both/pair0'/d/'audit.json')['delayed'],
                'Original #627 order and opening')
        ranks[d] = p
    require(set(ranks)==set(DAYS) and ranks[DAYS[0]].name=='rank0', 'All pair-zero starts')
    pool,_ = projected.group.pool(root,projected.run.FILES)
    require(all(read(projected.PUBLIC)[k]==v for k,v in pool.items()), 'Original interior and rescue receipts')
    return ranks


def gate(rows,k,n,passed=True):
    require([a['sign'] for a in rows]==[2*k+1,2*k] and all(a['branches']==n and
            a['passed'] is passed and 0<=a['limit']<=1.e-8 for a in rows), 'Both original signs')


def opening(base,root,d,k,j,book):
    lane = f'lane{k%4}'
    rel = Path(lane)/d/f'pair{k}'
    keyfile = base/'前期载荷571/i1_near'/rel/'audit.json'
    key = read(keyfile)['key']
    folder = root/'runs607/both/i1_near'
    a = read(folder/rel/'audit.json')
    step = a['steps'][-1]
    seal = dict(id=607,arm='both',rule='i1_near',day=d,pair=k,sign=2*k+1,
                month=key['month'],layer=j,source=digest(keyfile),audit=digest(folder/rel/'audit.json'),
                tree=step['sha'],step=step['label'],index=digest(folder/lane/'index.json'),
                review=digest(folder/lane/'review.json'))
    require((key['day'],key['layer'],key['sign'])==(d,j,2*k+1) and a['passed'] and a['arm']=='both'
            and a['source']==seal['source'] and step['label'] in ('direct','retry')
            and book[d,k]['inputs']['seal']==canonical(seal), 'Signed #816 opening')
    gate(step['checks'],k,9360)
    p = root/'runs613full/both'/f'pair{k}'/d
    b = read(p/'audit.json')
    require(b['passed'] and (b['day'],b['sign'],b['layer'],b['source'])==(d,2*k+1,j,seal['audit']),
            'Matched #613 parent')
    gate(b['checks'],k,74896)
    return [(folder/rel/(step['label']+'.npz'),step['sha'],b['warm']),
            (p/'candidate.npz',b['sha'],b['delayed'])]


def deeper(p,k,passed=True):
    head = read(p/'registration.json')
    row = six.six.signed(p,head)
    gate(row['checks'],k,599184,passed)
    require(row['passed'] is passed, 'Do not recode rejected terminal decisions')
    return p/'tree.npz',read(p/'trial.json')['sha'],row['after']


def recover(t,record,j,state=None):
    path,sha,snapshot = record
    require(digest(path)==sha, 'Archive bytes')
    with np.load(path,allow_pickle=False) as f:
        x,v = [[f[name+str(i)] for i in range(4)] for name in ('x','v')]
    if state is not None:
        require(np.array_equal(x[0],state[0]) and
                all(np.array_equal(u[:,:4],w[:,:4]) for u,w in zip(x,state,strict=True)),
                'Exact opening and all exogenous addresses')
    prior = t.s
    try:
        t.s = x[0][0].copy()
        with seq.ref.control.model.installed(t,'both'):
            levels = {}
            for i in range(4):
                require(x[i].shape==(8**i,27) and v[i].shape==(8**i,32) and
                        all(u.dtype==np.float64 and np.isfinite(u).all() for u in (x[i],v[i])),
                        'Full dynamic prefix')
                levels[i] = seq.source._level(t,x[i],v[i])
                if i:
                    seq.source._inherit(t,x[i-1],levels[i-1],x[i],levels[i])
    finally:
        t.s = prior
    paths = seq.source._paths(levels)
    y = seq.original.panel(paths)[:,j-1:]
    np.testing.assert_allclose(y[::8**(3-j),0].mean(0),snapshot['mean'],rtol=0.,atol=1.e-11)
    policies = []
    for i,(g,z) in levels.items():
        a = np.column_stack([np.log(u) for u in (g['spot'],g['forward'],g['forward']/g['spot'],
                                                 z['planned'],g['q'],g['stock'])]+[z['h'],v[i]])
        policies.append(np.repeat(a,8**(3-i),axis=0))
    return x,paths,(np.stack(policies,axis=1),y)


def prefix(y,k):
    """Remove only yet-unseen innovations, retaining the delayed pre-target shock."""
    require(y.ndim==3 and 1<=k<=y.shape[1]<=3 and y.shape[2]==4, 'Dynamic months')
    step = 8**(y.shape[1]-k)
    short = y[::step,:k]
    require(np.array_equal(np.repeat(short,step,axis=0),y[:,:k]), 'Exact ancestor order')
    return short


def contrast(a,b,truth):
    require(a.shape==b.shape and a.shape[1:]==truth.shape and a.ndim==3 and a.shape[-1]==4
            and len(a)>0 and np.isfinite(a).all() and np.isfinite(b).all()
            and np.isfinite(truth).all(), 'Paired finite paths')
    joint = {}
    for name,cols in seq.original.AXES.items():
        for label in ('direction','close'):
            def hit(u):
                match = directions(u)==directions(truth)
                if label=='close':
                    match &= abs(u-truth)<=seq.trace.old.BAND
                return match[:,:,cols].all((1,2))
            old,new = hit(a),hit(b)
            joint[name+'_'+label] = [int(z.sum()) for z in (old,new,old&new)]
    old,new = [seq.dictionary(directions(u[:,:,[0,3]])) for u in (a,b)]
    gaps = [float(np.min(np.max(abs((u-truth)[:,:,[0,3]]),axis=(1,2)))) for u in (a,b)]
    distance = float(np.max(abs((b-a)[:,:,[0,3]])))
    require(abs(gaps[0]-gaps[1])<=distance+1.e-12, 'Nearest-path triangle inequality')
    return dict(addresses=len(a),joint=joint,dictionary=[old,new],nearest=gaps,peak=distance,
                lower=gaps[0]-distance,changes=summary(b-a),
                flips=(directions(a)!=directions(b)).sum(0).tolist())


def summary(delta):
    require(np.isfinite(delta).all(), 'Finite paired shift')
    return dict(mean=delta.mean(0).tolist(),mae=np.abs(delta).mean(0).tolist(),
                peak=np.abs(delta).max(0).tolist())


def pair(a,b,obs):
    left,right = a[0],b[0]
    require(left.shape==right.shape and left.shape[1:]==(4,len(LEVEL)+32), 'Native policies')
    delta = right-left
    steps = {str(k):contrast(prefix(a[1],k),prefix(b[1],k),obs[:k])
             for k in range(1,len(obs)+1)}
    return dict(steps=steps,levels=summary(delta[:,:,:len(LEVEL)]),
                controls=np.abs(delta[:,:,len(LEVEL):]).max((0,2)).tolist())


def combine(items):
    # Within a date every opening and branch has equal mass. Dates have equal weight.
    return {n:(np.max if n=='peak' else np.mean)([a[n] for a in items],axis=0).tolist()
            for n in ('mean','mae','peak')}


def pool(rows):
    out = dict(levels=combine([a['levels'] for a in rows]),
               controls=np.max([a['controls'] for a in rows],axis=0).tolist(),steps={})
    for key in ('1','2','3'):
        group = [a['steps'][key] for a in rows if key in a['steps']]
        counts = {}
        for target in group[0]['joint']:
            m = np.array([a['joint'][target] for a in group])
            flags = m>0
            counts[target] = dict(paths=m.sum(0).tolist(),starts=flags.sum(0).tolist(),
                                  gained=int((~flags[:,0]&flags[:,1]).sum()),
                                  lost=int((flags[:,0]&~flags[:,1]).sum()))
        out['steps'][key] = dict(n=len(group),addresses=sum(a['addresses'] for a in group),
                dictionary=np.sum([a['dictionary'] for a in group],axis=0).tolist(),joint=counts,
                min_nearest=np.min([a['nearest'] for a in group],axis=0).tolist(),
                max_shift=max(a['peak'] for a in group),min_lower=min(a['lower'] for a in group),
                excluded=sum(a['lower']>seq.trace.old.BAND+1.e-12 for a in group),
                flips=np.sum([a['flips'] for a in group],axis=0).tolist(),
                changes=combine([a['changes'] for a in group]))
    return out


def stack(trees,keys):
    return tuple(np.concatenate([trees[k][i] for k in keys]) for i in (0,1))


def batch(lab,ed,truth):
    base,root = (lab.parent.parent/p for p in ('交付与存量_20261226','交付与货权_20261227'))
    book,_,proof = seq.source.production._source(lab,ed)
    levels = seq.basis.folder(lab)/f'sequence_levels{ed}.json'
    counts = levels.with_name(f'sequence{ed}.json')
    prior = read(seq.PUBLIC)
    require(digest(levels)==prior['levels'] and digest(counts)==prior['private'], 'Exact #850 edition')
    raw = read(levels)
    require(raw['proof']==proof, 'Original controls and quantity panel')
    history = read(counts)['rows']
    t,_,origin = seq.ref.signed.solver.prepare(base,'i1_near',ed)
    ranks = headers(root,origin)
    rows,links = {},[]
    for d in DAYS:
        i = seq.source.DAYS.index(d)
        j = 1+int(d=='2026-03')
        obs = truth[i:i+seq.calendar()[d]]
        four,five_t,six_t = {},{},{}
        source = {k:np.asarray(v) for k,v in raw['levels'].pop(d).items()}
        for k in range(8):
            old,new = opening(base,root,d,k,j,book)
            state,paths,four[k] = recover(t,old,j)
            require(all(np.array_equal(a,source[n][512*k:512*(k+1)]) for n,a in paths.items()),
                    'Every common four-step address including settlement and gate flows')
            five_t[k] = recover(t,new,j,state)[2]
            seals = [old[1],new[1]]
            if k==0 or d==DAYS[0]:
                folder = ranks[d] if k==0 else root/'runs636'/f'pair{k}'
                if k in CORRECTED:
                    failed,sha,_ = deeper(folder,k,False)
                    require(digest(failed)==sha,'Retained terminal rejection')
                    seals.append(sha)
                    folder = root/'runs654'/f'pair{k}'
                deep = deeper(folder,k)
                six_t[k] = recover(t,deep,j,state)[2]
                seals.append(deep[1])
            links.append([d,k,seals])
        baseline = stack(four,range(8))
        for h in range(1,len(obs)+1):
            archived = history[f'{d}_{h}']
            row = seq.describe(prefix(baseline[1],h),obs[:h])
            require(row=={n:v for n,v in archived.items() if n!='disjoint'}, 'Exact #850 support')
        rows.setdefault('all45',{})[d] = pair(baseline,stack(five_t,range(8)),obs)
        groups = {'pair0':(0,)}
        if d==DAYS[0]:
            groups.update(interior=tuple(k for k in range(8) if k not in CORRECTED),
                          projected=CORRECTED)
        for name,keys in groups.items():
            for label,short in [('56',five_t),('46',four)]:
                rows.setdefault(name+label,{})[d] = pair(stack(short,keys),stack(six_t,keys),obs)
    return dict(controls=canonical(links),detail=canonical(rows),
                results={key:pool(list(v.values())) for key,v in rows.items()}),rows


def compute(lab):
    require(not lab.resolve().is_relative_to(ROOT), 'External private archive')
    code = signature()
    provenance()
    truth,_ = seq.trace.load(lab.parent.parent/'交付与货权_20261227')
    a,rows = batch(lab,'A',truth)
    b,other = batch(lab,'B',truth)
    require(a==b and rows==other and signature()==code, 'Exact A/B replays')
    for ed,data in [('A',rows),('B',other)]:
        seq.basis.seal(lab/'夜间_20261229'/'延续界限'/f'depth858{ed}.json',data)
    return dict(id=858,code=code,**a,rejected=2,corrected=2,parent=read(PARENT)['parent'])


def provenance():
    for module in (seq,six,projected):
        module.verify(read(module.PUBLIC))
    prior = read(PARENT)
    require(prior['id']==722 and prior['passed']==8 and prior['parent']['passed']==0
            and prior['parent']['stage']=='root_rejected','Frozen parent remains rejected')


def check_shift(a,shape):
    m,e,p = (np.asarray(a[k]) for k in ('mean','mae','peak'))
    require(m.shape==e.shape==p.shape==shape and np.isfinite([m,e,p]).all()
            and (e>=0).all() and (abs(m)<=e+1.e-12).all() and (e<=p+1.e-12).all(),
            'Signed, absolute and maximal deviations')


def verify(body):
    provenance()
    require(body['id']==858 and body['code']==signature() and
            all(len(bytes.fromhex(body[q]))==32 for q in ('controls','detail')) and
            body['rejected']==body['corrected']==2 and body['parent']==read(PARENT)['parent'],
            'Signed source and unchanged rejections')
    group = dict(all45=8,pair056=1,pair046=1,interior56=6,interior46=6,projected56=2,projected46=2)
    require(group.keys()==body['results'].keys(), 'Separate terminal cases')
    for name,pairs in group.items():
        a = body['results'][name]
        check_shift(a['levels'],(4,len(LEVEL)))
        c = np.asarray(a['controls'])
        require(c.shape==(4,) and np.isfinite(c).all() and (c>=0).all()
                and set(a['steps'])=={'1','2','3'}, 'Dynamic levels only')
        for tag,s in a['steps'].items():
            h = int(tag)
            days = DAYS if name.startswith(('all','pair')) else DAYS[:1]
            eligible = [d for d in days if seq.calendar()[d]>=h]
            n = len(eligible)
            addresses = sum(pairs*8**(h+int(d=='2026-03')) for d in eligible)
            check_shift(s['changes'],(h,4))
            f = np.asarray(s['flips'])
            require((s['n'],s['addresses'])==(n,addresses) and f.shape==(h,4) and
                    np.issubdtype(f.dtype,np.integer) and ((f>=0)&(f<=addresses)).all()
                    and len(s['dictionary'])==2 and all(0<=z<=n*4**h for z in s['dictionary']),
                    'Exact calendar, delayed target and eligible addresses')
            low,high = s['min_nearest']
            bound = s['max_shift']
            require(np.isfinite([low,high,bound,s['min_lower']]).all() and min(low,high)>=0 and
                    abs(low-high)<=bound+1.e-12 and low-bound-1.e-12<=s['min_lower']<=min(low,high)+1.e-12
                    and 0<=s['excluded']<=n and (s['excluded']==n)==(s['min_lower']>.01+1.e-12)
                    and bound==np.max(np.asarray(s['changes']['peak'])[:,[0,3]]),
                    'Finite paired perturbation, not an extrapolation')
            joint = s['joint']
            require(set(joint)=={x+'_'+y for x in seq.original.AXES for y in ('direction','close')},
                    'Marginal and joint results')
            for axis,item in joint.items():
                p,q,both = item['paths']
                u,v,same = item['starts']
                require(0<=both<=min(p,q) and p+q-both<=addresses and
                        0<=same<=min(u,v) and 0<=item['gained']<=n-u and 0<=item['lost']<=n-v and
                        u+item['gained']==v+item['lost'] and same<=v-item['gained'] and
                        all((i==0)==(j==0) and 0<=i<=min(n,j) for i,j in zip(item['starts'],item['paths'])),
                        'Address intersections and window transitions')
                target,kind = axis.split('_')
                for parent in ([target+'_direction'] if kind=='close' else [])+(
                        ['PB_'+kind] if target=='PQIB' else ['P_'+kind,'B_'+kind] if target=='PB' else []):
                    require(all(np.all(np.asarray(item[z])<=joint[parent][z]) for z in ('paths','starts')),
                            'Nested directional and absolute gates')
            require(max(joint['PB_close']['starts'])<=n-s['excluded'], 'Certified misses')
    return {name:a['steps']['3']['joint']['PB_direction']['starts']
            for name,a in body['results'].items()}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Private archive required')
    body = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(body))
    if args.publish:
        seq.basis.seal(PUBLIC,body)
