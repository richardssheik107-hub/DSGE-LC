"""#850. Admit only dynamic decisions from the same original frozen tree."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import dispatch_industry_market_path as original
from .record import ROOT,VERIFY,digest,read,require,fingerprints,months

source = original.ret.gate.source
ref = source.ref
trace = original.trace
basis = original.basis
REG = ROOT/'references/lc_evidence_dispatch_industry_sequence_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*original.FILES,original.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_sequence.py']))


def signature():
    require(read(REG)['id']==850 and source.DAYS==trace.market.DATES,
            'Original target months only')
    return basis.canonical(fingerprints(FILES))


def calendar():
    days = source.DAYS
    result = {}
    for i,d in enumerate(days):
        j = 2 if d=='2026-03' else 1
        for k in range(1,5-j):
            if i+k>len(days) or tuple(months(d,days[i+k-1]))!=days[i:i+k]:
                break
            result[d] = k
    require(Counter(result.values())=={1:2,2:3,3:17},'Two gaps and no terminal values')
    return result


def extract(lab,ed):
    path = basis.folder(lab)/f'sequence_levels{ed}.json'
    base,root = (lab.parent.parent/v for v in ('交付与存量_20261226','交付与货权_20261227'))
    book,_,proof = source.production._source(lab,ed)
    address,parts = [],{}
    for d,k,j,t,(X,V),seal,_,key in ref.signed.stream(base,root,ed,0,1):
        address.append((d,k))
        require(j==(2 if d=='2026-03' else 1) and key['sign']==2*k+1
                and book[d,k]['inputs']['seal']==ref.canonical(seal)
                and [f['sign'] for f in book[d,k]['checks']]==[2*k+1,2*k],
                'Signed state and delayed layer')
        prev = t.s
        try:
            t.s = X[0][0].copy()
            with ref.control.model.installed(t,'both'), np.errstate(all='raise',under='ignore'):
                # Recover all four dynamic levels, even for a layer-two target.
                _,a = source._recover(t,X,V,1,True)
        finally:
            t.s = prev
        parts[d,k] = a
    require(tuple(address)==ref.PAIRS,'All original signed controls')
    data = {d:{n:np.concatenate([parts[d,k][n] for k in range(8)])
               for n in source.FIELDS} for d in source.DAYS}
    for t in data.values():
        source._check_path(t,{n:x[::64,:2] for n,x in t.items()})
    require(source._panel_hash({d:data[d] for d in source.EVENTS},source.EVENTS)==
            read(original.ret.gate.PUBLIC)['proof']['paths_sha256'],'Same #844 episodes')
    basis.seal(path,dict(proof=proof,levels={d:{n:a.tolist() for n,a in x.items()}
                                           for d,x in data.items()}))
    return digest(path)


def classify(hit):
    """Partition failures in a fixed order. Return marginal path overlap separately."""
    require(hit.ndim==3 and hit.dtype==bool and min(hit.shape)>0,'Address, month, variable')
    marginal = hit.any(0).all()
    per_month = hit.all(2).any(0).all()
    continuous = hit.all((1,2)).any()
    independent = hit.all(1).any(0).all()
    reason = ('coordinate' if not marginal else 'same_month' if not per_month else
              'continuation' if not continuous else 'joint')
    return dict(reason=reason,individual=bool(independent),
                incompatible=bool(independent and not continuous))


def codes_for(sign):
    """Number of binary price/basis sequences represented on the tree."""
    require(sign.ndim==3 and sign.shape[2]==2 and np.isin(sign,[-1,0,1]).all(),'P and B signs')
    keep = (sign!=0).all((1,2))
    z = sign[keep].reshape(int(keep.sum()),2*sign.shape[1])
    codes = (z>0).astype(int)@(2**np.arange(z.shape[1]))
    return np.unique(codes).tolist()


def dictionary(sign):
    return len(codes_for(sign))


def describe(y,obs):
    signs = trace.old.prior.directions(y)
    observed = trace.old.prior.directions(obs)
    right = signs==observed
    result = {}
    for key,cols in original.AXES.items():
        for label,ok in [('direction',right),('close',right & (np.abs(y-obs)<=trace.old.BAND))]:
            result[key+'_'+label] = classify(ok[:,:,cols])
    return dict(flags=result,n=len(y),dictionary=dictionary(signs[:,:,[0,3]]),
                support=codes_for(signs[:,:,[0,3]]),observed_code=codes_for(observed[:,[0,3]][None]),
                zeros=int((signs[:,:,[0,3]]==0).any((1,2)).sum()),
                observed=observed[:,[0,3]].ravel().tolist(),
                observed_binary=bool((observed[:,[0,3]]!=0).all()))


def summarize(rows):
    require(len(rows)>0,'At least one observed window')
    out = {}
    for key in rows[0]['flags']:
        marks = [r['flags'][key] for r in rows]
        reasons = Counter(v['reason'] for v in marks)
        out[key] = {k:reasons[k] for k in ('coordinate','same_month','continuation','joint')}
        out[key].update({k:sum(v[k] for v in marks) for k in ('individual','incompatible')})
    return dict(n=len(rows),binary=sum(r['observed_binary'] for r in rows),
                addresses=sum(r['n'] for r in rows),zeros=sum(r['zeros'] for r in rows),
                distinct=len({tuple(r['observed']) for r in rows}),
                patterns=[min(r['dictionary'] for r in rows),sum(r['dictionary'] for r in rows),
                          max(r['dictionary'] for r in rows)],outcomes=out)


def batch(lab,ed,truth,archived,prior):
    folder = basis.folder(lab)
    file = folder/f'sequence_levels{ed}.json'
    if not file.exists():
        extract(lab,ed)
    require(digest(file)=='6661e41e4b790fb3e0ef22f25a91aef31aceafa1725b9e3ac163a635ac18168f',
            'Unchanged independent #816 replays including every intermediate decision')
    raw = read(file)
    require(raw['proof']==source.production._source(lab,ed)[2],'Original production and addresses')
    result,rows = {},{}
    dates = source.DAYS
    episodes = {m for d in source.EVENTS for m in dates[dates.index(d):dates.index(d)+3]}
    for i,(d,n) in enumerate(calendar().items()):
        x = {k:np.asarray(v,float) for k,v in raw['levels'][d].items()}
        source._check_path(x,{a:v[::64,:2] for a,v in x.items()})
        y = original.panel(x)[:,int(d=='2026-03'):]
        trace.same(y[:,0],np.repeat(archived[i][:,:4],8**(y.shape[1]-1),axis=0))
        if d in source.EVENTS:
            require(original.score(y,truth[i:i+3],list(range(4096)))==prior['results'][d],
                    'Exact event counts before broadening')
        for k in range(1,n+1):
            step = 8**(y.shape[1]-k)
            v = y[::step,:k]
            require(np.array_equal(np.repeat(v,step,axis=0),y[:,:k]),'Identical descendants up to k')
            r = describe(v,truth[i:i+k])
            rows[d,k] = dict(**r,disjoint=not bool(set(dates[i:i+k]) & episodes))
    for k in (1,2,3):
        group = [v for (d,h),v in rows.items() if h==k]
        result[str(k)] = summarize(group)
        if k==3:
            result['disjoint'] = summarize([v for v in group if v['disjoint']])
    detail = folder/f'sequence{ed}.json'
    triples = [v for (d,k),v in rows.items() if k==3]
    table = [[sum(c in v['observed_code'] for v in triples),
              sum(c in v['support'] for v in triples),
              sum(c in v['support'] and c in v['observed_code'] for v in triples)] for c in range(64)]
    require(sum(row[2] for row in table)==result['3']['outcomes']['PB_direction']['joint']
            and sum(row[0] for row in table)==result['3']['binary'],'Dictionary and path counts')
    basis.seal(detail,dict(rows={f'{d}_{k}':v for (d,k),v in rows.items()},counts=table))
    return dict(levels=digest(file),private=digest(detail),results=result)


def compute(lab):
    code = signature()
    prior = read(original.PUBLIC)
    original.verify(prior)
    truth,series = trace.load(lab.parent.parent/'交付与货权_20261227')
    signed = []
    for ed in 'AB':
        row = batch(lab,ed,truth,series['both_i1_near'],prior)
        body = dict(id=850,code=code,**row)
        basis.seal(basis.folder(lab)/f'sequence_summary{ed}.json',body)
        signed.append(body)
    require(signed[0]==signed[1] and signature()==code,'Original archives agree')
    return signed[0]


def verify(body):
    original.verify(read(original.PUBLIC))
    require(body['id']==850 and body['code']==signature() and
            all(len(bytes.fromhex(body[k]))==32 for k in ('private','levels')),'Entry points')
    z = body['results']
    require(set(z)=={'1','2','3','disjoint'} and
            [z[k]['n'] for k in ('1','2','3')]==[22,20,17],'Calendar sizes')
    for tag,v in z.items():
        h = 3 if tag=='disjoint' else int(tag)
        n = v['n']
        require(v['addresses']=={'1':1856,'2':13824,'3':69632,'disjoint':32768}[tag]
                and 0<=v['zeros']<=v['addresses'] and 1<=v['distinct']<=n,'All original addresses')
        low,total,high = v['patterns']
        require(0<=v['binary']<=n and 0<=low<=high<=4**h and low*n<=total<=high*n,
                'Finite dictionary')
        scores = v['outcomes']
        for axis in original.AXES:
            for kind in ('direction','close'):
                a = scores[axis+'_'+kind]
                require(all(isinstance(i,int) and 0<=i<=n for i in a.values())
                        and a['coordinate']+a['same_month']+a['continuation']+a['joint']==n
                        and a['joint']+a['incompatible']==a['individual']
                        and a['joint']<=scores[axis+'_direction']['joint']
                        and (h!=1 or a['continuation']==0),'Disjoint failure classes')
    return {k:(v['n'],v['outcomes']['PB_direction'],v['outcomes']['PB_close']['joint'])
            for k,v in z.items()}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Private data required')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
