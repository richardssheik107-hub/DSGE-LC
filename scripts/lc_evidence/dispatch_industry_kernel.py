"""#852. Signed, strictly local price bounds for the original conditional delivery."""
from pathlib import Path
import argparse
import numpy as np

from . import dispatch_industry_numeraire as prior
from .record import ROOT, VERIFY, fingerprints, digest, read, require

seq = prior.sequence
source = seq.source
ref = seq.ref
basis = seq.basis
REG = ROOT/'references/lc_evidence_dispatch_industry_kernel_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_kernel.py']))
EPS = 1.e-8
FIELDS = ('spot','forward','mu','vi','vd','vf','hi','hd','hf','slack','ratio',
          'lo','hi_price','lower','upper','loss','room','orderlo','orderhi','relo','rehi')


def signature():
    require(read(REG)['id']==852 and EPS==ref.T,'Original quotation tolerance')
    return basis.canonical(fingerprints(FILES))


def private(lab):
    out = lab/'夜间_20261229'/'核心核价'
    require(lab.is_absolute() and out.resolve()==out and not out.is_relative_to(ROOT),'Private directory')
    return out


def capped(payoff,ratio):
    """Optimize the weighted average subject to max(weight)/min(weight)<=ratio."""
    require(payoff.ndim==2 and ratio.shape==(len(payoff),) and payoff.shape[1]>1
            and np.isfinite(payoff).all() and np.isfinite(ratio).all() and
            np.min(payoff)>0 and np.min(ratio)>=1,'Positive payoffs and admissible ratios')
    v = np.sort(payoff,axis=1)
    n = v.shape[1]
    r = ratio[:,None]-1.
    def candidate(x):
        return (x.sum(1)[:,None]+r*x.cumsum(1))/(n+r*np.arange(1,n+1))
    a,b = candidate(v).min(1),candidate(v[:,::-1]).max(1)
    for point,left in [(a,True),(b,False)]:
        gain = v-point[:,None]
        w = np.where(gain<0 if left else gain>0,ratio[:,None],1.)
        require(np.max(abs((gain*w).sum(1)/w.sum(1)))<1.e-11,'Threshold optimality')
    return a,b


def kernel(t,x,z,child):
    n = len(x)
    p = t.m.p
    f = z['forward']
    pay = child['spot'].reshape(n,8)
    cons = child['consumption'].reshape(n,8,4)[:,:,1:]
    weight = (z['consumption'][:,None,1:]/cons)**np.asarray(p.gamma[1:])
    require(np.isfinite(weight).all() and np.min(weight)>0 and np.min(pay)>0,
            'Positive consumption and conditional pricing weights')
    v = (weight*pay[:,:,None]).sum(1)/weight.sum(1)
    h = z['h']
    slack = z['bond_price']*z['next_bonds'][:,3]-z['collateral']*z['spot']*np.abs(h[:,2])
    room = t.volume-np.abs(h[:,2])
    gain = t.volume*np.abs(v-f[:,None])-h*(v-f[:,None])
    loss = np.max(np.abs(gain),axis=1)
    m = weight[:,:,2]
    ratio = m.max(1)/m.min(1)
    a,b = capped(pay,ratio)
    # Rearrangement for exactly the same multiset of discount factors.
    sorted_p = np.sort(pay,axis=1)
    w = np.sort(m,axis=1)
    lo,hi = [(w*q).sum(1)/w.sum(1) for q in (sorted_p[:,::-1],sorted_p)]
    out = np.column_stack((z['spot'],f,pay.mean(1),v,h,slack,ratio,
                           pay.min(1),pay.max(1),a,b,loss,room,
                           v[:,:2].min(1),v[:,:2].max(1),lo,hi))
    require(out.shape==(n,len(FIELDS)) and np.isfinite(out).all(),'Complete node price panel')
    return out


def replay(lab,ed):
    book,_,proof = source.production._source(lab,ed)
    home = lab.parent.parent
    a,b = (home/q for q in ('交付与存量_20261226','交付与货权_20261227'))
    previous = seq.basis.folder(lab)/f'sequence_levels{ed}.json'
    require(digest(previous)==read(seq.PUBLIC)['levels'],'Same signed #850 dynamic addresses')
    data = read(previous)['levels']
    rows,keys = [],[]
    for d,k,j,t,(X,V),seal,_,key in ref.signed.stream(a,b,ed,0,1):
        keys.append((d,k))
        require(book[d,k]['inputs']['seal']==ref.canonical(seal)
                and [r['sign'] for r in book[d,k]['checks']]==[2*k+1,2*k]
                and key['sign']==2*k+1,'Same signed equilibrium reference')
        old = t.s
        try:
            t.s = X[0][0].copy()
            with ref.control.model.installed(t,'both'), np.errstate(all='raise',under='ignore'):
                levels = [t.allocation(x,v) for x,v in zip(X,V,strict=True)]
                batches = []
                for layer in (1,2,3):
                    z = levels[layer]
                    seq.trace.same(t.move(X[layer],z).reshape(-1,27),X[layer+1])
                    for field in ('spot','forward'):
                        test = np.asarray(data[d][field][k*512:(k+1)*512])[:,layer]
                        seq.trace.same(test,np.repeat(z[field],8**(3-layer)))
                    batches.append(kernel(t,X[layer],z,levels[layer+1]))
                rows.append(np.vstack(batches))
        finally:
            t.s = old
    require(tuple(keys)==ref.PAIRS,'Full signed opening list')
    return np.stack(rows),proof


def summarize(z):
    require(z.shape==(176,584,len(FIELDS)) and np.isfinite(z).all(),'Three dynamic levels')
    out = {}
    for level,block in enumerate(np.split(z,[8,72],axis=1),start=1):
        x = dict(zip(FIELDS,block.reshape(-1,len(FIELDS)).T,strict=True))
        p,f,v = [x[n] for n in ('spot','forward','vf')]
        distance = abs(f-v)
        ordered = np.stack([x[t] for t in ('lo','lower','relo','vf','rehi','upper','hi_price')])
        require(np.min(np.diff(ordered,axis=0))>=-1.e-11,'Conditional interval nesting')
        out[str(level)] = dict(n=len(p),interior=int(((x['slack']>EPS)&(x['room']>EPS)).sum()),
            slack=float(x['slack'].min()),room=float(x['room'].min()),
            price_gap=float(distance.max()),owner_loss=float(x['loss'].max()),
            valuation_order=int(((x['vi']<=f+EPS)&(f<=x['vd']+EPS)).sum()),
            risk_positive=int((x['mu']-f>1.e-10).sum()),
            ratio=float(x['ratio'].max()),
            log_width={tag:float(np.log(x[u]/x[l]).mean()) for tag,l,u in
                       [('hull','lo','hi_price'),('ratio','lower','upper'),('same','relo','rehi')]})
    return out


def run(lab,ed):
    require(ed in ('A','B'),'Two editions')
    stamp = signature()
    prior.verify(read(prior.PUBLIC))
    rows,proof = replay(lab,ed)
    h = private(lab)
    h.mkdir(parents=True,exist_ok=True)
    stats = summarize(rows)
    path = h/f'kernel{ed}.npy'
    if path.exists():
        require(np.array_equal(np.load(path,allow_pickle=False),rows),'Signed node prices differ')
    else:
        with path.open('xb') as fp:
            np.save(fp,rows,allow_pickle=False)
    body = dict(id=852,code=stamp,private=digest(path),proof=proof,layers=stats)
    require(signature()==stamp,'Stable code')
    basis.seal(h/f'kernel_summary{ed}.json',body)
    return body


def verify(r):
    prior.verify(read(prior.PUBLIC))
    require(r['id']==852 and r['code']==signature() and len(bytes.fromhex(r['private']))==32
            and sorted(r['layers'])==['1','2','3'],'Complete signed file')
    for k,v in r['layers'].items():
        require(v['n']==176*8**int(k)==v['interior'] and v['price_gap']<=EPS
                and v['owner_loss']<=EPS and min(v['room'],v['slack'])>EPS,
                'Admissible financial price condition')
    return r['layers']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(bool(a.lab)==bool(a.edition) and (not a.publish or a.lab),'Private replay for publication')
    report = run(a.lab,a.edition) if a.lab else read(PUBLIC)
    print(verify(report))
    if a.publish:
        require(all(read(private(a.lab)/f'kernel_summary{ed}.json')==report for ed in 'AB'),
                'Independent signed editions')
        basis.seal(PUBLIC,report)
