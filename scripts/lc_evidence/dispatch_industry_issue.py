"""#828. Value the third maturity only where the verified next book contains the second."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_v2_calendar_book as book,dispatch_industry_basis as basis
from . import dispatch_industry_third as third
from .record import ROOT,VERIFY,read,digest,fingerprints,require

ref = book.ref
FILES = list(dict.fromkeys([*book.FILES,book.PUBLIC,*third.FILES,Path(basis.__file__).resolve(),
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_issue.py']))
PUBLIC = VERIFY/third.REG.name


def signature():
    require(read(third.REG)['id']==828 and third.EPS==book.EPS and third.TOL==book.TOL,
            'Unchanged marginal and identity tests')
    return basis.canonical(fingerprints(FILES))


def rebuild(t,x,v,key,original):
    frozen = ref.original.freeze(t,x[0],key)
    old = t.s
    out = []
    try:
        for side,opening in enumerate(frozen['starts']):
            t.s = opening.copy()
            rebuilt = ref.control.arrival.b.states(t,v)
            for d,(layer,baseline) in enumerate(zip(rebuilt,x,strict=True)):
                gap = baseline-layer
                gap[:,3] -= side*2*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**d
                ref.control.arrival.rr.close(gap,0.,ref.control.arrival.b.K['state'])
            out.append(third.evaluate(t,rebuilt,v,original[side]))
    finally:
        t.s = old
    require(len(out)==2 and set(out[0])==set(out[1]),'Both original signs')
    return {k:np.stack([z[k] for z in out]) for k in out[0]}


def retrieve(lab,edition):
    report = read(book.PUBLIC)
    require(book.verify(report)[0],'Authenticated two-maturity support')
    target = ref.private(lab)/'calendar'/f'{edition}.npz'
    require(digest(target)==report['private'] and read(target.with_suffix('.json'))==report,
            'Identical calendar ledger')
    with np.load(target,allow_pickle=False) as data:
        original = data['book']
        require(book.certify(original)==report['layers'],'All original price, cash and margin tests')
    prior = ref.book(lab,edition)
    require(ref.canonical([prior[k] for k in ref.PAIRS])==report['reference'],
            'Signed D solutions and closure')
    study = lab.parent.parent
    seq = ref.signed.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',edition,0,1)
    batch,depths = [],[]
    for i,(d,k,j,t,(x,v),seal,_,key) in enumerate(seq):
        require((d,k)==ref.PAIRS[i] and prior[d,k]['inputs']['seal']==ref.canonical(seal) and
                j==(2 if d=='2026-03' else 1),'Calendar and signed decision address')
        old = t.s
        try:
            t.s = x[0][0].copy()
            with ref.control.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
                batch.append(rebuild(t,x,v,key,original[i]))
                depths.append(j)
        finally:
            t.s = old
        if k==7:
            print(edition,d,flush=True)
    require(len(batch)==len(ref.PAIRS)==176 and all(b.keys()==batch[0].keys() for b in batch),
            'No missing parents')
    return dict(depth=np.asarray(depths),**{k:np.stack([z[k] for z in batch]) for k in batch[0]})


def agreed(output):
    return bool(output['n']==output['eligible'] and output['slack']>0. and
                output['old_out']==output['invalid']==output['unsupported']==0 and
                all(x<=(third.TOL if k=='budget' else third.EPS) for k,x in output['errors'].items())
                and all(r['count']==0 and max(r['max_gain'],r['max_vertex'])<=third.TOL
                        for r in output['owners'].values()))


def layer(data,part):
    a = {k:x[:,:,part].reshape((-1,)+x.shape[3:]) for k,x in data.items() if k!='depth'}
    active = a['out']
    require(active.dtype==np.bool_ and active.shape==(len(a['J']),3) and
            np.array_equal(active,(abs(a['gains'])>third.TOL)|(abs(a['vertex'])>third.TOL)),
            'Cross-check every marginal and raw violation')
    owners = {name:dict(count=int(active[:,i].sum()),max_gain=float(abs(a['gains'][:,i]).max()),
                         max_vertex=float(abs(a['vertex'][:,i]).max()),
                         min_advantage=float(a['margin'][:,i].min()))
              for i,name in enumerate(third.OWNERS)}
    errors = dict(zip(third.ERRORS,abs(a['errors']).max(axis=0).tolist(),strict=True))
    status = dict(n=len(active),expanded=16*len(active),errors=errors,owners=owners,
                  eligible=int(a['eligible'].sum()),old_out=int(a['old_out'].sum()),
                  invalid=int(a['invalid'].sum()),unsupported=int(active.any(axis=1).sum()),
                  slack=float(a['slack'].min()))
    return dict(**status,passed=agreed(status))


def certify(z):
    require(z['u'].shape==(176,2,9,8) and z['a'].shape==(176,2,9)
            and z['depth'].tolist()==[1+int(d=='2026-03') for d,_ in ref.PAIRS]
            and all(np.isfinite(v).all() for v in z.values()),'Finite ledger including failures')
    difference = max(float(abs(z[k][:,0]-z[k][:,1]).max()) for k in ('J','a','u','risk','jensen'))
    identity = float(abs(z['risk']+z['jensen']-z['u'].mean(-1)).max())
    spans = [layer(z,s) for s in (slice(0,1),slice(1,9))]
    return dict(layers=spans,duplicate_error=difference,decomposition=identity,
                passed=all(r['passed'] for r in spans) and max(difference,identity)<=third.EPS)


def groups(z):
    """One physical mixture per exit month. Neither sign copies nor longer trees add mass."""
    out = {}
    for i,d in enumerate(ref.DAYS):
        batch = slice(8*i,8*i+8)
        depth = 2 if d=='2026-03' else 1
        require(np.all(z['depth'][batch]==depth) and
                tuple(ref.PAIRS[batch])==tuple((d,k) for k in range(8)),'Parent belongs to this exit month')
        p = slice(0,1) if depth==1 else slice(1,9)
        out[d] = {k:z[k][batch,0,p].reshape((-1,)+z[k].shape[3:]) for k in ('u','a','risk','jensen')}
        require(out[d]['u'].shape==(8**depth,8) and out[d]['a'].shape==(8**depth,),'Same parent order')
    return out


def compute(lab,edition):
    code = signature()
    file = basis.folder(lab)/f'third{edition}.npz'
    z = retrieve(lab,edition)
    status = certify(z)
    if not file.exists():
        with file.open('xb') as f:
            np.savez(f,**z)
    with np.load(file,allow_pickle=False) as other:
        require(other.files==list(z) and all(np.array_equal(other[k],v) for k,v in z.items()),
                'Unmodified parent evidence')
    data = dict(id=828,code=code,private=digest(file),**status)
    require(signature()==code,'Same inputs')
    basis.seal(file.with_suffix('.json'),data)
    if edition=='B':
        require(read(file.with_name('thirdA.json'))==data,'Dual archived ledger equality')
    return data


def verify(d):
    require(d['id']==828 and d['code']==signature() and len(bytes.fromhex(d['private']))==32,
            'Recorded hashes')
    passes = []
    for r,n in zip(d['layers'],(352,2816),strict=True):
        require(r['n']==n and r['expanded']==16*n and set(r['errors'])==set(third.ERRORS)
                and set(r['owners'])==set(third.OWNERS) and r['passed']==agreed(r)
                and max(v['count'] for v in r['owners'].values())<=r['unsupported']
                <=sum(v['count'] for v in r['owners'].values()),'All signed parents tested')
        passes.append(r['passed'])
    require(d['passed']==(all(passes) and max(d['decomposition'],d['duplicate_error'])<=third.EPS),
            'Third quote requires both dates to be supported')
    return d['passed'],[x['unsupported'] for x in d['layers']],d['decomposition']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),'Dual inputs')
    packet = compute(a.lab,a.edition) if a.lab else read(PUBLIC)
    print(verify(packet))
    if a.publish:
        basis.seal(PUBLIC,packet)
