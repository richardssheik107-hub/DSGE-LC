"""#992. Price-compatible roots versus the full dated lot books. No solve."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_support_balance as prev, dispatch_support_repricing as prior
from .record import ROOT, VERIFY, require, read, fingerprints, write_json, digest

REG = ROOT/'references/lc_evidence_dispatch_support_intersection_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_intersection.py']))
EPS,E,B,SEAL = prior.EPS,prior.E,prior.B,prior.SEAL
feb,ref = prev.feb,prev.ref


def signature():
    r = read(REG)
    require(r['id']==992 and r['threshold']==EPS and r['identity']==E and r['band']==B and
            r['addresses_per_tree']==4096,'Entire quantity panel')
    prior.verify(read(prior.PUBLIC))
    return SEAL(fingerprints(FILES))


def start_signs(lab,ed):
    base,root = (lab.parent.parent/d for d in ('交付与存量_20261226','交付与货权_20261227'))
    receipts = ref.book(lab,ed)
    require(ref.canonical([receipts[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],
            'Signed initial controls')
    panels = {t:[] for t in feb.TREE}
    for d,k,j,t,(x,v),seal,_,key in feb.book.b.old.dated.stream(base,root,ed,0,1):
        if d not in panels:
            continue
        require(len(panels[d])==k and j==feb.TREE.index(d)+1 and key['sign']==2*k+1 and
                ref.canonical(seal)==receipts[d,k]['inputs']['seal'],'Signed date and root')
        saved = t.s
        try:
            t.s = x[0][0].copy()
            with ref.control.model.installed(t,'both'):
                frozen = ref.original.freeze(t,x[0],key)
                m = t.m
                require((m.now,m.later,m.end)==(1.,0.,0.) and np.array_equal(m.eps,ref.state.SIGNS),
                        'Immediate original release')
                k0 = np.array(frozen['starts'])
                tags = m.eps[[key['sign'],key['sign']-1]]
                require(abs(k0[0,0]-x[0][0,0])<E and
                        np.array_equal(tags[0,:3],tags[1,:3]) and tags[0,3]==-tags[1,3],
                        'Two collateral signs for the same physical innovations')
                actual = np.column_stack([k0[:,0]-k0[:,23],k0[:,1]-key['delta'][1],k0[:,2]])
                expect = tags[:,:3]*np.asarray(m.primitive)[:3]
                require(abs(actual-expect).max()<E,'Demand net of inherited component, materials and construction')
                panels[d].append(tags[0,:3].tolist())
        finally:
            t.s = saved
    require(panels[feb.TREE[0]]==panels[feb.TREE[1]] and len({tuple(z) for z in panels[feb.TREE[0]]})==8,
            'All physical signs in the same order')
    return np.asarray(panels[feb.TREE[0]],dtype=int)


def lot_rows(lab,t,k,bank):
    v,band = bank[t],bank[k]
    cert = feb.prior(lab,'triple',t,k)
    if cert is None:
        with np.load(feb.home(lab)/(t+'_'+k+'.npz'),allow_pickle=False) as f:
            cert = f['triple']
    lo = np.full((len(v),3),np.inf)
    hi = np.full_like(lo,np.inf)
    witness = np.zeros((len(v),2))
    peak = 0.
    for i,(row,proof) in enumerate(zip(v,cert,strict=True)):
        scores,_,err,width = prev.lp.replay(row,band,'open',proof)
        peak = max(peak,err,width)
        if scores is None:
            continue
        lo[i],hi[i] = scores.T
        z = proof[0,1:31]
        witness[i] = z[9:15].reshape(2,3).sum(axis=1)
        require(abs(witness[i].sum()-hi[i,0])<E and
                np.all((lo[i]>EPS)|(hi[i]<=EPS)), 'Decisive individual objectives')
    return lo,hi,witness,peak


def screen(bands,d):
    require(bands.shape==(64,2) and np.array_equal(bands,bands[::8].repeat(8,axis=0)),
            'Prices determined at the parent')
    left,right = bands[::8].T
    return np.maximum(left,d-B)<=np.minimum(right,d+B)+E


def summary(mask,lo,hi,witness):
    keep = mask & np.isfinite(lo[:,0])
    left,accepted = int(mask.sum()),int(keep.sum())
    counts = dict(records=left,physical=accepted,failed=left-accepted,
                  unchanged=int((mask & (hi[:,0]<=EPS)).sum()),
                  added=int((keep & (lo[:,1]>EPS)).sum()),
                  cut=int((keep & (lo[:,2]>EPS)).sum()))
    if not accepted:
        return dict(counts,minimum=None,witness=None)
    pos = np.flatnonzero(keep)
    best = pos[np.argmin(hi[pos,0])]
    low = lo[keep].min(0)
    require(0.<=hi[best,0]+E-low[0]<=EPS+E,'Minimum gross and primal witness')
    return dict(counts,minimum=low.tolist(),witness=witness[best].tolist())


def february(v,band,eligible,lo,hi):
    """All February commitments must either leave or remain physically reserved."""
    z = v[:,0]
    bound = np.maximum(0.,z[:,4]+z[:,9]-band[0,1,0]-prev.lp.A*z[:,5])
    # Independently back out February free goods from total, reserved, and paid.
    held = z[:,1]-z[:,8]-z[:,7]
    identity = np.maximum(0.,z[:,0]-band[0,1,0]-held)
    require(np.max(abs(bound-identity))<E, 'First-month stock identity')
    mask = eligible.repeat(512)
    keep = mask & np.isfinite(hi[:,2])
    require(np.all(hi[keep,2]+EPS>=bound[keep]), 'Obligation versus available output')
    return dict(n=int(mask.sum()),strict=int((mask & (bound>EPS)).sum()),
                first=float(min(bound[mask])) if mask.any() else None,
                tight=int(np.sum(abs(hi[keep,2]-bound[keep])<=EPS)),
                remainder=float(max(hi[keep,2]-bound[keep])) if keep.any() else None,
                smallest=float(min(lo[keep,2])) if keep.any() else None)


def compute(lab,publish):
    code = signature()
    prior_doc = read(prior.PUBLIC)
    root = prev.home(lab)
    quotes = read(root.parent/'repricing991.json')
    require(SEAL(quotes)==prior_doc['private'] and
            SEAL([digest(root/'prices.npz')]+[digest(root/(t+'_'+k+'.npz')) for t,k in prev.GROUPS])
            ==read(prev.PUBLIC)['private'], 'Earlier intervals and physical signatures')
    with np.load(root/'prices.npz',allow_pickle=False) as p:
        d = float(p['spot'][0])
    bank,ids = prev.proof_inputs(lab)
    signs = start_signs(lab,'A')
    require(np.array_equal(signs,start_signs(lab,'B')),'Original sign basis')
    public,private = {},{}
    for t,k in prev.GROUPS:
        name = t+'_'+k
        lo,hi,witness,err = lot_rows(lab,t,k,bank)
        admitted = hi[:,0]<=EPS
        physical = admitted.reshape(8,512).any(axis=1)
        require(np.array_equal(np.flatnonzero(admitted),ids[name]) and
                np.array_equal(ids[name],quotes[name]['address']), 'All and only signed survivors')
        labels = {m:screen(np.asarray(h),d) for m,h in quotes[name]['intervals'].items()}
        for m,ok in labels.items():
            old = prior_doc['roots'][name][m]
            require((int(physical.sum()),int(ok.sum()),int((physical&ok).sum()))==
                    (old['physical'],old['quoted'],old['both']), 'Same eight parents')
        classification = {}
        for j in range(2):
            for s in (-1,1):
                subset = signs[:,j]==s
                classification[str(j)+'_'+str(s)] = [int((subset&f).sum()) for f in
                                                      (physical,labels['close'],labels['settle'])]
        groups = {**labels,'minus':signs[:,0]<0,'plus':signs[:,0]>0}
        groups['complement'] = ~labels['settle']
        public[name] = dict(classification=classification,error=float(err),sets={
            key:summary(flag.repeat(512),lo,hi,witness) for key,flag in groups.items()})
        public[name]['february'] = february(bank[t],bank[k],labels['settle'],lo,hi)
        private[name] = dict(signs=signs.tolist(),physical=physical.tolist(),
                             prices={key:v.tolist() for key,v in labels.items()},
                             bounds_hash=feb.route.hash_inputs(dict(lower=lo,upper=hi,witness=witness)))
    path = root.parent/'intersection992.json'
    if publish and not path.exists():
        write_json(path,private)
    require(read(path)==private and signature()==code,'Signed full cross-check')
    out = dict(id=992,code=code,results=public,private=SEAL(private))
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==992 and r['code']==signature() and len(r['private'])==64 and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],'Archived root memberships')
    for (t,k),n in zip(prev.GROUPS,prev.ELIGIBLE,strict=True):
        report = r['results'][t+'_'+k]
        z = report['sets']
        require(report['error']<=EPS,'Original LP tolerance')
        first = report['february']
        require(0<=first['strict']<=first['n']==z['settle']['records'] and
                0<=first['tight']<=z['settle']['physical'] and
                (first['first'] is None or first['smallest']+EPS>=first['first']), 'First month')
        for i,j in (('minus','plus'),('settle','complement')):
            require(z[i]['records']+z[j]['records']==4096 and
                    z[i]['unchanged']+z[j]['unchanged']==n,'All paths including failures')
        for s in z.values():
            require(0<=s['unchanged']<=s['physical']<=s['records']==s['physical']+s['failed']
                    and max(s['added'],s['cut'])<=s['physical'] and
                    (s['minimum'] is None)==(s['physical']==0),'No missing address counted')
            if s['minimum'] is not None:
                require(abs(sum(s['witness'])-s['minimum'][0])<=EPS and
                        s['minimum'][0]+EPS>=sum(s['minimum'][1:]),'One feasible minimum')
    return [z['sets']['settle']['unchanged'] for z in r['results'].values()]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Private audit')
    r = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(r==read(PUBLIC),'Archived audit')
