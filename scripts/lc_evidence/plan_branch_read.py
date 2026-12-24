"""Covariance of model plans and inventories: inherited state and exact current sign terms."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import plan_branches as pb
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,
                     require,write_json)

OUT = VERIFY/'lc_evidence_plan_branch_read_20261225.json'
FILES = [*pb.FILES,Path(__file__).resolve()]
CASES = [(s,l) for s in (4,1) for l in ('separate','plus','minus')]
TERMS = ['inherited','demand','unit_cost','investment','collateral','interactions']
FACTS = ['stock_plan','stock_expected_output','price_output','stock_basis_partial','price_plan','stock_orders']
PLAN = dict(parent=pb.PLAN,weights=[.5,0.,1.],terms=TERMS,relations=FACTS,
            convention='Population of 160 equally weighted inherited states and 16 current branches each. '
            'Log changes except log basis in levels. Spot and output are contemporaneous partial controls. '
            'The expected output uses the simple mean over all sixteen next signs. Not a historical share.')


def signs(eps):
    G = np.column_stack([eps[:,idx].prod(1) for k in range(5) for idx in combinations(range(4),k)])
    np.testing.assert_array_equal(G.T@G,16*np.eye(16))
    return G


def covariance(x,y,G):
    # Include the empirical distribution over prior states, centered once over the pooled grid.
    def standard(v):
        require(v.shape==(len(x),16) and v.std()>1.e-14,'Variable signal')
        return (v-v.mean())/v.std()
    a,b = standard(x),standard(y)
    U,V = a@G/16.,b@G/16.
    block = (U*V).mean(0)
    shares = np.r_[block[:5],block[5:].sum()]
    total = float((a*b).mean())
    np.testing.assert_allclose(shares.sum(),total,rtol=0.,atol=1.e-12)
    return dict(total=total,parts=shares.tolist(),current=float(shares[1:].sum()),
                positive=int(((U[:,1:]*V[:,1:]).sum(1)>0.).sum()),
                tail=float(np.abs(block[5:]).sum()))


def projected(x,p,q):
    A = np.column_stack((np.ones(x.size),p.ravel(),q.ravel()))
    v,_,rank,_ = np.linalg.lstsq(A,x.ravel(),rcond=None)
    require(rank==3,'Linearly independent controls')
    return x-(A@v).reshape(x.shape)


def report(z,old,eps,w):
    G = signs(eps)
    def log(a,b):
        require(min(a.min(),b.min())>0.,'Log levels')
        return np.log(a/b)
    inv = log((1.-w)*z['inv']+w*z['physical'],(1.-w)*old['inv']+w*old['physical'])
    p = log(z['spot'],old['spot'])
    q = log(z['q'],old['q'])
    b = log(z['forward'],z['spot'])
    c = log(z['c'],old['c'])
    n = log(z['planned'],old['planned'])
    forecast = log(z['planned']+z['expected_miss'],old['planned']+old['expected_miss'])
    pairs = [(inv,n),(inv,forecast),(p,q),(projected(inv,p,q),projected(b,p,q)),(p,n),(inv,c)]
    return {k:covariance(u,v,G) for k,(u,v) in zip(FACTS,pairs,strict=True)}


def load(root,dir_,s,label):
    folder = pb.folder(dir_,s,label)
    rec = read(folder/'audit.json')
    check_hashes(rec,pb.FILES)
    history,z,_ = pb.jc.unpack(root,s,label,'first','ratio')
    require(rec['plan']==pb.PLAN and rec['history']['archive']==history['archive'] and
            list(rec['dates'])==list(map(str,pb.dates())),'Fixed population')
    keep,prev,issues = [],[],[]
    for t in pb.dates():
        stored = rec['dates'][str(t)]
        file = folder/f't{t}.npz'
        require(digest(file)==stored['file'],'Branches')
        with np.load(file,allow_pickle=False) as item:
            np.testing.assert_array_equal(item['parent'],z['state'][:,t-1])
            ix = z['sign'][:,t]
            np.testing.assert_array_equal(item['realized'],ix)
            raw = abs(item['raw'])
            require(raw.shape==(16,16,len(item['columns'])) and np.isfinite(raw).all(),'Every raw row')
            np.testing.assert_array_equal(raw.max(2),item['peak'])
            cols = {k:item[k] for k in pb.NAMES+pb.AUX}
            for k,x in cols.items():
                np.testing.assert_allclose(x[np.arange(16),ix],z[k][:,t],atol=2.e-12,rtol=0.)
            bad = (cols['peak']>1.e-8)|(cols['floor']<=0)|(cols['settlement']>1.e-12)
            for i,j in np.argwhere(bad):
                issues.append(dict(s=s,label=label,t=t,path=i,branch=j,peak=cols['peak'][i,j],
                                   equation=item['columns'][raw[i,j].argmax()],floor=cols['floor'][i,j]))
            require(stored['bad']==bad.sum() and stored['peak']==cols['peak'].max() and
                    stored['floor']==cols['floor'].min() and stored['cash']==cols['settlement'].max(),
                    'Numerical flags')
            keep.append(cols)
            prev.append({k:z[k][:,t-1,None] for k in cols})
    def join(a):
        return {k:np.concatenate([d[k] for d in a]) for k in a[0]}
    return rec,join(keep),join(prev),issues


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [(u['s'],u['label']) for u in v['groups']]==CASES,'All designs')
    for u in v['groups']:
        d = u['audit']
        check_hashes(d,pb.FILES)
        require(len(d['dates'])==10 and u['failures']==sum(a['bad'] for a in d['dates'].values()),
                'Full census')
        require(len(u['reports'])==3 and all(list(r)==FACTS for r in u['reports']),'Relations')
        for r in u['reports']:
            for x in r.values():
                require(len(x['parts'])==6 and abs(x['total']-sum(x['parts']))<1.e-12
                        and abs(x['total'])<=1.+1.e-12 and 0<=x['positive']<=160,'Covariance identity')
    return v


def run(root,dir_,out):
    private_directory(out)
    groups,failed = [],[]
    for s,label in CASES:
        audit,z,old,issues = load(root,dir_,s,label)
        reports = [report(z,old,np.array(audit['order']),w) for w in PLAN['weights']]
        groups.append(dict(s=s,label=label,audit=audit,reports=reports,failures=len(issues)))
        failed.extend(issues)
        print(s,label,len(issues),reports[0]['stock_plan'])
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),groups=groups))
    return finish(out,v,{'issues.csv':failed} if failed else {})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('root','source','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.root,a.source,a.out)
    if a.publish:
        write_json(OUT,v)
