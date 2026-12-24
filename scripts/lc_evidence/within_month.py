"""Diagnostic only: condition the two price signals on news present by the observation day."""
import argparse
from pathlib import Path

import numpy as np

from . import simple_contrast as sc
from .record import VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,write_json

ms = sc.ms
OUT = VERIFY/'lc_evidence_within_month_20261225.json'
FILES = [*sc.FILES,sc.OUT,Path(__file__).resolve()]
PLAN = dict(shares=[0.,.25,.5,.75,1.],starts=ms.PLAN['starts'],terms=ms.LABELS,
            study='Conditional observations of end-month values. No intramonth production decision. '
                  'Zero contemporaneous price loading for after-quote news, future states unchanged.',
            support='real, futures, inventory and dynamic blocks from 249, common covariance or '
                    'separate PSD covariance for each arrival time',
            scope='Projections are not the actual early spot or new equilibrium prices.')


def pair(H,start):
    before = ms.operators(H,start)
    late = H.copy()
    late[0,[0,3]] = 0.
    after = ms.operators(late,start)
    # Date-t news revealed after the quote has zero effect on that quote. The expectation
    # of the next quote incorporates all innovations through t-1, and all early news at t.
    np.testing.assert_allclose(late[1:-1,0]+late[1:-1,3],late[2:,0],rtol=0.,atol=1.e-10)
    for j in (1,7,9,11):
        np.testing.assert_array_equal(before[j],after[j])
    return before,after


def search(G,markets):
    out,history = [],[]
    for date,M in [('all_early',G[:,0]),('half',G.mean(1)),('all_late',G[:,1]),
                   ('unrestricted',np.vstack((G[:,0],G[:,1])))]:
        std = ms.standardize(M)
        for name,Y in markets.items():
            for block in ('quotes','goods','dynamic'):
                res,log = ms.separate(std,Y,ms.BLOCKS[block],'any')
                key = dict(timing=date,market=name,block=block)
                out.append(dict(key,**res))
                history.extend(dict(key,**t) for t in log)
            print(date,name,[round(r['lower'],6) for r in out[-3:]],flush=True)
    return out,history


def compare(G,obs):
    D = np.einsum('ntjkl,j->ntkl',G,sc.W)-obs*G[:,:,0]
    # At late variance share a with identical component mix, compare tr(D(a) Sigma)
    # over every covariance via the minimum generalized eigenvalue with respect to D(0).
    H = np.linalg.inv(np.linalg.cholesky(D[:,0]))
    change = H@(D[:,0]-D[:,1])@H.transpose(0,2,1)
    max_loss = np.linalg.eigvalsh(change)[:,-1]
    threshold = np.where(max_loss>=1.,1./np.maximum(max_loss,1.),np.inf)
    j = int(np.argmin(threshold))
    items = []
    for weight in PLAN['shares']:
        T = (1.-weight)*G[:,0]+weight*G[:,1]
        P = ms.standardize(T)
        low = np.linalg.eigvalsh(np.einsum('j,njkl->nkl',sc.W,P))[:,0]
        default = np.einsum('njkk->nj',T)
        val = (default@sc.W)/default[:,0]
        items.append(dict(after=weight,min_any=float(low.min()),min_native=float(val.min()),
                          n_any=int(sum(low<=obs)),n_native=int(sum(val<=obs))))
    return dict(share=None if not np.isfinite(threshold[j]) else float(threshold[j]),
                index=None if not np.isfinite(threshold[j]) else j,grid=items)


def study(src,dest):
    private_directory(dest)
    ref = ms.validate(read(ms.OUT))
    stats = sc.validate(read(sc.OUT))
    file = src/'operators.npz'
    require(digest(file)==ref['operators'],'Source arrays')
    with np.load(file,allow_pickle=False) as d:
        raw = d['raw']
        data = {k:d[k] for k in ms.PLAN['datasets']}
    A = []
    for s in ms.PLAN['factors']:
        for label in ms.PLAN['arms']:
            H = ms.native(s,label)
            A.extend([pair(h,t) for h in H for t in PLAN['starts']])
            print(s,label,len(A),flush=True)
    G = np.array(A)
    np.testing.assert_allclose(G[:,0],raw,atol=1.e-14,rtol=0.)
    assets = dest/'before_after.npz'
    with assets.open('xb') as stream:
        np.savez_compressed(stream,both=G)
    v = compare(G,stats['scores']['envelope'][1])
    cases,history = search(G,data)
    return finish(dest,dict(plan=PLAN,sha256_lf=fingerprints(FILES),old=ref['operators'],
                  new=digest(assets),simple=v,cases=cases),{'trace.csv':history})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==36 and
            [r['after'] for r in v['simple']['grid']]==PLAN['shares'],'Sample')
    for r in v['cases']:
        require(np.linalg.norm(r['weight'],1)<=1.00000001 and
                abs(r['lower']-(r['sim']-r['emp']))<1.e-10 and
                r['separated']==(r['lower']>ms.PLAN['tolerance']),'Separation')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('source','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(study(a.source,a.out))
    print(v['simple'])
    if a.publish:
        write_json(OUT,v)
