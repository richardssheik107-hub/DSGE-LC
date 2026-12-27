"""#636. Reconstruct one six-step high-coverage conditional distribution, never drop a pair."""
from pathlib import Path
import argparse
import numpy as np
from . import dispatch_high as run
from .record import ROOT, digest, read, require, write_json, fingerprints

six=run.six
release=run.release
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_high_20261228.json'
FILES=[*run.FILES,Path(__file__).resolve()]
market=six.roll.market
sign=market.market.seq.signs


def code():
    pins=fingerprints(FILES)
    return dict(files=len(pins),sha256_lf=release.previous.hash_object(pins))


def observed_paths(t,tree,key):
    x,v=tree
    j=key['layer']
    levels={}
    for i in (j-1,j):
        z=t.allocation(x[i],v[i])
        levels[i]=market.levels(z,six.d5.model.observed(t.m,z))
    paths,=market.market.transitions(levels,j,1)
    require(paths.shape==(8**j,4) and np.isfinite(paths).all(),'Every target transition')
    return paths


def pool(cases):
    require(len(cases)==8 and [u['pair'] for u in cases]==list(range(8)),'Eight paired openings')
    if not all(u['passed'] for u in cases):
        return None,None
    rows=np.array([row['means'] for row in cases])
    paths=np.array([row['paths'] for row in cases])
    require(rows.shape==(8,3,4) and paths.shape[:2]==(8,3) and paths.ndim==4 and
            paths.shape[2] in (8,64) and paths.shape[3]==4 and np.isfinite(paths).all(),
            'Matched pair-level summaries')
    np.testing.assert_allclose(paths.mean(2),rows,atol=1.e-11,rtol=0.)
    means=rows.mean(0)
    moves=sign(means)
    same=sign(rows)
    statuses=sign(paths[:,:,:,2])
    total=8*paths.shape[2]
    signs={k:(statuses==j).sum((0,2)).tolist() for k,j in [('draw',-1),('flat',0),('build',1)]}
    return dict(pooled_draw=(moves[:,2]<0).tolist(),pairs_draw=(same[:,:,2]<0).sum(0).tolist(),
                branches=total,branch_stock=signs,switches=(moves[1:]!=moves[:-1]).sum(1).tolist(),
                pair0_disagreement=(same[0]!=moves).sum(1).tolist(),
                pair_disagreement=(same!=moves).sum((0,2)).tolist()),means


def load_case(base,root,k):
    t,key,_,head=run.prepare(base,root,k,'B')
    arm=run.P['arm']
    directory=root/'runs636'/f'pair{k}' if k else root/'runs627'/arm/'rank0'
    if not k:
        header=read(directory/'registration.json')
        require(header['day']==key['day'] and head['reference']==digest(directory/'review.json') and
                header['before']==head['five'],'Signed incumbent')
    else:
        header=head
    record=six.signed(directory,header)
    trial=read(directory/'trial.json')
    six.trace(trial)
    item=dict(pair=k,passed=record['passed'],steps=len(trial['trace'])-1,
              receipt=digest(directory/'review.json'))
    if 'error' in trial:
        require(not record['passed'] and trial['error']==record['error'],'Recorded failure')
        return item,key['day']
    require(release.review.check_pair(record['checks'],k,six.EDGES)==record['passed'],
            'Two original signs per opening')
    for row in record['checks']:
        release.margins_check(row)
        require(row['passed']==(not row['bad'] and not row['failed'] and row['limit']<=1.e-8
                and not any(z['over'] or z['nonpositive'] for z in row['margins'])),'Margin classification')
    tree=six.load(directory/'tree.npz',trial['sha'])
    np.testing.assert_array_equal(tree[0][0],t.s[None])
    item['limit']=max(c['limit'] for c in record['checks'])
    if not item['passed']:
        return item,key['day']
    _,lookup,days,_=six.roll.obtain(base,root,arm,k,'B')
    original,x,v,five,seals=lookup(days.index(key['day']))
    require(seals==head['seals'] and original['sign']==key['sign'] and
            original['layer']==key['layer'],'Same inputs across depths')
    snapshots=[head['four'],head['five'],record['after']]
    with six.d5.model.installed(t,arm):
        paths=[]
        for values,expected in zip([(x,v),five,tree],snapshots,strict=True):
            require(six.d5.snapshot(t,*values,key)==expected,'Same matched statistic')
            paths.append(observed_paths(t,values,key).tolist())
    item.update(means=[r['mean'] for r in snapshots],paths=paths)
    return item,key['day']


def project(base,root):
    release.verify(read(release.PUBLIC))
    stamp=code()
    cases,days=[],[]
    for k in range(8):
        z,d=load_case(base,root,k)
        cases.append(z)
        days.append(d)
        print('verified pair',k,z['passed'],flush=True)
    require(len(set(days))==1,'One common target')
    distribution,means=pool(cases)
    internal=None
    if means is not None:
        path=root/'score608'/run.P['arm']/(run.P['rule']+'.json')
        binding=root/'hull617'/(run.P['rule']+'.json')
        require(read(root/'pool625.json')['sources'][run.P['rule']]==digest(binding) and
                read(binding)['seals'][run.P['arm']]==digest(path),'Full original mean')
        np.testing.assert_allclose(means[0],read(path)['means'][days[0]],atol=1.e-11,rtol=0.)
        target=[]
        for edition in ('A','B'):
            panel=market.old.score.seq.market.panel(base.parent,edition)
            values=market.market.observed(panel,market.DATES,'steel')
            target.append(dict(zip(market.DATES,values,strict=True))[days[0]])
        np.testing.assert_array_equal(*target)
        internal=dict(means=means.tolist(),matches=(sign(means)==sign(np.asarray(target[0]))).tolist())
    body=dict(id=636,source=stamp,attempts=len(cases),passed=sum(u['passed'] for u in cases),
              peak=max([r['limit'] for r in cases if r['passed']],default=None),distribution=distribution)
    out=root/'high636.json'
    detail=dict(summary=body,market=internal,cases=cases)
    require(stamp==code(),'Stable procedure')
    if not out.exists():
        write_json(out,detail)
    require(read(out)==detail,'Reproduced distributions')
    return body


def verify(body):
    require(body['id']==636 and body['source']==code() and body['attempts']==8 and
            1<=body['passed']<=8 and 0.<=body['peak']<=1.e-8,'Matched scope')
    if body['passed']!=8:
        require(body['distribution'] is None,'Never aggregate a partial result')
    else:
        d=body['distribution']
        require(d['branches'] in (64,512) and len(d['switches'])==2 and
                len(d['pooled_draw'])==len(d['pairs_draw'])==3,'Complete depths')
        for j in range(3):
            require(sum(d['branch_stock'][k][j] for k in ('draw','flat','build'))==d['branches']
                    and 0<=d['pairs_draw'][j]<=8 and 0<=d['pair0_disagreement'][j]<=4
                    and 0<=d['pair_disagreement'][j]<=32,'Signed transition counts')
    return release.previous.hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(bool(a.base)==bool(a.private),'Both private folders together')
    data=project(a.base,a.private) if a.private else None
    if a.publish:
        require(data is not None,'Private replay required')
        verify(data)
        write_json(PUBLIC,data)
    signed=read(PUBLIC)
    if data is not None:
        require(data==signed,'Reconstructed high-anchor summary')
    print('Verified private cases' if data else 'Portable checks',verify(signed))
