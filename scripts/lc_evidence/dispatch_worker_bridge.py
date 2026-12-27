"""#640. Worker balance decomposition at matched addresses of the rejected demand openings."""
from pathlib import Path
import argparse
import numpy as np
from . import dispatch_terminal_release as prev
from .record import ROOT, digest, read, require, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_worker_bridge_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_worker_bridge_20261228.json'
FILES = [*prev.FILES, prev.BASELINE, REG, Path(__file__).resolve()]
six, release = prev.six, prev.release
TOL = 1.e-10


def code():
    table = fingerprints(FILES)
    return dict(files=len(table),sha256_lf=release.previous.hash_object(table))


def cash(t, path, ids):
    """Reconstruct the dated budget from actual hours and household consumption."""
    x,v = path
    rows = []
    for j in range(7):
        a = ids//8**(6-j)
        z = t.allocation(x[j][a],v[j][a])
        rows.append(np.column_stack((x[j][a,11],z['w'],z['nw'],z['consumption'][:,0],
                                    z['bond_price'],z['next_bonds'][:,0])))
    return np.array(rows)


def bridge(low, high):
    """First axis is time. Each column follows one common shock history."""
    require(low.shape==high.shape and low.ndim==3 and low.shape[0]==7 and
            low.shape[1]>0 and low.shape[2]==6, 'Matched six-step histories')
    errors = [float(abs(low[0,:,0]-high[0,:,0]).max())]
    for x in (low,high):
        require(np.isfinite(x).all() and x[:,:,1:5].min()>0., 'Positive price, labor and consumption')
        initial,w,n,c,q,b = np.moveaxis(x,2,0)
        errors.extend([float(abs(initial[1:]-b[:-1]).max()),
                       float(abs(initial+w*n-c-q*b).max())])
    _,w,n,_,q,b = np.moveaxis(.5*(high+low),2,0)
    lag,dw,dn,dc,dq,db = np.moveaxis(high-low,2,0)
    flows = np.stack((n*dw,w*dn,-dc,-b*dq),axis=2)
    pieces = np.zeros_like(flows)
    for j in range(7):
        pieces[j] = flows[j]
        pieces[:j+1] /= q[j,:,None]
        errors.append(float(abs(pieces[:j+1].sum((0,2))-db[j]).max()))
    terminal = np.stack((lag[-1],flows[-1,:,:3].sum(1),flows[-1,:,3]),axis=1)/q[-1,:,None]
    errors.append(float(abs(terminal.sum(1)-db[-1]).max()))
    errors.append(float(abs(terminal[:,0]-pieces[:-1].sum((0,2))).max()))
    require(max(errors)<=TOL, 'Worker face and price identity and inherited stock')
    return dict(n=low.shape[1],gap=float(db[-1].mean()),identity=max(errors),
                sources=pieces.mean(1).tolist(),terminal=terminal.mean(0).tolist(),
                negative=(terminal<0.).sum(0).tolist(),below_tolerance=(terminal< -TOL).sum(0).tolist())


def load(root,report,k):
    d = root/'runs636'/f'pair{k}' if k else root/'runs627/both/rank0'
    c = report['cases'][k]
    require(c['pair']==k and c['receipt']==digest(d/'review.json'),'Same signed opening')
    head = read(d/'registration.json')
    require(head['sha256_lf']==fingerprints(prev.alt.high.FILES if k else six.FILES)
            and head['arm']=='both' and (head['pair']==k if k else head['rank']==0),
            'Original full-shock comparison')
    audit,sha = prev.record(d,head,k)
    require(audit['passed']==c['passed'] and sha is not None, 'Both saved controls')
    return six.load(d/'tree.npz',sha)


def compare(t,root,report,k):
    require(k in range(4,8) and report['cases'][k-4]['passed'],'Admissible negative-demand counterpart')
    row = report['cases'][k]
    if row['passed']:
        return dict(pair=k,status='passed')
    if 'limit' not in row:
        return dict(pair=k,status='numerical_failure')
    d = read(root/f'violation637_{k}.json')
    require(d['id']==637 and d['receipt']==row['receipt'] and
            d['sha256_lf']==fingerprints(prev.alt.check.FILES)
            and d['summary']==prev.alt.check.summarize(d['results'])
            and [x['sign'] for x in d['results']]==[2*k+1,2*k], 'Bound diagnostics')
    indices = [a['issues'].get('debt_W',{}).get('6',{}).get('rows',[]) for a in d['results']]
    require(indices[0]==indices[1]==sorted(set(indices[0])),'Common stored locations')
    if not indices[0]:
        return dict(pair=k,status='no_terminal_worker_violation')
    ids = np.asarray(indices[0])
    require(ids.dtype.kind=='i' and ids.min()>=0 and ids.max()<8**6, 'Terminal addresses')
    lo,hi = load(root,report,k-4),load(root,report,k)
    m = t.m
    shock = m.eps[2*k+1]-m.eps[2*(k-4)+1]
    np.testing.assert_array_equal(shock,[2.,0.,0.,0.])
    expected = np.zeros(t.ns)
    expected[0] = 2.*m.p.shock_scales[0]
    np.testing.assert_allclose(hi[0][0][0]-lo[0][0][0],expected,atol=1.e-11,rtol=0.)
    # Date each path by innovations rather than persistent state signs.
    for x,_ in (lo,hi):
        for j in range(1,7):
            a = ids//8**(6-j)
            children = x[j][a,:3].copy()
            children[:,0] -= x[j][a,23]
            children[:,1:] -= x[j-1][a//8,1:3]*np.asarray(m.p.shock_persistence[1:3])
            np.testing.assert_allclose(children,m.eps[2*(a%8)+1,:3]*np.asarray(m.p.shock_scales[:3]),
                                       atol=1.e-11,rtol=0.)
    low,high = cash(t,lo,ids),cash(t,hi,ids)
    floor = m.p.debt_floors[0]
    require(low[-1,:,5].min()>floor and high[-1,:,5].max()<=floor and
            abs(high[-1,:,5].min()-floor-d['summary']['debt_W']['6']['minimum'])<=1.e-11,
            'Terminal breaches and admissible comparators')
    return dict(pair=k,status='matched',**bridge(low,high))


def project(base,root):
    prev.verify(read(prev.BASELINE),baseline=True)
    source = code()
    ref = read(prev.original.PUBLIC)
    prev.original.verify(ref)
    report = read(root/'high636.json')
    prev.replay.saved_rejections(report)
    require(report['summary']==ref and report['market'] is None and ref['distribution'] is None,
            'No market prediction under these trees')
    t = six.parallel.live_arrival.system(base.parent,1,'near','B')
    require(tuple(t.m.p.shock_names)==('z_omega','z_m','z_pj','z_kappa'),'Shock ordering')
    with six.d5.model.installed(t,'both'):
        matches = [compare(t,root,report,k) for k in range(4,8)]
    require(source==code(),'Same verification inputs')
    return dict(id=640,source=source,matches=matches)


def verify(data):
    prev.original.verify(read(prev.original.PUBLIC))
    require(data['id']==640 and data['source']==code() and
            [d['pair'] for d in data['matches']]==list(range(4,8)), 'Four matched comparisons')
    check = read(prev.BASELINE)
    prev.verify(check,baseline=True)
    old = {z['pair']:z for z in check['failures']}
    for d in data['matches']:
        k = d['pair']
        if k not in old:
            require(d['status']==('numerical_failure' if k in check['numerical'] else 'passed'),
                    'Correct original verdict')
            continue
        stats = old[k]['violations'].get('debt_W',{}).get('6')
        if stats is None:
            require(d['status']=='no_terminal_worker_violation', 'No invented worker breach')
            continue
        require(d['status']=='matched' and 0<d['n']*2==stats['positions'] and
                0.<=d['identity']<=TOL and d['gap']<0.,'All original signed breaches')
        f,g = np.array(d['sources']),np.array(d['terminal'])
        require(f.shape==(7,4) and g.shape==(3,) and np.isfinite(f).all() and np.isfinite(g).all()
                and abs(f.sum()-d['gap'])<=TOL and abs(g.sum()-d['gap'])<=TOL
                and abs(f[:-1].sum()-g[0])<=TOL and abs(f[-1,:3].sum()-g[1])<=TOL and
                abs(f[-1,3]-g[2])<=TOL and len(d['negative'])==len(d['below_tolerance'])==3
                and all(0<=a<=b<=d['n'] for a,b in zip(d['below_tolerance'],d['negative'],strict=True)),
                'Time and source accounting')
    return release.previous.hash_object(data)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(bool(a.base)==bool(a.private),'Supply both private directories together')
    data = project(a.base,a.private) if a.private else None
    if a.publish:
        require(data is not None,'Private replay required')
        verify(data)
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    body = read(PUBLIC)
    if data is not None:
        require(body==data,'Reconstructed worker budget comparison')
    print('Verified private budget' if data else 'Portable checks',verify(body))
