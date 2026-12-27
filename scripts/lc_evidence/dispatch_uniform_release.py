"""#645. Eight openings under a single projected leaf, separate from the original adjudication."""
import argparse
from pathlib import Path
import numpy as np
from . import (dispatch_terminal_release as previous, dispatch_uniform_solve as solver,
               dispatch_uniform_interior as interior, dispatch_uniform_pool as pool)
from .record import ROOT, read, require, digest, write_json, fingerprints

PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_uniform_20261228.json'
INTERIOR = ROOT/'docs/validation/lc_evidence_dispatch_uniform_interior_20261228.json'
FILES = list(dict.fromkeys([*previous.FILES,previous.BASELINE,*solver.FILES,*interior.FILES,*pool.FILES,
                            Path(__file__).resolve()]))
six, old = previous.six, previous.original


def source():
    files = fingerprints(FILES)
    return dict(files=len(files),sha256_lf=previous.release.previous.hash_object(files))


def inspect(root,case):
    k = case['pair']
    folder = root/'runs636'/f'pair{k}' if k else root/'runs627/both/rank0'
    receipt = digest(folder/'review.json')
    header = read(folder/'registration.json')
    original, sha = previous.record(folder,header,k)
    require(case['receipt']==receipt and original['passed']==case['passed'] and sha,
            'No replacement of the original verdict')
    if case['passed']:
        audit = read(root/f'interior645_{k}.json')
        require(audit['id']==645 and audit['pair']==k and audit['receipt']==receipt
                and audit['sha256_lf']==fingerprints(interior.FILES) and
                (not audit['passed'] or audit['after']==original['after']),
                'Accepted original rechecked under the projected equation')
        four,five,incumbent = case['means']
        require(incumbent==original['after']['mean'],'Unchanged statistic on interior tree')
        route = 'rechecked'
    else:
        require(header['pair']==k and header['sha256_lf']==fingerprints(old.run.FILES),
                'Signed matched four- and five-step inputs')
        four,five = header['four']['mean'],header['five']['mean']
        inherited = k==4
        directory = root/('runs638' if inherited else 'runs645')/f'pair{k}'
        head = read(directory/'registration.json')
        file = root/f'violation637_{k}.json'
        ids = solver.offending(k,original,read(file),receipt) if not inherited else (
            read(file)['results'][0]['issues']['debt_W']['6']['rows'])
        require(head['id']==(638 if inherited else 645) and head['pair']==k and head['source']==digest(file)
                and head['sha256_lf']==fingerprints(previous.alt.FILES if inherited else solver.FILES) and
                head['offending']==len(ids)>0 and 0<=head['derivative']<1.e-11 and head['initial_peak']>0.,
                'Same projected leaf for all whole-tree corrections')
        audit,_ = previous.record(directory,head,k)
        route = 'resolved'
    ok = audit['passed']
    info = dict(pair=k,route=route,passed=ok)
    if 'checks' in audit:
        checks = audit['checks']
        require(interior._verdict(checks,k,True)==ok,'All terminal and dynamic conditions')
        counts = [u['worker_binding'] for u in checks]
        require(counts[0]==counts[1],'Both collateral signs share the physical actions')
        info.update(peak=max(c['limit'] for c in checks),bound=counts[0],
                    strict_min=min(c['minima']['strict'] for c in checks),
                    worker=max(c['maxima'][n] for c in checks for n in previous.alt.guard.leaf.WORKER_KEYS))
    else:
        require(not ok and 'error' in audit,'Keep numerical failures')
    return info,dict(pair=k,passed=ok,four=four,five=five,six=audit['after']['mean'] if ok else None)


def project(root,interior_only=False):
    require(not root.resolve().is_relative_to(ROOT),'Use the authorized archive')
    original = read(root/'high636.json')
    require(original['summary']==read(old.PUBLIC) and original['market'] is None,
            'No pooling of the original attempt')
    previous.verify(read(previous.BASELINE),baseline=True)
    stamp = source()
    if interior_only:
        details = [inspect(root,c)[0] for c in original['cases'] if c['passed']]
        require(stamp==source(),'Stable interior replay')
        return dict(id=645,scope='original_interiors',source=stamp,signs_per_pair=2,
                    edges_per_sign=six.EDGES,attempts=details,passed=sum(d['passed'] for d in details),
                    uniform=None)
    previous.verify(read(previous.PUBLIC))
    details,rows = zip(*(inspect(root,item) for item in original['cases']),strict=True)
    summary = pool.pool(list(rows))
    require(stamp==source(),'Stable inputs')
    return dict(id=645,source=stamp,signs_per_pair=2,edges_per_sign=six.EDGES,
                attempts=list(details),passed=sum(d['passed'] for d in details),uniform=summary)


def verify(body,interior_only=False):
    ref = read(previous.BASELINE if interior_only else previous.PUBLIC)
    previous.verify(ref,baseline=interior_only)
    cases = body['attempts']
    rejected = [u['pair'] for u in ref['failures']]
    expected = [k for k in range(8) if not interior_only or k not in rejected]
    require(body['id']==645 and body['source']==source() and body['edges_per_sign']==599184
            and body['signs_per_pair']==2 and not ref['numerical'] and
            [u['pair'] for u in cases]==expected and body['passed']==sum(u['passed'] for u in cases),
            'Both signs throughout')
    if interior_only:
        require(body.get('scope')=='original_interiors' and body['uniform'] is None,
                'Never report an average across rechecked interior trees alone')
    else:
        require(cases[4]['passed']==ref['alternative']['passed'], 'Same projected pair 4')
    for c in cases:
        route = 'resolved' if c['pair'] in rejected else 'rechecked'
        require(c['route']==route and type(c['passed']) is bool,'One explicit verification per pair')
        if c['passed']:
            require(0.<=c['worker']<=1.e-8 and 0.<=c['peak']<=1.e-8 and
                    np.isfinite(c['strict_min']) and c['strict_min']>0. and
                    type(c['bound']) is int and c['bound'] in range(8**6+1),
                    'Every accepted tree meets the original tolerances')
    results = body['uniform']
    if body['passed']<8:
        require(results is None,'No partial distribution')
    else:
        s,d,u = map(np.asarray,(results['signs'],results['draws'],results['changes']))
        require(s.shape==(3,4) and np.isin(s,(-1,0,1)).all() and
                d.shape==(3,) and d.dtype.kind=='i' and (d>=0).all() and (d<=8).all() and
                u.shape==(2,4) and np.isfinite(u).all() and (u>=0).all(),
                'Sign and change summaries only')
    return previous.release.previous.hash_object(body)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    p.add_argument('--interior-only',action='store_true',help='Recheck original interiors, never aggregate')
    a = p.parse_args()
    path = INTERIOR if a.interior_only else PUBLIC
    data = project(a.private,a.interior_only) if a.private else None
    if a.publish:
        require(data is not None,'Private replay required')
        verify(data,a.interior_only)
        write_json(path,data)
    body = read(path)
    if data is not None:
        require(data==body,'Uniform policy audit')
    print('Verified projected candidates' if data else 'Portable checks',verify(body,a.interior_only))
