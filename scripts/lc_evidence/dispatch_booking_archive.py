"""#703. Bind dated booking trees to an independent, write-once review."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import dispatch_dated_archive as dated
from .record import require


FILES = [*dated.FILES,Path(__file__).resolve()]
TREE = dated.TREE
TOL = dated.TOL
archive = dated.archive


def _date(j):
    require(type(j) is int and j in (1,2),'Registered booking target layer')


def _layout(X, V, j):
    _date(j)
    dated._layout(X,V)
    require(all(a.shape[1]==27+int(i==j) for i,a in enumerate(X))
            and all(a.shape[1]==32+int(i==j-1) for i,a in enumerate(V)),
            'Only the target state and preceding booking controls have added coordinates')


def save(folder, X, V, j):
    """Exclusively create the five-layer tree and return its byte digest."""
    _layout(X,V,j)
    return dated.save(folder,X,V)


def load(folder, sha, j):
    """Read the exact tree and affirm the one registered extended state/control pair."""
    _date(j)
    X,V = dated.load(folder,sha)
    _layout(X,V,j)
    return X,V


def _attempt(folder, head, j, signed):
    _date(j)
    registration,reg_sha = archive._receipt(folder/'registration.json')
    trial,trial_sha = archive._receipt(folder/'trial.json')
    require(isinstance(head,dict) and set(head)=={'id','sha256_lf','original','layer'}
            and type(head['id']) is int and head['id'] in (703,705) and type(head['layer']) is int and head['layer']==j
            and isinstance(registration,dict) and archive._same(registration,head),
            'Exact registered booking input')
    require(isinstance(trial,dict) and type(trial.get('passed')) is bool and 'checks' in trial
            and (trial['checks'] is None or isinstance(trial['checks'],dict))
            and (('sha' in trial)!=('error' in trial)), 'One explicit booking attempt and verdict')
    files = ['registration.json','trial.json']
    if signed:
        files.append('review.json')
    if 'sha' in trial:
        files.append(TREE)
    archive._members(folder,files=files)
    dated._trace(trial.get('trace'))
    if 'error' in trial:
        require(not trial['passed'] and isinstance(trial['error'],str) and trial['error'].strip(),
                'Explicit unresolved booking exception')
    else:
        load(folder,trial['sha'],j)
    if trial['passed']:
        checks,trace = trial['checks'],trial['trace']
        require(trace and trace[-1]['limit']<=TOL and isinstance(checks,dict)
                and not any(checks.get(k) for k in ('failed','bad','blockers'))
                and ('passed' not in checks or checks['passed'] is True), 'Passed booking numerical gate')
    return trial,dict(edition='B',registration=reg_sha,trial=trial_sha,passed=trial['passed'])


def review(folder, head, j):
    """Read the signed attempt and keep its original trial and failure fields."""
    folder = dated._folder(folder)
    trial,expected = _attempt(folder,head,j,signed=True)
    actual,_ = archive._receipt(folder/'review.json')
    require(archive._same(actual,expected),'Exact independent booking receipt')
    return trial


def _publish(path, receipt):
    temporary = None
    try:
        with NamedTemporaryFile(mode='w',encoding='utf8',dir=path.parent,delete=False) as f:
            temporary = Path(f.name)
            json.dump(receipt,f,allow_nan=False,indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        # Windows rename rejects an existing target. POSIX rename replaces
        # it, so use an exclusive directory entry for the complete file.
        if os.name=='nt':
            temporary.rename(path)
        else:
            os.link(temporary,path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sign(folder, head, j):
    """Atomically record B after the caller has independently checked the model."""
    folder = dated._folder(folder)
    path = folder/'review.json'
    if not path.exists():
        _,expected = _attempt(folder,head,j,signed=False)
        try:
            _publish(path,expected)
        except FileExistsError:
            # A competing reviewer may have committed the same receipt.
            pass
    return review(folder,head,j)
