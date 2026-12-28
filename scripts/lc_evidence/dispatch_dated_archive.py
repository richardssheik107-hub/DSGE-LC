"""#699. Read and write exact four-step attempts and independent reviews."""
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import dispatch_receipts as archive, record
from .record import require


FILES = [Path(__file__).resolve(),Path(archive.__file__).resolve(),Path(record.__file__).resolve()]
DEPTH = 4
TOL = 1.e-8
TREE = 'tree.npz'
NAMES = tuple(f'{k}{j}' for k in 'xv' for j in range(DEPTH+1))
STEPS = {2.**(-j) for j in range(11)}


def _folder(folder):
    folder = Path(folder).absolute()
    require(folder.resolve()==folder,'Ordinary unredirected attempt directory')
    archive._path(folder,folder=True)
    return folder


def _layout(X, V):
    require(all(isinstance(layers,(tuple,list)) and len(layers)==DEPTH+1 for layers in (X,V)),
            'Exactly five state layers and five control layers')
    for layers in (X,V):
        for j,a in enumerate(layers):
            require(isinstance(a,np.ndarray) and a.ndim==2 and a.shape[0]==8**j and a.shape[1]>0
                    and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
                    'Real finite arrays on the four-step eight-way tree')


def save(folder, X, V):
    """Create tree.npz exclusively and return its SHA-256 digest."""
    folder = _folder(folder)
    _layout(X,V)
    path = folder/TREE
    with path.open('xb') as fh:
        np.savez_compressed(fh,**dict(zip(NAMES,(*X,*V),strict=True)))
    return archive._payload(path)[1]


def load(folder, sha):
    """Return the original state and policy lists from an exact archive."""
    folder = _folder(folder)
    require(archive._hash(sha),'A tree SHA-256 digest is required')
    data,saved = archive._payload(folder/TREE,retain=True)
    require(saved==sha,'Exact archived tree digest')
    try:
        with np.load(BytesIO(data),allow_pickle=False) as f:
            require(len(f.files)==len(NAMES) and set(f.files)==set(NAMES),'Exact tree members')
            X,V = ([f[f'{k}{j}'] for j in range(DEPTH+1)] for k in 'xv')
    except (TypeError, KeyError, OSError, BadZipFile) as exc:
        raise ValueError('Readable numeric four-step tree archive') from exc
    _layout(X,V)
    return X,V


def _trace(trace):
    require(isinstance(trace,list) and len(trace)<=19,'Original Newton step count')
    for j,row in enumerate(trace):
        require(isinstance(row,dict) and all(archive._number(row.get(k)) for k in ('alpha','limit'))
                and (row['alpha']==0. if not j else row['alpha'] in STEPS),
                'Initial zero step and registered dyadic backtracking')
        if 'raw' in row or 'score' in row:
            require(all(isinstance(row.get(k),list) and len(row[k])==DEPTH+1
                        and all(archive._number(v) for v in row[k]) for k in ('raw','score'))
                    and row['limit']==max(*row['raw'],*row['score']), 'Residuals on all five trace layers')
        if 'merit' in row:
            require(archive._number(row['merit']) and ('raw' not in row or row['merit']>=max(row['raw']))
                    and (not j or 'merit' not in trace[j-1] or row['merit']<trace[j-1]['merit']),
                    'Finite declining trace merit')


def review(folder, head):
    """Authenticate the B review; return the full submitted trial dictionary."""
    folder = _folder(folder)
    registration,reg_sha = archive._receipt(folder/'registration.json')
    trial,trial_sha = archive._receipt(folder/'trial.json')
    accepted,_ = archive._receipt(folder/'review.json')
    require(isinstance(head,dict) and isinstance(registration,dict) and archive._same(registration,head),
            'Exact registered input')
    require(isinstance(trial,dict) and type(trial.get('passed')) is bool and 'checks' in trial
            and (trial['checks'] is None or isinstance(trial['checks'],dict))
            and (('sha' in trial)!=('error' in trial)), 'One explicit attempt and verdict')
    files = ('registration.json','trial.json','review.json')
    archive._members(folder,files=(*files,TREE) if 'sha' in trial else files)
    require(archive._same(accepted,dict(edition='B',registration=reg_sha,trial=trial_sha,
                                        passed=trial['passed'])), 'Exact B receipt')
    _trace(trial.get('trace'))
    if 'error' in trial:
        require(not trial['passed'] and isinstance(trial['error'],str) and trial['error'].strip(),
                'Explicit unresolved exception')
    else:
        load(folder,trial['sha'])
    if trial['passed']:
        checks,trace = trial['checks'],trial['trace']
        require(trace and trace[-1]['limit']<=TOL and isinstance(checks,dict)
                and not any(checks.get(k) for k in ('failed','bad','blockers'))
                and ('passed' not in checks or checks['passed'] is True), 'Passed trial must clear the numerical gate')
    return trial
