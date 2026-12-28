"""#670. Freeze the accepted #654 pair-four root and its eight child seeds."""
import hashlib
from pathlib import Path

import numpy as np

from . import (dispatch_high as high, dispatch_receipts as archive,
               dispatch_roll_six as roll, dispatch_terminal_release as terminal,
               dispatch_warm_tree as warm)
from .record import fingerprints, require


FILES = list(dict.fromkeys([*high.FILES,*roll.FILES,*terminal.FILES,*warm.FILES,
                            Path(archive.__file__).resolve(),Path(__file__).resolve()]))
PAIR, ARM, RULE = 4, 'both', 'i1_near'
SIGNS = (2*PAIR+1,2*PAIR)
six, tp = warm.six, warm.tp
KEYS = ('day','month','layer','sign','cover','ratio','delta')


def _array_sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        little = np.ascontiguousarray(a,dtype='<f8')
        h.update(np.asarray((little.ndim,*little.shape),dtype='<u8').tobytes())
        h.update(memoryview(little).cast('B'))
    return h.hexdigest()


def child(x, v, k):
    """Return independent copies of the stored child opening and its d5 seed."""
    require(type(k) is int and k in range(8) and len(x)==7 and x[1].shape==(8,27),
            'One stored successor of the complete accepted pair-four root')
    opening = x[1][k].copy()
    seed = roll.seed(v,k)
    certificate = dict(child=k,opening_sha=_array_sha(opening),seed_sha=_array_sha(*seed))
    return opening,seed,certificate


def _diagnosis(path, original_receipt, original):
    report,sha = archive._receipt(path)
    results = report['results']
    check = terminal.alt.check
    require(report['id']==637 and report['receipt']==original_receipt
            and report['sha256_lf']==fingerprints(check.FILES)
            and tuple(r['sign'] for r in results)==SIGNS
            and report['summary']==check.summarize(results), 'Signed #637 diagnosis for this original root')
    ids = []
    for r,c in zip(results,original['checks'],strict=True):
        require(r['sign']==c['sign'] and abs(r['minimum']-c['minima']['strict'])<=1.e-11
                and not c['passed'] and not c['failed'] and set(c['bad'])=={'strict'}
                and set(r['issues'])=={'debt_W'} and set(r['issues']['debt_W'])=={'6'},
                'Original saved tree rejected solely on the terminal worker margin')
        rows = r['issues']['debt_W']['6']['rows']
        require(isinstance(rows,list) and rows and all(type(j) is int and 0<=j<8**6 for j in rows)
                and all(a<b for a,b in zip(rows[:-1],rows[1:],strict=True)), 'Complete unique worker addresses')
        ids.append(rows)
    require(ids[0]==ids[1],'Same worker failures on both original signs')
    return sha,len(ids[0])


def _warm(folder, original_receipt, original_tree, diagnosis, offending):
    header,registration = archive._receipt(folder/'registration.json')
    init = header['initialization']
    require(header['id']==654 and type(header['pair']) is int and header['pair']==PAIR
            and header['sha256_lf']==fingerprints(warm.FILES) and header['prior']==original_receipt
            and header['parent_sha']==original_tree and header['source']==diagnosis
            and header['offending']==offending and 0.<=header['derivative']<1.e-11
            and init['converged'] is True and init['stop']=='internal' and init['nodes']==8**6
            and 0.<=init['limit']<=warm.warm.TOL and archive._hash(init['control_sha']),
            'Same signed #654 reinitialization of the original rejected tree')
    audit,sha = terminal.record(folder,header,PAIR)
    trial,_ = archive._receipt(folder/'trial.json')
    _,review = archive._receipt(folder/'review.json')
    require(audit['passed'] is True and archive._hash(sha) and trial['sha']==sha
            and tuple(r['sign'] for r in audit['checks'])==SIGNS
            and trial['trace'][0]==dict(alpha=0.,**header['first']),
            'Warm pair four must have passed both signs from the registered start')
    return dict(warm_registration=registration,warm_review=review,warm_tree=sha)


def prepare(base, root, edition):
    """Return uninstalled t, full signed X and V, and a private JSON registration.

    A and B reconstruct the high opening independently and consume the same
    accepted corrective tree. This loads just that d6 tree. The earlier
    signed receipts supply the other full-tree verdicts.
    """
    require(edition in ('A','B'),'One independent archive edition')
    base,root = map(archive._root,(base,root))
    require(not root.is_relative_to(base) and not base.is_relative_to(root),'Separate input and experiment archives')
    original = archive._root(root/'runs636'/f'pair{PAIR}')
    folder = archive._root(root/'runs654'/f'pair{PAIR}')
    members = ('registration.json','trial.json','kernel.json','audit.json','review.json','tree.npz')
    for directory in (original,folder):
        archive._members(directory,files=members)
    stamp = fingerprints(FILES)
    t,key,_,expected = high.prepare(base,root,PAIR,edition)
    registered,_ = archive._receipt(original/'registration.json')
    require(archive._same(registered,expected) and expected['id']==636 and expected['pair']==PAIR
            and expected['arm']==ARM and key['sign']==SIGNS[0]
            and (t.ix,t.mode,t.closure,t.ns,t.nu,t.lam)==(1,'near','worker',27,32,1.),
            'Same original high-cover #636 opening and unmodified rule')
    audit,sha = terminal.record(original,expected,PAIR)
    require(audit['passed'] is False and archive._hash(sha),'Original #636 pair four must be the rejected signed tree')
    _,receipt = archive._receipt(original/'review.json')
    diagnosis,offending = _diagnosis(root/f'violation637_{PAIR}.json',receipt,audit)
    source = dict(original_review=receipt,original_tree=sha,diagnosis=diagnosis,
                  **_warm(folder,receipt,sha,diagnosis,offending))
    x,v = six.load(folder/'tree.npz',source['warm_tree'])
    require(np.array_equal(t.s,x[0][0]),'Same positive opening state as the #636 high-cover source')
    with six.d5.model.installed(t,ARM):
        y = t.move(x[0],t.allocation(x[0],v[0]))
    require(y.shape==(1,8,27) and np.allclose(y[0],x[1],atol=roll.roll.root_audit.STATE,rtol=0.),
            'Same eight ordered successors under the frozen root control')
    children = [child(x,v,k)[2] for k in range(8)]
    require(stamp==fingerprints(FILES),'Stable root authentication code')
    header = dict(id=670,pair=PAIR,arm=ARM,rule=RULE,key={k:key[k] for k in KEYS},source=source,
                  sha256_lf=stamp,root_control_sha=_array_sha(v[0]),children=children)
    return t,x,v,header
