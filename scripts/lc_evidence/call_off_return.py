"""G6 re-entry after the signed adjustment has been fully reversed."""
import argparse
from pathlib import Path

import numpy as np

from . import call_off_tree as tr
from .record import (check_hashes, digest, fingerprints, private_directory, read, require, write_json)

FILES = [*tr.FILES,Path(__file__).resolve()]
PLAN = dict(tree=tr.PLAN,terminal=256,next=4096,collapse='exact equality except collateral; full ledgers')


def policy(m,f,x):
    # The policy omits collateral in slack states. Rebuild all 16 constraints separately.
    require(3 not in f.adjusted.__globals__['jets'].KEEP,'Missing state in policy key')
    keep = np.delete(x,3,axis=1)
    _,i,j = np.unique(keep,axis=0,return_index=True,return_inverse=True)
    j = j.reshape(-1)
    pieces = [f.adjusted(x[i[t:t+32]]) for t in range(0,len(i),32)]
    y,h,err = [np.vstack(a)[j] for a in zip(*pieces,strict=True)]
    z = m.recover(x,y,h)
    z['settlement_error'] = abs(err).max(1)
    return z,len(i)


def check(m,f,path):
    a = tr.st.a
    x = path['end'].reshape(256,28)
    require((x[:,27]==0.).all(),'Reversal not completed')
    x = x[:,:27]
    z,n = policy(m,f,x)
    for j,k in enumerate(tr.KEYS):
        if k!='fee_move':
            np.testing.assert_allclose(z[k],path['end_values'][:,j],atol=1.e-13,rtol=0)
    y = m.successors(x,z)
    flat = y.reshape(4096,27)
    future,k = policy(m,f,flat)
    rows = list(a.branches(m,x,z,y,future,a.detail(m,x,z),a.detail(m,flat,future)))
    names = list(rows[0]['raw'])
    require(len(rows)==256 and all(list(r['raw'])==names for r in rows),'Terminal audit rows')
    raw = np.array([list(r['raw'].values()) for r in rows])
    floor = np.array([r['floor'] for r in rows])
    settle = np.array([r['settlement'] for r in rows])
    invalid = np.flatnonzero([not tr.st.rep.passes(r) for r in rows])
    summary = dict(representatives=[n,k],peak=float(abs(raw).max()),floor=float(floor.min()),
                   settlement=float(settle.max()),failures=len(invalid),
                   binding=names[abs(raw).max(0).argmax()])
    return summary,dict(raw=raw,names=names,floor=floor,settlement=settle,invalid=invalid)


def run(base,original,source,trees,out,s):
    private_directory(out)
    m,f,X,ref = tr.environment(base,original,source,s)
    v = read(trees/'audit.json')
    check_hashes(v,tr.FILES)
    require(v['record']==ref['file'] and v['s']==s and v['plan']==tr.PLAN and v['keys']==tr.KEYS,
            'Scheduling tree provenance')
    info = dict(plan=PLAN,sha256_lf=fingerprints(FILES),s=s,input=digest(trees/'audit.json'),cases=[])
    for j,case in enumerate(v['cases']):
        file = trees/case['file']
        require(case['hash']==digest(file),'Treatment archive')
        with np.load(file,allow_pickle=False) as path:
            np.testing.assert_array_equal(path['x'][0,:27],X[case['time'],case['path']])
            rec,res = check(m.old,f,path)
        with (out/file.name).open('xb') as handle:
            np.savez_compressed(handle,**res)
        info['cases'].append(dict(file=file.name,hash=digest(out/file.name),**rec))
        if (j+1)%8==0:
            print(s,j+1,max(u['peak'] for u in info['cases']),sum(u['failures'] for u in info['cases']),flush=True)
    write_json(out/'audit.json',info)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ['base','original','source','trees','out']:
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--s',type=int,required=True,choices=tr.PLAN['factors'])
    a = p.parse_args()
    run(a.base,a.original,a.source/str(a.s),a.trees/str(a.s),a.out/str(a.s),a.s)
