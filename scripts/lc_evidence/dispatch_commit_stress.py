"""#793. Verify both receipt bounds; distinguish points from unconditional exclusions."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_commit_floor as job
from .record import ROOT,read,require,digest,fingerprints

old = job.old
FILES = [*job.FILES,Path(__file__).resolve()]
PUBLIC = ROOT/'docs/validation'/job.REG.name
STAGES = job.STAGES
MODES = job.replay.MODES


def flags(a):
    return [bool(r['accept']) for r in a['stages']]


def review(row):
    require(len(row['stages'])==3,'Three nested bounds')
    out = dict(calls=0,peak=0.,least=None)
    for i,a in enumerate(row['stages']):
        if i and not row['stages'][i-1]['accept']:
            require(a==dict(accept=False,subset=True),'Use only nested failures')
        else:
            r = a['stats']
            err = max(r[k] for k in job.job.comparison.prior.CHECKS)
            require(err<=job.job.seq.TOL and a['accept']==(r['lower_bound']<=job.job.seq.TOL),
                    'Same LP certificates')
            out['calls'] += 1
            out['peak'] = max(out['peak'],err)
            if not a['accept']:
                out['least'] = r['lower_bound']
    return out


def totals(rows):
    s = [a['survive'] for a in rows]
    w = [a['witness'] for a in rows if a['strict']]
    return dict(n=len(s),strict=len(w),
                outer={k:sum(t[j] for t in s) for j,k in enumerate(STAGES)},
                point={k:sum(t[j] for t in w) for j,k in enumerate(STAGES)})


def verify(r):
    x = read(job.replay.PUBLIC)
    job.replay.verify(x)
    require(r['id']==793 and r['source']==old.canonical(fingerprints(FILES))
        and len(bytes.fromhex(r['archive']))==32 and tuple(r['windows'])==tuple(x['windows']),
        'Intact budget exercise')
    for mode in MODES:
        rows = [r['windows'][d][mode] for d in x['windows']]
        for a,b in zip([*rows,r['all'][mode]],[*x['windows'].values(),x['all']],strict=True):
            before = b[mode]['continued']
            require(a['n']==before['n']-before['excluded'] and a['strict']==before['strict'],
                    'No rerunning or dropping a rejected cell')
            for key,n in [('outer','n'),('point','strict')]:
                u = a[key]
                require(tuple(u)==STAGES and 0<=u['anchored']<=u['linked']<=u['labor']<=a[n],
                        'Budget ordering')
            require(all(a['point'][k]<=a['outer'][k] for k in STAGES),'Point within hull')
        for key in ('outer','point'):
            for k in STAGES:
                require(sum(a[key][k] for a in rows)==r['all'][mode][key][k],'Window totals')
    n = sum(a['n'] for a in r['all'].values())
    for q in r['quality'].values():
        require(n<=q['calls']<=3*n and q['peak']<=1.e-9<q['least'] and q['width']<1.e-9 and
                q['error']<1.e-8 and q['slack']>=0. and q['gamma']>=0.,'Original and LP bounds')
    return r['all']


def collect(lab):
    entries = job.winners(lab)
    folder = lab/job.FOLDER
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT),'Private records only')
    sig = job.signature()
    hashes,quality = {},{}
    merged = {}
    for ed in 'AB':
        seen,budget,parents = set(),[],{}
        for lane in range(8):
            p = folder/f'{ed}{lane}.json'
            a = read(p)
            require(a['id']==793 and a['lane']==lane and a['edition']==ed and a['source']==sig
                and a['proof']==digest(p.with_suffix('.npz')),'Signed receipt lane')
            hashes[p.stem] = digest(p)
            parents.update(a['parents'])
            n = 0
            for key,b in a['records'].items():
                q = entries[key]
                require(key not in seen and q['address'][1]%8==lane and
                        bool(b['witness_gaps'])==(q['comparison']['continued']['label']=='strict'),
                        'Roster with all strict receipts')
                seen.add(key)
                result = review(b)
                budget.append(result)
                n += result['calls']
                w = b['witness_gaps']
                v = dict(survive=flags(b),strict=bool(w),
                         witness=[any(f[j]<=1.e-8 for f in w) for j in range(3)])
                require(all(not t or s for t,s in zip(v['witness'],v['survive'],strict=True)),
                        'No inner success when rejected')
                if ed=='A':
                    merged[key] = v
                else:
                    require(merged[key]==v,'Independent decision agreement')
            with np.load(p.with_suffix('.npz'),allow_pickle=False) as z:
                ends,raw = z['ends'],z['values']
                require(len(ends)==n and (np.diff(np.r_[0,ends])>0).all()
                    and ends[-1]==len(raw) and np.isfinite(raw).all(),'Complete certificate stream')
        require(seen==set(entries),'All outer survivors')
        quality[ed] = dict(calls=sum(v['calls'] for v in budget),peak=max(v['peak'] for v in budget),
                least=min(v['least'] for v in budget if v['least'] is not None),
                error=max(v['error'] for v in parents.values()),width=max(v['width'] for v in parents.values()),
                gamma=min(v['gamma'] for v in parents.values()),slack=min(v['slack'] for v in parents.values()),
                parents=len(parents))
    archive = folder/'combined.json'
    old.store(archive,dict(hashes=hashes,merged=merged))
    def summary(d):
        return {m:totals([v for k,v in merged.items() if entries[k]['address'][4]==i and
                          (d is None or entries[k]['address'][0]==d)]) for i,m in enumerate(MODES)}
    stages = {d:summary(d) for d in read(job.replay.PUBLIC)['windows']}
    return dict(id=793,source=old.canonical(fingerprints(FILES)),archive=digest(archive),
                quality=quality,all=summary(None),windows=stages)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(not args.publish or args.lab is not None,'Private results before aggregation')
    result = collect(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        old.store(PUBLIC,result)
