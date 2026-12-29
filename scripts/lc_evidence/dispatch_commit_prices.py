"""#795. Keep repriced and original paths paired, split first versus second receipts."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_commit_reprice as check
from .record import ROOT,read,require,digest,fingerprints


FILES = [*check.FILES,Path(__file__).resolve()]
old = check.old
PUBLIC = ROOT/'docs/validation'/check.REG.name
MODES = check.prev.MODES
TOL = check.TOL
DAYS = old.DAYS


def audit(a):
    first,second,both = a
    require(len(a)==3 and all('stats' in w for w in a[:2]),'Separated monthly decisions')
    if not (first['accept'] and second['accept']):
        require(both==dict(accept=False,subset=True),'One failed month is enough')
    if 'stats' not in both and 'subset' not in both:
        require(both==dict(accept=True,shared=True) and first['accept'] and second['accept'],
                'A common earlier point')
    return [w['accept'] for w in a]


def gather(lab,e,sig):
    folder = lab/check.FOLDER
    entries,hashes = {},{}
    calls = shared = subset = 0
    peak,least,width = 0.,np.inf,0.
    for k in range(8):
        p = folder/f'{e}{k}.json'
        obj = read(p)
        require(obj['source']==sig and obj['id']==795 and obj['lane']==k and obj['edition']==e and
                obj['proof']==digest(p.with_suffix('.npz')) and tuple(obj['records'])==DAYS,
                'Stable physical and CES checks')
        width = max(width,max(obj['width'].values()))
        hashes[p.stem] = digest(p)
        m = 0
        for d,rows in obj['records'].items():
            for item in rows:
                i,s,t = item['id']
                key = (d,i,s,t)
                require(i%8==k and key not in entries and len(item['blocks'])==2,
                        'An original lane and address')
                values = []
                for idx,choice in enumerate(item['blocks']):
                    if choice is None:
                        require(idx==1,'Only old growth exclusion')
                        values.append(None)
                        continue
                    values.append([audit(r) for r in choice])
                    for r in choice:
                        for c in r:
                            if 'stats' not in c:
                                shared += int('shared' in c)
                                subset += int('subset' in c)
                                continue
                            v = c['stats']
                            err = max(v[a] for a in check.floor.job.comparison.prior.CHECKS)
                            require(err<=TOL and c['accept']==(v['lower_bound']<=TOL),'Certified decision')
                            peak = max(peak,err)
                            if not c['accept']:
                                least = min(least,v['lower_bound'])
                            m += 1
                if values[1] is not None:
                    require(not np.any(np.array(values[1])&~np.array(values[0])),
                            'Both log screens are subsets of physical screens')
                entries[key] = values
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as archive:
            ends,raw = archive['ends'],archive['values']
            require(len(ends)==m and (np.diff(np.r_[0,ends])>0).all() and ends[-1]==len(raw)
                    and np.isfinite(raw).all(),'Every LP certificate stored')
        calls += m
    require(len(entries)==13824 and calls+subset+shared==(13824+6343)*6,'Complete paired roster')
    return entries,hashes,dict(calls=calls,subset=subset,shared=shared,peak=peak,least=least,width=width)


def table(data):
    values = np.array(data,dtype=bool).reshape(-1,2,3)
    a,b = values[:,:,2].T
    both = int((a&b).sum())
    return dict(n=len(data),frozen=values[:,0].sum(axis=0).tolist(),upper=values[:,1].sum(axis=0).tolist(),
                common=both,lost=int(a.sum())-both,new=int(b.sum())-both)


def totals(windows,days):
    result = {}
    for name in MODES:
        rows = [windows[d][name] for d in days]
        a = {k:sum(v[k] for v in rows) for k in ('n','common','lost','new')}
        for k in ('frozen','upper'):
            a[k] = np.sum([v[k] for v in rows],axis=0).tolist()
            a[k+'_windows'] = np.sum([np.array(v[k])>0 for v in rows],axis=0).tolist()
        result[name] = a
    return result


def verify(r):
    check.prev.verify(read(check.prev.PUBLIC))
    w = r['windows']
    require(r['source']==old.canonical(fingerprints(FILES)) and r['id']==795 and
        tuple(w)==DAYS and len(bytes.fromhex(r['archive']))==32,'Same price paths')
    require(r['all']==totals(w,DAYS) and r['rising']==totals(w,read(old.cap.PUBLIC)['accumulation'])
        and [r['all'][m]['n'] for m in MODES]==[13824,6343],'Physical vs log roster')
    for group in w.values():
        for x in group.values():
            for name,share in (('frozen','lost'),('upper','new')):
                a,b,c = x[name]
                require(0<=c<=min(a,b)<=max(a,b)<=x['n'] and c==x['common']+x[share] and
                        a+b-c<=x['n']*2,'Both dates use the same quantities')
            require(x['common']+x['lost']+x['new']<=x['n'],'Repricing transition')
    for v in r['solver'].values():
        require(v['calls']+v['shared']+v['subset']==(13824+6343)*6 and
            v['peak']<=TOL<v['least'] and v['width']<=TOL,'Bound and LP checks')
    return [q['physical_logs']['upper_windows'] for q in (r['all'],r['rising'])]


def report(lab):
    folder = lab/check.FOLDER
    require(not folder.is_relative_to(ROOT) and folder.resolve()==folder,'Private comparison')
    sig = check.signature()
    a,fa,qa = gather(lab,'A',sig)
    b,fb,qb = gather(lab,'B',sig)
    require(a==b,'Independent LP decisions')
    flags = read(lab/'carry761'/'detailsA.json')
    require(old.canonical(flags)==read(old.cap.PUBLIC)['private_sha'],'Original physical exclusions')
    win,block = {},{}
    for d in DAYS:
        records = []
        for j,v in enumerate(flags[d]):
            i,k = divmod(j,64)
            s,t = divmod(k,8)
            y = a[d,i,s,t]
            require((v['code']>0)==(y[1] is not None),'Same prior address')
            records.append(y)
        block[d] = records
        win[d] = {m:table([p[h] for p in records if p[h] is not None]) for h,m in enumerate(MODES)}
    path = folder/'paired.json'
    old.store(path,dict(files={**fa,**fb},addresses=block))
    return dict(id=795,source=old.canonical(fingerprints(FILES)),archive=digest(path),
            solver=dict(A=qa,B=qb),windows=win,all=totals(win,DAYS),
            rising=totals(win,read(old.cap.PUBLIC)['accumulation']))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(not args.publish or args.lab is not None,'Local audit first')
    r = report(args.lab) if args.lab else read(PUBLIC)
    print(verify(r))
    if args.publish:
        old.store(PUBLIC,r)
