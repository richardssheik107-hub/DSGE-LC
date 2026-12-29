"""#796. Paired necessary conditions with endogenous successor prices."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_commit_valuation as run
from .record import ROOT,read,digest,fingerprints,require


old = run.old
FILES = [*run.FILES,Path(__file__).resolve()]
PUBLIC = ROOT/'docs/validation'/run.spec.REG.name
NAMES = run.core.NAMES
TOL = old.solver.TOL


def address(mask):
    return {f'{d}_{i}_{s}_{t}':(d,int(i),int(s),int(t))
            for d,w in mask.items() for i,s,t in np.argwhere(w)}


def stages(record):
    r = record['steps']
    require(len(r)==len(NAMES) and r[-1]['ok']==(record['exact'] is not None),'One outcome per gate')
    for j,g in enumerate(r):
        if j and not r[j-1]['ok']:
            require(g==dict(ok=False,subset=True),'No promotion after exclusion')
        elif 'carried' in g:
            require(j and g==dict(ok=True,carried=True),'Reuse physical point')
        else:
            a = g['stats']
            require(max(a[k] for k in run.spec.floor.job.comparison.prior.CHECKS)<=TOL and
                    g['ok']==(a['lower_bound']<=TOL),'LP certificates')
    return [bool(v['ok']) for v in r]


def gather(folder,e,key):
    count,skips,carried = 0,0,0
    peak,least,err,pass_raw = 0.,np.inf,0.,0
    decisions,files,links = {},{},{}
    for lane in range(8):
        f = folder/f'{e}{lane}.json'
        a = read(f)
        require(a['lane']==lane and a['id']==796 and a['source']==key and a['edition']==e and
                a['proof']==digest(f.with_suffix('.npz')),'Numbered proofs')
        files[f.stem] = digest(f)
        links.update(a['links'])
        n = 0
        for k,w in a['records'].items():
            require(k not in decisions and int(k.split('_')[1])%8==lane,'Original root index')
            flags = stages(w)
            decisions[k] = dict(flags=flags,interior=w['interior'])
            for item in w['steps']:
                if 'subset' in item:
                    skips += 1
                elif 'carried' in item:
                    carried += 1
                else:
                    stats = item['stats']
                    peak = max(peak,max(stats[j] for j in run.spec.floor.job.comparison.prior.CHECKS))
                    if not item['ok']:
                        least = min(least,stats['lower_bound'])
                    n += 1
            if w['exact'] is not None:
                err = max(err,w['exact']['difference'])
                pass_raw += int(w['exact']['excess']<=TOL)
        with np.load(f.with_suffix('.npz'),allow_pickle=False) as obj:
            x,y = obj['ends'],obj['values']
            require(n==len(x) and (np.diff(np.r_[0,x])>0).all() and x[-1]==len(y) and
                    np.isfinite(y).all(),'Dense set of proofs')
        count += n
    return decisions,files,links,dict(count=count,carried=carried,subset=skips,
                     peak=peak,least=least,replay=err,at_point=pass_raw)


def table(entries):
    return [len(entries),*[sum(v['flags'][k] for v in entries) for k in range(4)]]


def summary(windows,chosen):
    block = np.asarray([windows[d] for d in chosen])
    return dict(addresses=block.sum(axis=0).tolist(),windows=(block>0).sum(axis=0).tolist())


def verify(r):
    prior = read(run.spec.prior.PUBLIC)
    run.spec.prior.verify(prior)
    wins = r['windows']
    require(r['id']==796 and r['source']==old.canonical(fingerprints(FILES))
            and len(bytes.fromhex(r['archive']))==32 and tuple(wins)==old.DAYS and
            r['all']==summary(wins,old.DAYS) and r['rising']==summary(wins,read(old.cap.PUBLIC)['accumulation']),
            'Original 20 comparisons')
    for d,n in wins.items():
        require(n[0]==prior['windows'][d]['physical_logs']['upper'][2] and
                all(v>=w>=0 for v,w in zip(n,n[1:])),'Conditional signs and nesting')
    n = r['all']['addresses'][0]
    require(0<=r['interior']<=n and r['knots']==r['parents']*72*len(run.spec.KNOT)
            and r['inversion_peak']< -1.e-8 and r['slack']>=0.,'CES supports')
    for z in r['solver'].values():
        require(z['count']+z['carried']+z['subset']==n*4 and z['peak']<=TOL<z['least']
                and z['replay']<=TOL,'Signed constraints')
    return r['all'],r['rising']


def compute(lab):
    folder = lab/run.FOLDER
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT),'Data stays local')
    key = run.signature()
    entries = address(run.spec.target(lab))
    a,ah,ar,u = gather(folder,'A',key)
    b,bh,br,v = gather(folder,'B',key)
    require(set(entries)==set(a) and a==b and ar==br and
            set(ar)=={f'{d}_{i}' for d,i,_,_ in entries.values()},'Complete decisions, same underlying supports')
    quality = []
    for k,sign in ar.items():
        f = lab/run.spec.FOLDER/(k+'.json')
        item = read(f)
        require(digest(f)==sign and item['proof']==digest(f.with_suffix('.npz')),'Continuous price support')
        quality.append(item['quality'])
    out = folder/'paired.json'
    old.store(out,dict(files={**ah,**bh},planes=ar,decisions=a))
    w = {d:table([a[k] for k in entries if k.startswith(d)]) for d in old.DAYS}
    return dict(id=796,source=old.canonical(fingerprints(FILES)),archive=digest(out),
        parents=len(quality),knots=sum(z['nodes'] for z in quality),
        inversion_peak=max(z['peak'] for z in quality),slack=min(z['slack'] for z in quality),
        solver=dict(A=u,B=v),interior=sum(q['interior'] for q in a.values()),
        all=summary(w,old.DAYS),rising=summary(w,read(old.cap.PUBLIC)['accumulation']),windows=w)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(not args.publish or args.lab is not None,'Verify the private archives first')
    r = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(r))
    if args.publish:
        old.store(PUBLIC,r)
