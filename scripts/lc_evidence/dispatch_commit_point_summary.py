"""#797. Opposite-edition checks for exactly the same nonlinear points."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from . import dispatch_commit_profiler as job
from .record import ROOT,read,digest,fingerprints,require


p = job.p
old = p.old
FILES = [*job.FILES,Path(__file__).resolve()]
PUBLIC = ROOT/'docs/validation'/p.REG.name
LABELS = ('controls','witness','anchored','sign','strict','funded','inside')
KEYS = ('tried',*LABELS,'unresolved')
G = job.T


def code():
    return old.canonical(fingerprints(FILES))


def collect(folder,que,signature,phase,e,lane):
    path = folder/phase/f'{e}{lane}.json'
    r = read(path)
    require(r['proof']==digest(path.with_suffix('.npz')) and r['phase']==phase and
            r['source']==signature and r['lane']==lane and r['edition']==e and r['id']==797,
            'Edition, address and solver version')
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as a:
        points = a['points']
    require(points.shape==(len(r['records']),2,34) and
            {k for k,v in que.items() if v==phase and int(k.split('_')[1])%8==lane}==set(r['records']),
            'Both trials for every enrolled observation')
    return {k:(v,x) for (k,v),x in zip(r['records'].items(),points,strict=True)},digest(path)


def flags(a):
    return dict(controls=bool(a.get('controls')),witness=a['witness'],anchored=a['anchored'],
                sign=bool(a['witness'] and a['market']['sign']),strict=a['strict'],funded=a['funded'],
                inside=bool(a['strict'] and a['market']['distance']<.01-1.e-9))


def both(own,other):
    x,y = flags(own),flags(other)
    return {k:x[k] and y[k] for k in LABELS}


def union(part):
    return {k:any(a[k] for a in part) for k in LABELS}


def replay(lab,lane):
    folder = lab/job.FOLDER
    target = folder/f'check{lane}.json'
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT) and not target.exists(),
            'New local audit path')
    key,signature = code(),job.signature()
    data,que = job.inputs(lab)
    gate = job.eligible(lab,que,signature)
    phases = ['pilot','remaining'] if min(gate.values()) else ['pilot']
    checks,links = {},{}
    for e,other in [('A','B'),('B','A')]:
        orig = {}
        for phase in phases:
            raw,h = collect(folder,que,signature,phase,e,lane)
            links[f'{phase}_{e}{lane}'] = h
            orig.update(raw)
        for d,i,entry,r,ab,mask in p.run.products(lab,other,lane):
            for s,t in np.argwhere(mask):
                k = f'{d}_{i}_{s}_{t}'
                if k not in orig:
                    continue
                c = p.make(entry,r,ab,i,int(s),int(t))
                saved,points = orig[k]
                resp = [job.assess(c,x) for x in points]
                own = saved['post']
                joint = [both(u,v) for u,v in zip(own,resp,strict=True)]
                out = union(joint)
                out.update(replay=resp,trial=joint,status=saved['stats']['status'],
                           local=union(list(map(flags,own))))
                checks.setdefault(k,{})[e] = out
        require(set(orig)==set(checks),'Opposite-edition validation')
    require(key==code(),'Stable ledger code')
    old.store(target,dict(source=key,files=links,records=checks,gate=gate))


def row(item):
    y = union(list(item.values()))
    return [1,*[int(y[k]) for k in LABELS],int(not y['witness'])]


def details(records,edition):
    items = [v[edition] for v in records.values()]
    status = Counter(str(v['status']) for v in items)
    return dict(status=dict(status),initial=sum(int(a['trial'][0]['witness']) for a in items),
                found=sum(int(a['witness']) for a in items),
                strict=sum(int(a['strict']) for a in items),
                own=sum(int(a['local']['witness']) for a in items),
                direct=sum(int(a['local']['strict']) for a in items),
                capped=sum(int(a['status']==9 and a['witness']) for a in items),
                rejected_success=sum(int(a['status']==0 and not a['witness']) for a in items),
                check=max((v.get('difference',0.) for a in items for v in a['replay']),default=0.))


def common(records):
    def count(name,loc):
        return sum(int(all((v['local'] if loc else v)[name] for v in a.values())) for a in records.values())
    return {k:dict(local=count(k,True),checked=count(k,False)) for k in ('strict','witness')}


def compute(lab):
    folder = lab/job.FOLDER
    require(not folder.is_relative_to(ROOT) and folder.resolve()==folder,'Private audit')
    key = code()
    data,que = job.inputs(lab)
    gate = job.eligible(lab,que,job.signature())
    records,files = {},{}
    for lane in range(8):
        f = folder/f'check{lane}.json'
        a = read(f)
        require(a['source']==key and a['gate']==gate and set(a['records']).isdisjoint(records),
                'Paired ledgers')
        for ref,h in a['files'].items():
            phase,name = ref.split('_')
            file = folder/phase/(name+'.json')
            require(digest(file)==h and read(file)['proof']==digest(file.with_suffix('.npz')),
                    'Preserved original points')
        files[f.name] = digest(f)
        records.update(a['records'])
    enroll = {k for k,v in que.items() if v=='pilot' or min(gate.values())}
    require(set(records)==enroll and all(set(x)==set('AB') for x in records.values()),
            'No address loss')
    wins = {d:np.sum([np.zeros(len(KEYS),int)]+[row(a) for k,a in records.items() if k.startswith(d)],
                     axis=0).tolist() for d in old.DAYS}
    subset = read(old.cap.PUBLIC)['accumulation']
    out = folder/'paired.json'
    old.store(out,dict(files=files,labels={k:union(list(v.values())) for k,v in records.items()}))
    return dict(id=797,source=key,archive=digest(out),pilot=gate,pilots=list(que.values()).count('pilot'),
        windows=wins,columns=list(KEYS),all=p.market.summary(wins,old.DAYS),
        rising=p.market.summary(wins,subset),overlap=common(records),
        solver={e:details(records,e) for e in 'AB'})


def verify(r):
    prior = read(p.market.PUBLIC)
    p.market.verify(prior)
    w = r['windows']
    require(r['source']==code() and r['id']==797 and len(bytes.fromhex(r['archive']))==32 and
            tuple(w)==old.DAYS and r['columns']==list(KEYS) and r['all']==p.market.summary(w,old.DAYS)
            and r['rising']==p.market.summary(w,read(old.cap.PUBLIC)['accumulation']),
            'All original date pairs, matching source')
    go = min(r['pilot'].values())>0
    require(all(0<=q<=r['pilots'] for q in r['pilot'].values()) and r['pilots']<=prior['parents'],
            'Pilot size')
    for d,v in w.items():
        n,k,b,c,s,t,u,a,h = v
        require(all(type(z)==int for z in v) and (n==prior['windows'][d][-1] if go else
                n<=prior['windows'][d][-1]) and n>=k>=b>=c>=u>=0 and b>=s>=t>=u and
                t>=a>=0 and b+h==n,'Nesting and unresolved remainder')
    v = r['all']['addresses']
    require(go or v[0]==r['pilots'],'Stop after pilot unless both pass')
    for e,runs in r['solver'].items():
        require(sum(runs['status'].values())==v[0] and runs['check']<=job.EPS and
                0<=runs['strict']<=runs['found']<=runs['own']<=v[0] and
                runs['strict']<=runs['direct']<=runs['own'] and
                runs['initial']<=runs['found'] and runs['capped']<=runs['found'] and
                runs['rejected_success']<=v[0]-runs['found'],'Independent candidate tests')
    for k,j in [('strict','strict'),('witness','found')]:
        x,y = [a[j] for a in r['solver'].values()]
        linked = r['overlap'][k]
        require(0<=linked['checked']<=min(x,y,linked['local']) and
                x+y-linked['checked']==v[KEYS.index(k)],'Unions after paired recheck')
    return r['all'],r['rising']


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--lane',type=int,choices=range(8))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.lane is not None:
        require(not args.publish and args.lab is not None,'Paired private replay only')
        replay(args.lab,args.lane)
    else:
        require(not args.publish or args.lab is not None,'Full audit before release')
        r = compute(args.lab) if args.lab else read(PUBLIC)
        print(verify(r))
        if args.publish:
            old.store(PUBLIC,r)
