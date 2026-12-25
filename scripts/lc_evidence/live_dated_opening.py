"""Exactly dated opening endowments. No interpolation of economic outcomes."""
import argparse
from pathlib import Path
import numpy as np

from . import live_opening_replay as evaluation
from .record import (ROOT,VERIFY,read,check_hashes,fingerprints,require,months,write_json,
                     private_directory,digest)

DOC = ROOT/'references/lc_evidence_live_dated_opening_20261225.json'
P = read(DOC)
report = evaluation.report
op = report.op
FILES = list(dict.fromkeys([*op.FILES,*report.FILES,*evaluation.old.FILES,
                             evaluation.old.OUT,DOC,Path(__file__).resolve()]))
INITIAL = months('2024-04','2025-05')
D = P['depth']


def calendar(study):
    a = op.empirical.monthly(study)[0]
    data = [r for r in a if INITIAL[0]<=r['month']<=INITIAL[-1]]
    panel = evaluation.old.data.panel(study)
    require([r['month'] for r in data]==INITIAL and len(data)==14 and
            [r['month'] for r in panel]==months('2024-05','2025-09'),'Actual observation clock')
    for r,b in zip(data[1:],panel[:13],strict=True):
        require(r['primary_t']==b['q'] and r['smelter_t']==b['U'] and
                r['label']==b['label'] and r['month']==b['month'],'Source alignment')
    y = np.array([[b[k] for k in ('material_622','composite')] for b in panel])
    windows = np.stack([y[k+1:k+4] for k in range(14)])
    require(windows.shape==(14,3,2),'Three innovations after the root')
    scores = evaluation.clock(panel,4)
    ratios = [r['smelter_t']/r['primary_t'] for r in data]
    require(ratios[0]==op.covers(study)['april_primary'],'First surveyed cover')
    return ratios,windows,scores,data,panel


def prepare(study,index,version):
    mode,term = P['cases'][index]
    home = study/'实据校核_20261225'
    t,old = op.build(study,version,mode,term,D)
    ref = read(home/('期初复验'+version)/f'{mode}_{term}_{D}.json')
    check_hashes(ref,report.FILES)
    require(ref['original']==t.origin and ref['anchor']==t.anchor and ref['depth']==D and
            ref['marks']==op.covers(study),'Depth-four inputs')
    channels = [(t.anchor,t.origin,old)]
    for i,r in enumerate(ref['trials']):
        if not r['accepted']:
            continue
        path = home/'期初B'/mode/term/'d4'/f'r{i:03}'
        require(r['independent'] and r['solution']==digest(path/'solution.npz') and
                r['source']==digest(path/'audit.json') and r['opening']>channels[-1][0],
                'Validated warm start')
        with np.load(path/'solution.npz',allow_pickle=False) as h:
            seed = [h[f'v{j}'] for j in range(D+1)]
        channels.append((r['opening'],r['solution'],seed))
    return t,channels


def seed(channels,target):
    return max((a for a in channels if a[0]<=target),key=lambda row:row[0])


def follow(start,target,replies):
    if not replies:
        return target if start!=target else None
    low,h = start,target-start
    for i,(tried,ok) in enumerate(replies):
        require((target if i==0 else min(low+h,target))==tried and low<target,'First exact, then halving')
        if ok:
            h,low = 2*(tried-low),tried
        else:
            h = .5*(tried-low)
            if h<P['minimum']:
                require((tried,ok)==replies[-1],'Unexpected retry')
                return None
    return min(low+h,target) if low<target else None


def advance(t,channels,folder,target,index,j):
    start,origin,v = seed(channels,target)
    witness = origin
    replies,hashes = [],[]
    final = folder/'audit.json'
    identity = dict(sha256_lf=fingerprints(FILES),index=index,month=j,parent=origin,
                    target=target,start=start,base=t.origin)
    if final.exists():
        r = read(final)
        require(all(r[k]==b for k,b in identity.items()),'Resume record')
        return
    for k in range(80):
        attempt = follow(start,target,replies)
        if attempt is None:
            break
        t.opening = attempt
        root = folder/f'r{k:03}'
        f = root/'audit.json'
        tag = 'dated' if attempt==target else 'intermediate'
        if f.exists():
            rec = read(f)
            check_hashes(rec,op.FILES)
            require(rec['opening']==attempt and rec['tag']==tag and rec['origin']==t.origin,
                    'Warm continuation')
            if rec['passed']:
                require(digest(root/'solution.npz')==rec['artifact'],'Resume controls')
                with np.load(root/'solution.npz',allow_pickle=False) as a:
                    u = [a[f'v{i}'] for i in range(D+1)]
        else:
            rec,u = op.attempt(t,root,D,v,tag)
        hashes.append(digest(f))
        replies.append((attempt,rec['passed']))
        if rec['passed']:
            v,witness = u,rec['artifact']
    else:
        raise ValueError('Bridge step budget')
    ok = bool(start==target or (replies and replies[-1]==(target,True)))
    write_json(final,dict(**identity,attempts=hashes,passed=ok,exact=witness if ok else None))
    print('Dated',index,j,ok,len(replies),flush=True)


def run(study,out,index):
    t,channels = prepare(study,index,'A')
    for j,target in enumerate(calendar(study)[0]):
        advance(t,channels,out/f'c{index}'/f'm{j:02}',target,index,j)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--index',type=int,nargs='+',choices=range(4),required=True)
    a = p.parse_args()
    require(not a.out.resolve().is_relative_to(ROOT),'Local archive only')
    for i in a.index:
        run(a.study,a.out,i)
