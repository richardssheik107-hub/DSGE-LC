"""Post-return market diagnostics on all paths, including any that fail the audit."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

from . import paired_exit as pe,market_joint as mj
from .record import (VERIFY,check_hashes,digest,fingerprints,private_directory,
                     read,require,write_json)

lr=pe.lr
FILES=[*pe.FILES,*mj.FILES,lr.OUT,pe.OUT,mj.OUT,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_linked_market_20261223.json'
PLAN=dict(windows=[20,36],length=16,from_month=20,through=59,rolling=list(range(20,45)),
          shares=mj.SHARES,metrics=mj.METRICS,nodes=16*40,grid=16,
          statement='Keep all windows. Diagnostic only if any path fails anywhere.')


def replay(m,g,folder,module):
    report=read(module.OUT)
    check_hashes(report,module.FILES)
    require(report==read(folder/'audit.json') and report['nodes']==digest(folder/'nodes.jsonl.gz'),
            'Source')
    states=[]
    ledgers=[]
    with gzip.open(folder/'nodes.jsonl.gz','rt',encoding='utf8') as stream:
        for line in stream:
            a=json.loads(line)
            if a['tag']=='paths' and a['t']>=20:
                require((a['t']-20)*16+a['index']==len(states),'Calendar order')
                states.append(a['result']['x'])
                ledgers.append(a['result'])
    require(len(states)==PLAN['nodes'],'All paths, including failures')
    x=np.asarray(states)
    names=['q','spot','inv','forward','physical','due_next','c']
    rows=[]
    for k in range(0,len(x),32):
        z=g(x[k:k+32])
        rows.append(np.column_stack([z[name] for name in names]))
    data=np.vstack(rows)
    z={name:data[:,j] for j,name in enumerate(names)}
    reported=np.array([[r['current'][k] for k in names[:4]] for r in ledgers])
    old=m.p.inventory_survival*x[:,18]
    alt=z['q']+old-(np.array([r['current_gap'] for r in ledgers])+old)/m.share
    due=m.late*x[:,5]+(1.-m.late)*z['c']
    gap=max(abs(alt-z['physical']).max(),abs(data[:,:4]-reported).max(),
            abs(x[16:,19]-due[:-16]).max(),abs(x[16:,18]-z['inv'][:-16]).max(),
            abs(z['physical']-z['inv']-m.e*due/m.p.inventory_survival).max())
    require(gap<1.e-11 and (data>0.).all(),'Levels vs independent report and vintage identity')
    return {k:v.reshape(40,16).T.copy() for k,v in z.items()},float(gap)


def describe(z,starts,observed):
    w={k:np.vstack([a[:,t-20:t-20+16] for t in starts]) for k,a in z.items()}
    views={}
    for key,share in PLAN['shares'].items():
        a=mj.profiles(mj.model(w,share))
        b=a[:,6]
        views[key]=dict(median=np.median(a,axis=0).tolist(),partial=mj.describe(b),
                        inside=int(((b>=min(observed))&(b<=max(observed))).sum()))
    bound,vertex=mj.bound(mj.model(w,.5),*mj.surface(w,PLAN['grid']))
    return dict(n=len(bound),views=views,lower=float(bound.min()),vertex=float(vertex.min()),
                above=int((bound>max(observed)+mj.PLAN['separation']).sum()))


def run(base,root,out):
    private_directory(out)
    m,f=lr.cn.c.load(base/'夜间推进_20261223',mj.main.ROLES['reference'])
    g=lr.st.stationary(m,f,*lr.tr.extra(root/'远期A'))
    market=read(mj.OUT)['windows']['matched']['observed']
    rec=dict(sha256_lf=fingerprints(FILES),plan=PLAN,envelope=[min(market),max(market)],groups={})
    for module,label,key in [(lr,'连贯B','fresh'),(pe,'配对B','paired')]:
        require(read(module.OUT)['terminal']==digest(root/'远期A/fit.json'),'Stationary shift')
        z,gap=replay(m,g,root/label,module)
        archive=out/(key+'.npz')
        with archive.open('xb') as file:
            np.savez(file,**z)
        r=read(module.OUT)
        rec['groups'][key]=dict(levels=digest(archive),gap=gap,complete=r['complete'],
                 terminal_bad=sum(r['dated'][str(t)]['bad'] for t in range(20,60)),
                 fixed=describe(z,PLAN['windows'],market),rolling=describe(z,PLAN['rolling'],market))
    write_json(out/'audit.json',rec)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','root','out']:
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    run(a.base,a.root,a.out)
