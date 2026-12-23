"""Re-solve the opening tree, then independently audit a frozen transition and its exit."""
import argparse
import gzip
from pathlib import Path
import numpy as np

from . import continuation as cn,return_domain as rd
from .record import (VERIFY,check_hashes,digest,fingerprints,private_directory,
                     read,require,write_json)

rr,wp,ot=cn.rr,cn.wp,cn.ot
jc,dr,ea=rr.jc,rr.jr.dr,rr.ea
FILES=[*cn.FILES,rd.OUT,*rd.FILES,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_bridge_read_20261223.json'
PLAN=dict(paths=16,months=40,seed=202612232023,extra=512,tree=3,
          limit=ea.LIMIT,settlement=ea.CASH,join=20)


def load(root,src):
    meta=read(src/'plan.json')
    check_hashes(meta,cn.FILES)
    plan=meta['plan']
    log=read(src/'fit.json')
    key,i,scenario=[plan[k] for k in ('key','i','scenario')]
    require(plan['tail']==PLAN['join'],'Fixed G6 return')
    m,f,bank,x0,warm,_=cn.family(root,key,i,scenario)
    rules={}
    cols=cn.powers(plan['dims'])
    for t in range(3,plan['tail']):
        file=src/f'rule{t}.npz'
        require(log[str(t)]['rule']==digest(file),'Rule changed')
        with np.load(file,allow_pickle=False) as d:
            ids=d['ids']
            matrix=cn.sparse_matrix(m,f,ids) if len(ids) else None
            rules[t]=(cn.layer(bank,t),matrix,d['P'],cols,d['coef'])
    return m,f,x0,warm,rules,plan


def control(m,rule,x):
    errors=[]
    v=cn.apply(m,x,rule,errors)
    z=wp.operating(m,x,v)
    z['settlement_error']=errors[0]
    return z


def opening(root,m,x0,warm,rule,plan):
    key=plan['key']
    source=root/'高库存持续降载_20261223'/'高库存求解B'/key/'centred.npz'
    require(digest(source)==cn.read(rr.OUT)['jobs'][key]['parent'],'Preconditioner')
    with np.load(source,allow_pickle=False) as d:
        graph=[d['i'+str(plan['i'])+'_t24_'+k] for k in ('state','control','slope')]
    require(np.max(abs(graph[0][:1]-x0))<1.e-14,'Opening')
    stages=jc.case(plan['scenario'],3)
    def tail(y,levels):
        return control(m,rule,y.reshape(-1,m.ns))
    layers=np.split(warm,[1,9])
    trace=[]
    for j in range(31):
        states,errors,norm=ot.evaluate(m,tail,x0,stages,layers)
        trace.append(norm)
        require(np.isfinite(norm['scaled']).all(),'Solver')
        if (max(norm['raw'])<1.e-11 and max(norm['scaled'])<3.e-9) or j==30:
            break
        if j in (0,2,6,12):
            gains=jc.factors(m,graph,stages,states,layers,tail)
        layers=jc.update(m,stages,layers,states,errors,gains)
    return layers,trace


def stats(rows):
    scores=[rd.score(r) for r in rows]
    failed=[j for j,s in enumerate(scores) if not s['ok']]
    critical=max((abs(v),k) for r in rows for k,v in r['raw'].items())
    return dict(n=len(rows),bad=len(failed),worst=critical[1],
                slack=float(min(s['floor'] for s in scores)),
                **{k:float(max(s[k] for s in scores)) for k in ('cash','peak','bonds','stock','futures')})


def tree(m,x,mat,plan,rules,stream):
    stages=jc.case(plan['scenario'],3)
    results={}
    for t in range(4):
        if t==3:
            x3=x
        if t<3:
            z=ot.operating(m,x,mat[t][ea.groups(t)],*stages[t])
        else:
            z=control(m,rules[t],x)
        y=m.successors(x,z)
        rows=[]
        for first in range(0,len(x),64):
            b=slice(first,first+64)
            now={k:v[b] for k,v in z.items()}
            u=y[b].reshape(-1,m.ns)
            if t<2:
                q=ea.groups(t+1)[16*first:16*(first+64)]
                g=ot.operating(m,u,mat[t+1][q],*stages[t+1])
                cap=stages[t+1][1]
            else:
                g=control(m,rules[t+1],u)
                cap=None
            today=dr.detail(m,x[b],now,stages[t][1] if t<3 else None)
            rows.extend(ea.fa.branches(m,x[b],now,y[b],g,today,dr.detail(m,u,g,cap)))
        rr.hr.emit(stream,'tree',t,range(len(rows)),x,rows)
        results[str(t)]=stats(rows)
        x=y.reshape(-1,m.ns)
    return x3,x,results


def probe(m,rules,t,x):
    z=control(m,rules[t],x)
    y=m.successors(x,z)
    u=y.reshape(-1,m.ns)
    g=control(m,rules[t+1],u)
    rows=list(ea.fa.branches(m,x,z,y,g,dr.detail(m,x,z,None),dr.detail(m,u,g,None)))
    return rows,y


def validate_paths(m,f,rules,x3,x4,stream):
    N,H=PLAN['paths'],PLAN['months']
    rng=np.random.default_rng(PLAN['seed'])
    tape=rng.integers(16,size=(N,H))
    ids=np.sort(rng.choice(len(x4),PLAN['extra'],replace=False))
    rows=[]
    for k in range(0,len(ids),64):
        rows.extend(probe(m,rules,4,x4[ids[k:k+64]])[0])
    rr.hr.emit(stream,'four',4,ids.tolist(),x4,rows)
    extra=stats(rows)
    x=x3[tape[:,:3]@np.array([256,16,1])]
    audit={}
    failed=np.zeros((N,H),bool)
    for t in range(3,H):
        if t+1<PLAN['join']:
            rows,y=probe(m,rules,t,x)
        elif t+1==PLAN['join']:
            rows,y=rd.audit(m,f,x,control(m,rules[t],x))
        else:
            rows,y=rd.audit(m,f,x)
        audit[str(t)]=stats(rows)
        failed[:,t]=[not rd.score(r)['ok'] for r in rows]
        rr.hr.emit(stream,'paths',t,range(N),x,rows)
        x=y[np.arange(N),tape[:,t]]
    first=[int(a.argmax()) if a.any() else None for a in failed]
    return dict(dated=audit,first=first,extra=extra,tape=tape.tolist(),
                full=int((~failed[:,3:].any(1)).sum()),exit=int((~failed[:,19:].any(1)).sum()))


def run(root,src,out):
    private_directory(out)
    m,f,x,warm,rules,plan=load(root,src)
    ea.fa.check_model(m)
    mat,trace=opening(root,m,x,warm,rules[3],plan)
    with (out/'opening.npz').open('xb') as stream:
        np.savez(stream,layers=np.vstack(mat))
    # Do not adapt coefficients or the tree after this point.
    with np.load(out/'opening.npz',allow_pickle=False) as d:
        mat=np.split(d['layers'],[1,9])
    print('opening',trace[-1],flush=True)
    archive=out/'nodes.jsonl.gz'
    with gzip.open(archive,'xt',encoding='utf8',compresslevel=1) as stream:
        x3,x4,edges=tree(m,x,mat,plan,rules,stream)
        print('t3',edges['3'],flush=True)
        paths=validate_paths(m,f,rules,x3,x4,stream)
    fit=read(src/'fit.json')
    frozen=read(root/'夜间推进_20261223'/'原料投影政策'/rr.hs.PLAN['roles'][plan['key'].rsplit('_',1)[0]]/'metadata.json')
    rec=dict(plan=PLAN,sha256_lf=fingerprints(FILES),training=plan,
             design=digest(src/'plan.json'),fit=digest(src/'fit.json'),
             G6=frozen['policy'],correction=frozen['correction'],
             D=read(rr.OUT)['jobs'][plan['key']]['policy'],
             opening=digest(out/'opening.npz'),nodes=digest(archive),iterations=len(trace),
             solver=trace[-1],approx=fit['boundary'],training_peak=max(fit[str(t)]['trace'][-1]
             for t in range(3,PLAN['join'])),tree=edges,paths=paths)
    write_json(out/'audit.json',rec)
    print('paths',paths['full'],paths['exit'],paths['first'],flush=True)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['training']['tail']==PLAN['join'],'Specification')
    parent=read(rr.OUT)['jobs'][v['training']['key']]
    g=read(rd.OUT)['jobs'][v['training']['key']]
    require(v['D']==parent['policy']==g['D'] and v['G6']==g['G6'] and
            v['correction']==g['correction'],'Policy lineage')
    for name in ('design','fit','opening','nodes'):
        require(len(bytes.fromhex(v[name]))==32,'Digest')
    paths=v['paths']
    N,H=PLAN['paths'],PLAN['months']
    require(paths['tape']==np.random.default_rng(PLAN['seed']).integers(16,size=(N,H)).tolist()
            and list(paths['dated'])==[str(i) for i in range(3,H)],'Same draws')
    for a,n in ([(v['tree'][str(t)],16**t) for t in range(4)]+[(paths['extra'],PLAN['extra'])]
                +[(a,N) for a in paths['dated'].values()]):
        require(a['n']==n and 0<=a['bad']<=n and
                (a['bad']==0)==ea.accepted(a['peak'],a['slack'],a['cash']) and
                max(a['stock'],a['bonds'],a['futures'])<=a['peak'],'Equation check')
    require(len(paths['first'])==N and paths['first'].count(None)==paths['full'] and
            0<=paths['full']<=paths['exit']<=N,'Path counts')
    for t,a in paths['dated'].items():
        require(paths['first'].count(int(t))<=a['bad'],'First failures')
    require((paths['exit']==N)==all(paths['dated'][str(t)]['bad']==0 for t in range(19,H)),'Exit')
    return v


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['train','audit'])
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--src',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--design',choices=['A','B'],default='A')
    a=p.parse_args()
    if a.command=='train':
        if a.design=='A':
            cn.train(a.base,a.out)
        else:
            cn.train(a.base,a.out,start=25,n=3008,dims=(20,17,13,8,5),endterms=12288)
    else:
        run(a.base,a.src,a.out)
        validate(read(a.out/'audit.json'))
