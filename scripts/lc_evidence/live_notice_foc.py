"""#434. Is a reported output intention an admissible prior internal schedule?"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import live_joint_news_report as joint
from .record import (ROOT, VERIFY, require, read, rows, digest, check_hashes, fingerprints,
                     private_directory, finish, write_json)

a = joint.a
src = a.src
same = a.same
DOC = ROOT/'references/lc_evidence_live_notice_foc_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*joint.FILES,a.OUT,DOC,Path(__file__).resolve()]
TOL = src.base.op.T['raw']


def distance(plan,q,w,scale,tol):
    require(len(q)==len(w)==16 and scale>0. and plan>0. and np.min(q)>0.
            and np.min(w)>0.,'Strictly positive weights')
    r = float(np.mean(w*(plan-q)))
    fair = float(w@q/w.sum())
    diff = float((plan-fair)/scale)
    plain = float((plan-q.mean())/scale)
    discount = float((q.mean()-fair)/scale)
    same(r,w.mean()*scale*diff)
    same(diff,plain+discount)
    lower = max(float(q.min()-plan),0.)/scale
    upper = max(float(plan-q.max()),0.)/scale
    outside = max(lower,upper)
    same(outside,abs(float(plan-np.clip(plan,q.min(),q.max())))/scale)
    require(outside<=(abs(diff)+1.e-12),'Weighted mean inside range')
    signed = w*(plan-q)
    minraw = float(max(0.,signed.min(),-signed.max()))
    same(minraw,float(abs(np.clip(0.,signed.min(),signed.max()))))
    require(minraw<=abs(r)+1e-12,'Even arbitrary weights')
    return dict(raw=r,minraw=minraw,discount=discount,gap=diff,plain=plain,fair=fair/scale,
                n=plan/scale,above=int(upper>tol/scale),below=int(lower>tol/scale),
                outside=outside)


def evaluate(t,base,states,controls):
    x = t.center[None]
    m = t.m
    positive = base[0].copy()
    original = t.allocation(x,positive)
    n = states[0,17]
    same(states[:,17],n)
    positive[0,16] += np.log(n/original['planned'][0])
    z = t.allocation(x,positive)
    same(z['planned'],n)
    for key in original:
        if key!='planned':
            same(z[key],original[key])
    before = m.successors(x,original)[0]
    implied = m.successors(x,z)[0]
    same(np.delete(implied,17,axis=1),np.delete(before,17,axis=1))
    same(np.delete(implied,6,axis=1),np.delete(states,6,axis=1))
    full = t.allocation(states,np.repeat(controls,2,axis=0))
    # Collateral tags are explicit in the transition but have identical physical controls.
    for k in ['consumption','q','planned','spot','physical','forward','inv']:
        same(full[k][::2],full[k][1::2])
    w = m.p.beta*(z['consumption'][0,1]/full['consumption'][:,1])**m.p.gamma[1]
    result = distance(n,full['q'],w,z['q'][0],TOL)
    folded = {k:v[1::2] for k,v in full.items()}
    for scaled in [False,True]:
        source = m.conditions(x,z,{k:v[None] for k,v in full.items()},scaled,m.prob).reshape(1,26)
        got = t.equations(x,z,folded,scaled)[0,18]
        same(source[0,18],got)
        same(result['raw']/(m.qref if scaled else 1.),got)
        if scaled:
            result['scaled'] = float(got)
    result['passed'] = int(max(abs(result[k]) for k in ['raw','scaled'])<=TOL)
    result['raw_impossible'] = int(result['minraw']>TOL)
    result['reset'] = int(np.max(abs(states[:,6]-implied[:,6]))>TOL)
    return result


def root(study,k,version):
    t,b,*_ = src.build(study,k,version)
    x,reference = a.children(t,b)
    initial = evaluate(t,b,x,b[1])
    require(initial['passed'] and not initial['reset'],'Feasible original schedule')
    folder = study/'实据校核_20261225'/'联合约束A'/f'c{k}'
    controls = []
    hashes = []
    for j in range(8):
        t.s = t.center.copy()
        u,r = src.step(t,b,b,j,folder,k,str(j),t.origin,False)
        same(t.s,x[2*j+1])
        require(u is not None,'All untouched siblings required')
        hashes.extend(q['audit'] for q in r)
        controls.append(u[0][0])
    t.s = t.center.copy()
    again = evaluate(t,b,x,np.stack(controls))
    return t,b,x,reference,dict(origin=t.origin,original=initial,replanned=again,
             controls=hashlib.sha256(''.join(hashes).encode()).hexdigest())

def load_month(folder,t,b,x,ref,key,arm,i,g,signal,attempts,results,log):
    new = np.stack([a.shifted(t.m,y,g,signal) for y in x])
    choices = []
    for j in range(8):
        t.s = new[2*j+1].copy()
        steps = int(attempts[j]['attempts'])
        require(steps in (1,2),'At most two seeds')
        for n,seed in enumerate(['subtree','anchor'][:steps]):
            path = folder/f'm{i:02}'/f'b{j}'/seed
            meta = dict(index=key,arm=arm,month=i,branch=j,seed=seed,policy=t.artifact,
                        anchor=t.origin,sha256_lf=fingerprints(a.FILES),signal=signal,capital=g)
            r,u = src.recover(t,path,meta,False)
            log.append(digest(path/'audit.json'))
            if n+1==steps:
                if attempts[j]['accepted']=='1':
                    require(u is not None,'Saved complete tree')
                    y = a.h.values(ref,a.h.physical(t,u),0.)[:4]
                    same(y,results[j])
                    choices.append(u[0][0])
                else:
                    require(not np.isfinite(results[j]).any(),'Rejected')
    t.s = t.center.copy()
    if len(choices)!=8:
        return None
    return evaluate(t,b,new,np.stack(choices))


def panel(cases,mask):
    panel = [r for r,m in zip(cases,mask,strict=True) if m]
    result = {'dates':len(panel),'failed':sum(r is None for r in panel)}
    if result['failed']:
        return result
    for k in ['passed','above','below','raw_impossible','reset']:
        result[k] = sum(r[k] for r in panel)
    if len(panel)>3:
        for k in ['raw','minraw','discount','gap','plain','outside','plan_shift','response']:
            z = np.array([r[k] for r in panel])
            result[k] = float(np.linalg.norm(z)/np.sqrt(len(panel)))
    return result


def run(study,version):
    info = joint.validate(read(a.OUT))
    plan,_,windows,_,rolling,_ = a.h.inputs(study,version)
    live = study/'实据校核_20261225'
    directory = live/('排产需求复核'+version)
    items,table = [],[]
    for key in P['cases']:
        t,b,x,ref,setup = root(study,key,version)
        base = setup['replanned']
        setups = {}
        for arm in P['arms']:
            folder = live/'排产需求A'/(arm+str(key))
            y,record = joint.load_panel(directory,key,arm,plan,rolling)
            aux = next(c for c in info['cases'] if c['index']==key and c['arm']==arm)
            require(record['origin']==t.origin and record['stats']==aux['stats'],'Same study')
            attempts = rows(directory/(arm+str(key))/'siblings.csv',record['local_sha256']['siblings.csv'])
            cases,log = [],[]
            for i,m in enumerate(joint.DATES):
                g,signal,_ = a.h.assign(arm,plan[i],0.,rolling[i])
                data = load_month(folder,t,b,x,ref,key,arm,i,g,signal,attempts[8*i:8*i+8],y[i],log)
                if data is not None:
                    data.update(plan_shift=data['n']-base['n'],response=data['fair']-base['fair'])
                    same(data['gap']-base['gap'],data['plan_shift']-data['response'])
                    same(data['n'],np.exp(signal))
                cases.append(data)
            require(len(log)==record['stats']['tries'] and
                    hashlib.sha256(''.join(sorted(log)).encode()).hexdigest()==record['stats']['digest'],
                    'Reconcile all original witnesses')
            keys = ['raw','scaled','passed','gap','plain','discount','n','fair','reset','above',
                    'below','outside','minraw','raw_impossible','plan_shift','response']
            for m,data in zip(joint.DATES,cases,strict=True):
                table.append(dict(index=key,arm=arm,month=m,complete=int(data is not None),
                                  **{k:None if data is None else data[k] for k in keys}))
            setups[arm] = {k:panel(cases,windows[k]) for k in P['windows']}
            print('Schedule',key,arm,len(log),flush=True)
        items.append(dict(index=key,setup=setup,panels=setups))
    return dict(sha256_lf=fingerprints(FILES),cases=items,tolerance=TOL),table


def validate(data):
    check_hashes(data,FILES)
    matched = joint.validate(read(a.OUT))
    require(data['tolerance']==TOL==1.e-8 and [r['index'] for r in data['cases']]==P['cases'],
            'The original raw tolerance')
    for c in data['cases']:
        require(c['setup']['original']['passed']==1 and list(c['panels'])==P['arms'],'Original row')
        for baseline in ['original','replanned']:
            r = c['setup'][baseline]
            same(r['gap'],r['discount']+r['plain'])
            same(r['gap'],r['n']-r['fair'])
            require(r['minraw']<=abs(r['raw'])+1.e-12,'Arbitrary-weight lower bound')
        for arm,panels in c['panels'].items():
            reference = next(q for q in matched['cases'] if q['index']==c['index'] and q['arm']==arm)
            require(list(panels)==P['windows'],'Preserve dates')
            for tag,n in zip(P['windows'],[22,13,9,15,3],strict=True):
                r = panels[tag]
                require(n==r['dates'] and 0<=r['failed']<=n,'Calendar')
                if tag!='before_month':
                    require(r['failed']==reference['panels'][tag]['failure'],'No omissions')
                if r['failed']:
                    require(len(r)==2,'No scores on incomplete sample')
                    continue
                require(0<=r['above']+r['below']<=n and 0<=r['passed']+r['raw_impossible']<=n
                        and 0<=r['reset']<=n and (arm=='capital_plan' or r['reset']==0),'Counts')
                if n>3:
                    require(r['minraw']<=r['raw']+1.e-12 and
                            r['outside']<=r['gap']+1.e-12,'Bounds')
                else:
                    require(len(r)==7,'Counts only')
    return data


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Private diagnostics')
    result,table = run(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,{'conditions.csv':table})
    if args.public:
        write_json(OUT,result)
