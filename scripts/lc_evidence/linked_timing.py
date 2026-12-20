"""Timing of the shared signal and the revisions drawn up before production.

Separate an impulse's contribution at age one from the finite-window demeaning
term. Keep the signal identity and the response's date distinct.
"""
import argparse
from pathlib import Path
import numpy as np

from . import linked_review as lr
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

FILES = [*lr.FILES,lr.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_linked_timing_20261220.json'
PLAN = dict(groups=lr.PLAN['groups'][1:],dates=[37,64],timing=['now','lag'],
            order=['prior','revision','execution'],signals=['first','second','investment'],
            keys=['P','K','now_Q','lag_Q','auto'],epsilon=1.e-9,
            note='Ages are based on the quantity decision. Assign the mean subtraction '
                 'to a separate term. Cross-signal comparisons at zero lag depend on information.')


def parts(x,idx):
    p,l,q,k = x[:4]
    center = q-q.mean(0)
    ages = np.arange(37,64)[:,None]-np.arange(64)
    bands = [ages==0,ages==1,ages==2,ages>=3]
    table = {}
    for label,a in zip(PLAN['timing'],[p,l],strict=True):
        d = np.linalg.norm(a-a.mean(0))*np.linalg.norm(center)
        t = a*q/d
        v = (a-a.mean(0))*center/d
        shift = -np.sum(a.mean(0)*q.mean(0),axis=0)*len(a)/d
        chunks = np.array([t[mask].sum(0) for mask in bands])
        require(abs(v.sum((0,1))-chunks.sum(0)-shift).max()<1.e-11,'Ages')
        total = float(v.sum())
        table[label] = dict(total=total,shared=float(v[:,:,idx].sum()),
            age0=float(chunks[0,idx]),age1=float(chunks[1,idx]),age2=float(chunks[2,idx]),
            later=float(chunks[3,idx]),demean=float(shift[idx]))
    close(table['lag']['age0'],0.,1.e-13)
    return table


def row(r,path,sha,source,ref):
    require(digest(path)==sha and r['minimum']>0,'Archive')
    pulse = np.load(path,allow_pickle=False)
    x,u = lr.p.replay(pulse,r['case'],PLAN['dates'])
    res = parts(x,source)
    data = {}
    for tag,v in res.items():
        for k,z in v.items():
            data[tag+'_'+k] = z
        close(v['total'],float(ref[tag+'_Q']),1.e-11)
        data[tag+'_prior'] = u[tag+'_prior']
        data[tag+'_revision'] = u[tag+'_updated']-u[tag+'_prior']
        data[tag+'_execution'] = u[tag+'_miss']
        close(sum(data[tag+'_'+k] for k in PLAN['order']),v['total'],1.e-10)
    # Levels are log derivatives. q1_change is the movement after the initial response.
    for h in [0,1,2,3]:
        for k,label in [(0,'p'),(1,'q'),(4,'plan'),(2,'commit')]:
            data[label+str(h)] = float(pulse[h,k,source])
    data['q1_change'] = data['q1']-data['q0']
    data['planned_change'] = data['plan0']-data['q0']
    close(data['planned_change'],data['q1_change'],1.e-10)
    return data


def summary(table):
    return {k:dict(mean=float(np.mean(v)),low=float(min(v)),high=float(max(v)),
                   above=int(sum(x>PLAN['epsilon'] for x in v)))
            for k in table[0] for v in [[r[k] for r in table]]}


def zero_cases(panel):
    out = {}
    for t,label in enumerate(['fixed','first_only','all_real']):
        ids = list(range(t,144,3))
        pair = np.array([[abs(float(panel['0_0',j][k])-float(panel['1_0',j][k]))
                          for k in PLAN['keys']] for j in ids])
        out[label] = dict(n=len(ids),peak=float(pair.max()),different=int(sum(
                         pair.max(1)>PLAN['epsilon'])),maxima=pair.max(0).tolist())
        if t!=1:
            require(pair.max()<1.e-9,'Rotation invariance')
    return out


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['groups'])==PLAN['groups'],'Version')
    for a in v['groups'].values():
        for tag in PLAN['timing']:
            def mean(k):
                return a[tag+'_'+k]['mean']
            close(mean('total'),sum(mean(k) for k in PLAN['order']),1.e-10)
            close(mean('shared'),sum(mean(k) for k in ('age0','age1','age2','later','demean')),1.e-10)
        for z in a.values():
            require(0<=z['above']<=144 and z['low']-1.e-12<=z['mean']<=z['high']+1.e-12,'Range')
        close(a['planned_change']['mean'],a['q1_change']['mean'],1.e-10)
        close(a['lag_age0']['low'],0.,1.e-12)
        close(a['lag_age0']['high'],0.,1.e-12)
    for k,z in v['zero'].items():
        require(0<=z['different']<=z['n']==48 and
                (k=='first_only' or not z['different']),'Rotation')
    return v


def run(e,out):
    private_directory(out)
    old = lr.validate(read(lr.OUT))
    require(old['source']==digest(e/'联动消息/audit.json'),'Source')
    values = rows(e/'联动对照/linked.csv',old['local_sha256']['linked.csv'])
    lookup = {(r['group'],int(r['reference'])):r for r in values}
    require(len(values)==len(lookup)==1008,'Archive')
    groups,data = {},[]
    for tag,entries in lr.archive(e):
        if tag=='independent':
            continue
        table = []
        for i,r,path,sha in entries:
            require(r['case']['known']==[[],[0],[0,1,2]][i%3],'Information')
            rec = row(r,path,sha,int(tag[0]),lookup[tag,i])
            table.append(rec)
            data.append(dict(group=tag,id=i,**rec))
        require(len(table)==144,'Complete')
        groups[tag] = summary(table)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),groups=groups,zero=zero_cases(lookup))
    return finish(out,validate(v),{'timing.csv':data})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    result=run(args.e,args.out)
    if args.publish:
        write_json(OUT,result)
