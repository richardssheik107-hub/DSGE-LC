"""Reconstruct paired impulses and simulation error from complete policy blocks."""
import argparse
from pathlib import Path

import numpy as np

from . import transmission_paths as tp
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,
                     require,write_json)

OUT = VERIFY/'lc_evidence_transmission_20261223.json'
FILES = [*tp.FILES,Path(__file__).resolve()]
PLAN = dict(paths=tp.PLAN,units='Half conditional level difference, positive sign minus unconditional.',
            anchors=[0,1,2,3,6,12,18,24,36],names=['demand','input','project','margin'],
            comparisons=[['equal','buffer'],['buffer','common'],['active_buffer','buffer'],
                         ['active_common','common'],['early_update','front'],['energy_update','energy'],
                         ['energy','front'],['energy_update','early_update'],
                         ['rigid','equal'],['flexible','equal']],
            error='Standard error over independent blocks of stratified future signs. '
            'Exact for h=0,1. No parameter or empirical confidence statements.')
J = {k:i for i,k in enumerate(tp.FIELDS)}
H,L = tp.PLAN['h'],len(tp.FIELDS)
REP = tp.PLAN['blocks']
POINTS = 16+256+REP*256*(H-1)


def extract(out,rec,k):
    f = out/(k+'.npz')
    require(digest(f)==rec['files'][k],'Changed history')
    with np.load(f,allow_pickle=False) as z:
        return dict(z)


def moments(series,signs):
    # Series axes are date, future history, impact sign, variable.
    require(series.shape[2:]==(16,L) and np.array_equal(signs.T@signs,16*np.eye(4)) and
            np.array_equal(signs.sum(0),np.zeros(4)),'Sign set')
    return np.einsum('tfij,ik->tkj',series,signs)/(16*series.shape[1])


def verify(m,obs,x0,x1,states,signs,draw):
    # obs h=0...36, rows ordered by first future sign then initial sign.
    x = np.concatenate([np.tile(x0,(16,1))[None],x1[None],states])
    require(x.shape==(H+1,256,m.ns) and obs.shape==(H+1,256,L),'Path dimensions')
    require(np.isfinite(obs).all() and np.isfinite(x).all(),'Path values')
    idx = np.vstack([np.tile(np.arange(16),16),np.repeat(draw.T,16,axis=1)])
    news = signs[idx]*m.risk_scale
    spec = np.array(m.p.shock_persistence)
    err = [np.max(abs(np.diff(x[:, :,1:4],axis=0)-
                      ((spec[1:]-1.)*x[:-1,:,1:4]+news[1:,:,1:4]))),
           np.max(abs(news[:,:,0]-obs[:,:,J['announcement']])),
           np.max(abs(x[:,:,0]-obs[:,:,J['effective']])),
           np.max(abs(x[0,:,1:4]-news[0,:,1:4]))]
    pred = np.zeros((H+1,256))
    pred[1:] = spec[0]*x[:-1,:,0]+getattr(m,'later',0.)*news[:-1,:,0]
    err.append(abs(pred+getattr(m,'now',1.)*news[:,:,0]-x[:,:,0]).max())
    if hasattr(m,'now'):
        err.append(abs(pred-x[:,:,21]).max())
    a = {k:obs[:,:,i] for k,i in J.items()}
    for col,key in [(4,'q'),(5,'c'),(8,'j'),(17,'planned'),(18,'inv'),(19,'due_next'),(20,'a_sc')]:
        err.append(abs(x[1:,:,col]-a[key][:-1]).max())
    if m.ns==23:
        for col,key in [(21,'a_mica'),(22,'a_salt')]:
            err.append(abs(x[1:,:,col]-a[key][:-1]).max())
    err.extend([abs(a['forecast']-a['forward']-a['premium']).max(),
                abs(a['forward']-a['spot']-a['basis']).max(),
                abs(a['material']-m.p.m_bar*np.exp(x[:,:,1])).max(),
                abs(a['q']-a['q_mica']-a['q_salt']-a['q_sc']).max(),
                abs(a['q']-a['toll']-a['committed_own']-a['unassigned']).max(),
                abs(a['physical']-a['client']-a['earmarked']-a['inv']).max(),
                abs(a['physical_delivery']-a['ds']-a['due']).max(),
                abs(a['due'][1:]-a['due_next'][:-1]).max(),
                abs(a['q']+m.loss*x[:,:,18]+m.e*x[:,:,19]-a['physical_delivery']-
                    a['physical']).max()])
    require(max(err)<1.e-11,'History mismatch')
    return float(max(err))


def audit_block(m,folder,v,initial,tape,i):
    record = extract(folder,v,'block'+str(i))
    er = record['errors']
    checks = [float(er[:,:,0].max()),float(er[:,:,1].max()),float(er[:,:,2].min())]
    require(er.shape==(H-1,256,3) and checks==v['profiles'][i],'Block errors')
    series = np.concatenate([np.tile(initial['a'],(16,1))[None],initial['b'][None],record['data']])
    signs = np.array(v['signs'])
    check = verify(m,series,initial['x0'],initial['x1'],record['states'],signs,tape[i])
    rep = moments(series.reshape(H+1,16,16,L),signs)
    return rep,checks,check


def model(label):
    kind,key = tp.CASES[label]
    if kind=='p':
        return tp.pa.pd.Plants(key)
    if kind=='q':
        return tp.qa.qp.Queued(tp.qa.qp.CASES[key])
    if kind=='r':
        return tp.qr.isolated().Queued(tp.qr.CASES[key])
    return tp.mr.mr.Margins(tp.mr.mr.design(key))


def combine(x):
    require(x.shape==(REP,H+1,4,L),'Incomplete impulse')
    close(float(abs(x[:,:2]-x[0,:2]).max()),0.,1.e-13)
    mu = x.mean(axis=0)
    se = x.std(axis=0,ddof=1)/np.sqrt(REP)
    se[:2] = 0.
    return mu,se


def collect(root,label):
    folder = root/'共同冲击'/label
    path = folder/'audit.json'
    v = read(path)
    check_hashes(v,tp.FILES)
    require(v['plan']==tp.PLAN and v['name']==label and v['complete'] and not v['failures'] and
            len(v['profiles'])==REP and v['direct']<=tp.PLAN['limit'],'Incomplete experiment')
    kind,name = tp.CASES[label]
    policy,src = [root/p/name for p in tp.FOLDERS[kind]]
    require(digest(policy/'order6.npz')==v['policy'] and digest(src/'audit.json')==v['source'] and
            read(src/'audit.json')['accepted'],'Provenance')
    m = model(label)
    require(np.array_equal(m.eps,v['signs']),'Branches')
    tape = extract(folder,v,'draws')['tape']
    require(np.array_equal(tape,tp.tapes()),'Tape')
    a = extract(folder,v,'initial')
    raw = np.vstack([a['err0'],a['err1']])
    require(raw.shape==(272,3),'Impact')
    checks = [[float(raw[:,0].max()),float(raw[:,1].max()),float(raw[:,2].min())]]
    stream = []
    peak = 0.
    for i in range(REP):
        rep,bounds,gap = audit_block(m,folder,v,a,tape,i)
        checks.append(bounds)
        stream.append(rep)
        peak = max(peak,gap)
    a = np.stack(stream)
    mu,se = combine(a)
    # The fourth sign is absent from choices on the slack branch, despite being drawn and checked.
    close(float(abs(a[:,:,3]).max()),0.,1.e-11)
    table = np.array(checks)
    return dict(archive=digest(path),policy=v['policy'],points=POINTS,history_error=peak,
                maximum=float(table[:,0].max()),settlement=float(table[:,1].max()),
                minimum=float(table[:,2].min()),direct=v['direct']),a


def summary(a):
    mu,se = combine(a)
    moments = {}
    for i,k in enumerate(PLAN['names'][:2]):
        moments[k] = dict(level=mu[PLAN['anchors'],i].tolist(),mcse=se[PLAN['anchors'],i].tolist(),
                          peak=np.argmax(abs(mu[:,i]),axis=0).tolist(),
                          prefix_change=np.max(abs(a[:REP//2,:,i].mean(0)-mu[:,i]),axis=0).tolist())
    return moments


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['experiments'])==list(tp.CASES) and
            list(v['changes'])==[a+'__'+b for a,b in PLAN['comparisons']],'Cases')
    for label,x in v['experiments'].items():
        require(x['points']==POINTS and max(x['maximum'],x['direct'])<=tp.PLAN['limit'] and
                x['settlement']<=tp.PLAN['settlement'] and x['history_error']<1.e-11 and
                x['minimum']>0,'Reliability')
        for k,r in x['responses'].items():
            y = np.array(r['level'])
            se = np.array(r['mcse'])
            require(y.shape==se.shape==(len(PLAN['anchors']),L) and np.isfinite(y).all()
                    and se.min()>=0 and se[:2].max()==0,'Precision')
            close(abs(y[:,J['basis']]+y[:,J['spot']]-y[:,J['forward']]).max(),0.,1.e-12)
            close(abs(y[:,J['inv']]+y[:,J['earmarked']]+y[:,J['client']]-y[:,J['physical']]).max(),0.,1.e-12)
            close(y[0,J['due']],0.,1.e-13)
    for a,b in PLAN['comparisons']:
        pair = v['changes'][a+'__'+b]
        for k in PLAN['names'][:2]:
            one,two = [v['experiments'][label]['responses'][k]['level'] for label in (a,b)]
            close(float(abs(np.subtract(one,two)-pair[k]['level']).max()),0.,1.e-12)
    return v


def run(root,out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),experiments={},changes={})
    samples = {}
    records = []
    def save(label,x):
        mu,se = combine(x)
        for i,key in enumerate(PLAN['names']):
            for h in range(H+1):
                records.append(dict(experiment=label,shock=key,month=h,
                    **dict(zip(tp.FIELDS,mu[h,i],strict=True)),
                    **{'se_'+k:se[h,i,j] for k,j in J.items()}))
        return summary(x)
    for label in tp.CASES:
        details,x = collect(root,label)
        samples[label] = x
        v['experiments'][label] = dict(details,responses=save(label,x))
        print(label,details['maximum'],flush=True)
    for a,b in PLAN['comparisons']:
        name = a+'__'+b
        v['changes'][name] = save(name,samples[a]-samples[b])
    return finish(out,validate(v),{'responses.csv':records})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.root,args.out)
    if args.publish:
        write_json(OUT,v)
