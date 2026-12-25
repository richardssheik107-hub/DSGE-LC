"""Disentangle demand timing from the effect of opening slots at the same 256 histories."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_notice_read as nr
from .record import ROOT,VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,write_json

DOC = ROOT/'references/lc_evidence_sc_covariance_20261225.json'
OUT = VERIFY/'lc_evidence_sc_covariance_20261225.json'
FILES = [*nr.FILES,nr.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
se = nr.sn.se
KEYS = ['spot','q','q_sc','inv','physical','forward']


def histories(archive,news):
    future = nr.validate(read(nr.OUT))
    prior = nr.sn.er.validate(read(nr.sn.er.OUT))
    require(all(s['failed']==0 for v in (future,prior) for grp in v['audit'].values() for s in grp),
            'All event decisions verified')
    # Re-read the state innovations from levels. Check date, order and news.
    m = se.sp.rp.jp.ja.Joint(dict(s=4,label='separate'))
    clock = np.c_[np.repeat(m.eps,16,axis=0),np.tile(m.eps,(16,1))]
    rec = {}
    for i,label in enumerate(se.PLAN['controls']):
        ac,sc = archive/str(label),news/str(label)
        require(digest(ac/'audit.json')==prior['hashes'][i] and
                digest(sc/'audit.json')==future['records'][i]['archive'],'Same solutions')
        a,b = [read(x/'audit.json') for x in (ac,sc)]
        for name in PLAN['labels']:
            for timing in PLAN['timing']:
                ref = nr.sn.PLAN['cases'][name] if timing=='advance' else 'base'
                p = ac/(ref+'.npz')
                require(digest(p)==a['cases'][ref]['sha'],'Known event')
                q = p
                if timing=='surprise':
                    q = sc/(name+'_check.npz')
                    idx = q.with_suffix('.json')
                    require(digest(idx)==b['records'][name] and digest(q)==read(idx)['sha'],'Unexpected event')
                with np.load(p,allow_pickle=False) as z,np.load(q,allow_pickle=False) as u:
                    x,y = z['t0_state'],u['t1_state']
                    np.testing.assert_array_equal(y,z['t1_state'])
                    prior4 = np.repeat(x[:,:4],16,axis=0)
                    before = prior4/m.p.shock_scales
                    drift = prior4*m.p.shock_persistence
                    drift[:,0] += 2.*prior4[:,0]
                    now = (y[:,:4]-drift)/m.p.shock_scales
                    np.testing.assert_allclose(np.c_[before,now],clock[i*32:i*32+32],atol=1.e-12,rtol=0.)
                    raw = np.stack([np.column_stack([np.repeat(z['t0_'+k],16) for k in KEYS]),
                                    np.column_stack([u['t1_'+k] for k in KEYS])],1)
                    require(raw.shape==(32,2,len(KEYS)) and raw.min()>0,'All dated levels')
                    rec.setdefault((timing,name),[]).append(raw)
    return {k:np.concatenate(v) for k,v in rec.items()},clock


def changes(v,w):
    p,q,s,i,h,f = v.transpose(2,0,1)
    a = np.column_stack([np.diff(np.log(u),axis=1) for u in [p,q,s,i+w*(h-i)]])
    return np.column_stack([a,np.log(f[:,1]/p[:,1])])


def decomposition(x,eps):
    """Orthogonal binary main effects with all higher-order terms in a single remainder."""
    n = len(x)
    require(x.shape==(256,5) and eps.shape==(n,8) and len(np.unique(eps,axis=0))==n
            and np.all(abs(eps)==1.),'Complete binary support')
    z = x-x.mean(0)
    b = eps.T@z/n
    rest = z-eps@b
    total = z.T@z/n
    parts = np.concatenate([b[:,:,None]*b[:,None,:],(rest.T@rest/n)[None]])
    np.testing.assert_allclose(parts.sum(0),total,rtol=0.,atol=1.e-16)
    sd = np.sqrt(np.diag(total))
    require(sd.min()>0,'Variation')
    groups = z.reshape(16,16,5)
    prior = groups.mean(1)
    inside = (groups-prior[:,None]).reshape(n,5)
    cross = np.stack([prior.T@prior/16,inside.T@inside/n])
    np.testing.assert_allclose(cross.sum(0),total,rtol=0.,atol=1.e-16)
    score = []
    for i,j in PLAN['pairs']:
        scale = sd[i]*sd[j]
        score.append(dict(r=float(total[i,j]/scale),pieces=(parts[:,i,j]/scale).tolist(),
                          past_current=(cross[:,i,j]/scale).tolist()))
    return dict(summary=score,coefficient=b.tolist(),sd=sd.tolist())


def validate(v):
    check_hashes(v,FILES)
    keys = [(u,k,w) for u in PLAN['timing'] for k in PLAN['labels'] for w in PLAN['weights']]
    require(v['plan']==PLAN and [(s['timing'],s['label'],s['weight']) for s in v['cases']]==keys,'All cases')
    for c in v['cases']:
        require(len(c['summary'])==4 and len(c['difference'])==5 and 0<=c['opposite']<=256,'Event')
        for item in c['summary']:
            require(len(item['pieces'])==9 and -1.<=item['r']<=1.,'Covariance')
            np.testing.assert_allclose([sum(item['pieces']),sum(item['past_current'])],
                                       item['r'],rtol=0.,atol=1.e-11)
    return v


def run(archive,news,out):
    private_directory(out)
    rec,eps = histories(archive,news)
    items,rows = [],[]
    for timing in PLAN['timing']:
        for name in PLAN['labels']:
            for w in PLAN['weights']:
                z = changes(rec[timing,name],w)
                diff = z-changes(rec[timing,'base'],w)
                tag = dict(timing=timing,label=name,weight=w)
                items.append(dict(**tag,**decomposition(z,eps),difference=diff.mean(0).tolist(),
                                  opposite=int((diff[:,0]*diff[:,2]<0.).sum())))
                for j,row in enumerate(z):
                    rows.append(dict(**tag,prior=j//16,now=j%16,**dict(zip(PLAN['names'],row,strict=True))))
    return finish(out,validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=items)),{'histories.csv':rows})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('archive','news','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.archive,a.news,a.out)
    if a.publish:
        write_json(OUT,v)
