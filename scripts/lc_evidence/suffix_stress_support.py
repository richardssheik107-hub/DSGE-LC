"""Extra diagnostic after the full stress replay. Verify witnesses, never fit controls."""
import argparse
from pathlib import Path

import json
import numpy as np
from scipy.spatial import cKDTree

from . import suffix_stress as study
from .record import check_hashes, digest, fingerprints, finish, private_directory, read, require, rows

sm=study.sm
FILES=[*study.FILES,study.OUT,Path(__file__).resolve()]
# After inspecting separations in all 13 dimensions, test the projection
# retaining only three active fundamentals and three financial coordinates.
# Rounded normals selected after seeing failures; no predictive classifier.
COLS=[0,1,2,10,11,12]
DIRECTIONS=[[-1,-1,-1,-1,-.65,-.97],[-1,1,-1,-1,-.64,-.96]]


def tests(nodes):
    w=np.asarray(DIRECTIONS,dtype=float)
    w/=np.linalg.norm(w,axis=1)[:,None]
    return w,np.max(nodes[:,COLS]@w.T,axis=0)


def vector(m,a):
    """Recovered price implies both settlement coordinates up to the checked settlement error."""
    x=a[:,-17:]
    y=((x-m.base)/m.widths)[:,[0,1,2,11,12,13]]
    p=sm.au.table(a)['P']
    y[:,4:]+=(m.base[14:16]*(m.base[16]-x[:,16,None])+
               (x[:,14:16]-m.base[14:16])*(p-x[:,16])[:,None])/m.widths[12:14]
    return y


def certificates(path,nodes,w,b):
    """d(x,hull)>=u'x-max(u'z_i) for any unit u. A single z_i gives an upper bound."""
    normals={int(v['ref']):np.array(json.loads(v['normal']))for v in rows(path/'witnesses.csv')
             if v['basis']=='union'}
    upper={k:np.max(nodes@u)for k,u in normals.items()}
    require(all(abs(np.linalg.norm(u)-1.)<1e-12 for u in normals.values()),'Unit witnesses')
    points={(int(x['arm']),int(x['group']),int(x['h'])):x for x in rows(path/'geometry.csv')
            if x['basis']=='union'}
    require(len(points)==212,'All replays')
    cloud=cKDTree(nodes)
    detail=[]
    current={key:np.array(json.loads(x['current']))for key,x in points.items()}
    for key,x in points.items():
        a,g,h=key
        ref=int(x['ref'])
        v=current[key]
        match=current[0,g,h]
        low=v@normals[ref]-upper[ref]
        require(abs(low-float(x['gap']))<1e-11,'Direct witness')
        _,k=cloud.query(match,workers=1)
        high=np.linalg.norm(nodes[k]-match)
        delta=v-match
        simple=max(v[COLS]@w.T-b)
        require(np.array_equal(delta[:3],np.zeros(3)) and simple<=np.linalg.norm(v-nodes[k])+1e-10,
                'Common fundamentals')
        share=0. if not a else np.sum(delta[10:]**2)/(delta@delta)
        detail.append(dict(arm=a,group=g,h=h,role=x['role'],ref=ref,low=float(low),node=int(k),
                          control_upper=float(high),six_gap=float(simple),finance=float(share)))
    return current,detail


def timing(m,folder,path,points,w,b):
    data=[]
    manifest={v['tag']:v['sha']for v in rows(path/'blocks.csv')}
    for arm,k,tag,tape in study.names():
        d=folder/tag
        require(manifest[tag]==digest(d/'audit.json') and
                read(d/'audit.json')['history']==digest(d/'history.npz'),'Stress block SHA256')
        with np.load(d/'history.npz',allow_pickle=False) as z:
            require(np.array_equal(tape[:,2:],z['seq']),'Realized history')
            a=z['data']
        v=vector(m,a)
        score=np.max(v@w.T-b,axis=1)
        record=sm.au.table(a)
        guard=sm.PLAN['support_guard']
        bound=np.sqrt(2)*max(record['settlement'])/min(m.widths[12:14])
        require(np.min(abs(score-guard))>bound+1e-12,'Classification even with settlement uncertainty')
        for i in range(2):
            sl=slice(i*study.N,(i+1)*study.N)
            hit=np.flatnonzero(score[sl]>guard)
            failed=np.flatnonzero(record['accepted'][sl]==0)
            require(set(failed)<=set(hit),'Observed failure needs a witness')
            if i==0:
                for j,x in enumerate(v[sl]):
                    known=points.get((arm,k,j+study.LAG))
                    if known is not None:
                        require(max(abs(x-known[COLS]))<1e-11,'Scalar coordinate agreement')
            data.append(dict(arm=arm,group=k,index=i,n=len(hit),failed=len(failed),
                first=int(hit[0])+study.LAG if len(hit)else None,
                off=int(failed[0])+study.LAG if len(failed)else None))
    return data


def summary(detail,data):
    out={}
    for role in study.SCHEMA:
        block=[z for z in detail if z['role']==role]
        out[role]=dict(n=len(block),min_gap=min(x['low']for x in block),
          min_six=min(x['six_gap']for x in block),max_six=max(x['six_gap']for x in block),
          max_control=max(x['control_upper']for x in block),min_finance=min(x['finance']for x in block))
    covered=[x for x in data if x['n']]
    gaps=[x['off']-x['first']for x in data if x['failed']]
    require(len(data)==224 and len(gaps)==24 and len(covered)==52 and min(gaps)==4 and max(gaps)==44,
            'Observed lead times')
    require(out['failure']['min_gap']>.018 and out['before']['min_gap']>.016 and
            out['failure']['min_six']>.0046 and out['before']['min_six']>.0045 and
            out['zero']['max_control']<.000263 and out['zero']['max_six']<0 and
            out['failure']['min_finance']>.9998,'Matched support')
    out.update(paths=len(data),pressure=len(covered),failed=len(gaps),lead=[min(gaps),max(gaps)])
    return out


def run(base,root,lab,path,out):
    prior=study.validate(read(study.OUT))
    require(prior==read(path/'audit.json') and all(digest(path/k)==v for k,v in prior['local_sha256'].items()),
            'Full stress replay required')
    sig=fingerprints(FILES)
    m,info=sm.rp.policy.load(base,root)
    require(info['weights']==prior['policy'],'Policy identity')
    nodes=sm.development(base,root,info).reshape(-1,13)
    w,b=tests(nodes)
    current,detail=certificates(path,nodes,w,b)
    data=timing(m,lab/'持货路径',path,current,w,b)
    z=dict(sha256_lf=sig,primary=digest(study.OUT),summary=summary(detail,data),
           cols=COLS,w=w.tolist(),support=b.tolist())
    check_hashes(z,FILES)
    return finish(private_directory(out),z,{'support.csv':detail,'pressure.csv':data})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('base','root','lab','path','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    print(run(**vars(parser.parse_args()))['summary'])
