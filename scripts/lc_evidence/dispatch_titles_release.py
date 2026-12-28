"""#668. Reconcile four physical ledgers and fixed title conventions, no refit."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_revoke_joint as revoke, dispatch_titles_score as scoring,
               dispatch_titles_rows as title, dispatch_gate_rows as flow)
from .record import ROOT, read, require, write_json, fingerprints, digest

REG=ROOT/'references/lc_evidence_dispatch_titles_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_titles_20261228.json'
FILES=list(dict.fromkeys([*revoke.FILES,revoke.PUBLIC,*scoring.FILES,*title.FILES,*flow.FILES,
                          REG,Path(__file__).resolve()]))
advance=revoke.advance
joint=advance.joint
DAYS=advance.DAYS
ARMS=('D','S','A','A0')
PAIRS=(('S','D'),('A','D'),('A','S'),('A','A0'),('A0','D'))
EFFECTS=tuple(f'{a}_minus_{b}' for a,b in PAIRS)
STAGES=('opening','closing','change')
SAME_OPENING=(('S','D'),('A','A0'))
same=advance.trace.same


def signature():
    return advance.hash_object(fingerprints(FILES))


def inputs(root):
    bodies=[read(module.PUBLIC) for module in (advance,revoke)]
    for module,body in zip((advance,revoke),bodies,strict=True):
        module.verify(body)
    d=advance.capacity.panel(root)
    a,b=(advance.panel(root,k,q) for k,q in zip((665,667),bodies,strict=True))
    market=dict(D=d['old'],S=d['new'],A=a['market'],A0=b['market'])
    scale={name:z['new_scale'] for name,z in (('A',a),('A0',b))}
    scale.update({name:[np.ones(len(u)) for u in market[name]] for name in ('D','S')})
    return market,scale


def extract(t,x,v,j,problem,X,V,surprise,revoked):
    s=joint.solve
    f=s.model.Forest(t,x,v,j)
    args={'D':(), 'S':(f,*surprise), 'A':(problem,X,V), 'A0':(problem,X,V,*revoked)}
    out={}
    for arm,tail in args.items():
        prior,current=title.rows(t,x,v,j,*tail)
        ledger=flow.rows(t,x,v,j,*tail)
        same(prior[:,0],ledger['b'])
        same(current[:,0],ledger['stock'])
        out[arm]=np.column_stack((prior,current,*(ledger[k] for k in flow.FIELDS)))
    same(out['D'][:,:4],out['S'][:,:4])
    same(out['A'][:,:4],out['A0'][:,:4])
    return out


def gather(base,root,market):
    data={arm:[] for arm in ARMS}
    announced=advance.complete(advance.release,root)
    revoked=advance.complete(revoke.release,root)
    original=joint.release.review(root)
    seq=advance.release.stream(base,root,announced)
    for i,d in enumerate(DAYS):
        rows=[]
        for k in range(8):
            day,p,j,t,x,v,prob,tree=next(seq)
            require((d,k)==(day,p),'Same dated exogenous address')
            s,_,u,_=original[d,k]
            b,_,w,_=revoked[d,k]
            surprise=joint.solve.load(s,u['sha'],4-j)
            noopt=revoke.release.solve.load(b,w['sha'],j)
            rows.append(extract(t,x,v,j,prob,*tree,surprise,noopt))
        for arm in ARMS:
            z=np.concatenate([row[arm] for row in rows])
            same(np.log(z[:,4]/z[:,0]),market[arm][i][:,2])
            same(np.log(z[:,8+flow.FIELDS.index('q')]),market[arm][i][:,1])
            data[arm].append(z)
    require(next(seq,None) is None,'All four complete signed panels')
    return data


def _paid(levels):
    return levels[...,0]-levels[...,1]


def _stock_sum(levels):
    # The registered BOTH arm has equal customer and seller reserve shares.
    return _paid(levels)+2.*(levels[...,1]-levels[...,2])+levels[...,3]


def delta(data,scale,arm,ref,*,build=None):
    """Average within branches and then months after using D's prior output."""
    require(arm!=ref and arm in ARMS and ref in ARMS,'Two distinct registered cases')
    if build is None:
        selected=range(22)
    else:
        require(isinstance(build,np.ndarray) and build.shape==(22,) and build.dtype.kind=='b'
                and int(build.sum())==11,'Eleven measured accumulation months')
        selected=np.flatnonzero(build)
    means=[]
    for i in selected:
        a,b=(data[k][i][:,:8].reshape(-1,2,4)*scale[k][i][:,None,None] for k in (arm,ref))
        require(a.shape==b.shape and len(a)>0,'Matched branch endpoints')
        same(a[...,0],_stock_sum(a))
        same(b[...,0],_stock_sum(b))
        if (arm,ref) in SAME_OPENING or (ref,arm) in SAME_OPENING:
            same(a[:,0],b[:,0])
            same(_paid(a),_paid(b))
        diff=a-b
        means.append(np.vstack((diff.mean(0),(diff[:,1]-diff[:,0]).mean(0))))
    return dict(zip(STAGES,np.mean(means,axis=0).tolist(),strict=True))


def project(base,root):
    stamp=signature()
    market,scale=inputs(root)
    truth,_=advance.trace.load(root)
    data=gather(base,root,market)
    score={}
    for arm,seq in data.items():
        prior,current=([row[:,i:i+4] for row in seq] for i in (0,4))
        score[arm]=scoring.score(truth,market[arm],prior,current)
    build=truth[:,2]>scoring.EPS
    body=dict(id=668,source=stamp,columns=list(scoring.TITLES),score=score,
              effects={key:delta(data,scale,a,b) for key,(a,b) in zip(EFFECTS,PAIRS,strict=True)},
              build_effects={key:delta(data,scale,a,b,build=build)
                             for key,(a,b) in zip(EFFECTS,PAIRS,strict=True)})
    verify(body)
    advance.persist(root,668,data,body)
    return body


def panel(root):
    summary=read(PUBLIC)
    verify(summary)
    path=root/'joint668/panel.npz'
    require(read(path.parent/'receipt.json')==dict(digest=digest(path),report=summary),'Same physical archive')
    with np.load(path,allow_pickle=False) as f:
        require(len(f.files)==88,'All four branches of the experiment')
        return {a:[f[a+'_'+str(i)] for i in range(22)] for a in ARMS}


def verify(body):
    earlier=read(revoke.PUBLIC)
    revoke.verify(earlier)
    require(body['id']==read(REG)['id']==668 and body['source']==signature()
            and tuple(body['columns'])==title.COLUMNS==scoring.TITLES
            and set(body['score'])==set(ARMS),'Fixed measurement operators')
    expected=read(joint.PUBLIC)
    a=read(advance.PUBLIC)
    ref=dict(D=expected['baseline'],S=expected['revised'],A=a['assessment'],A0=earlier['assessment'])
    for arm,report in body['score'].items():
        for name,n in (('all',22),('build',11)):
            group=report[name]
            require(group['n']==n and set(group['titles'])==set(title.COLUMNS),'Complete comparison groups')
            for stats in group['titles'].values():
                m,b=stats['mean'],stats['branch']
                for k in scoring.METRICS:
                    require(0<=m[k]<=n and 0.<=b[k]['mass']<=1. and 0<=b[k]['support']<=n
                            and b[k]['mass']<=b[k]['support']/n+.00051,'Conditional versus branch hits')
        require(report['all']['titles']['physical']['mean']['joint_close']==ref[arm]['same_sign_close'],
                'Physical comparison unchanged')
    for name in ('effects','build_effects'):
        require(name in body and set(body[name])==set(EFFECTS),'Complete full and build contrasts')
        group={}
        for key,d in body[name].items():
            require(set(d)==set(STAGES),'Complete title endpoints and change')
            values=np.asarray([d[k] for k in STAGES])
            require(values.shape==(3,4) and values.dtype.kind in 'fiu' and np.isfinite(values).all(),
                    'Finite four title definitions for all three stages')
            same(values[1]-values[0],values[2])
            same(values[:,0],_stock_sum(values))
            group[key]=values
        for arm,ref in SAME_OPENING:
            values=group[f'{arm}_minus_{ref}']
            same(values[0],np.zeros(4))
            same(_paid(values),np.zeros(3))
        same(group['A_minus_D'],group['A_minus_S']+group['S_minus_D'])
        same(group['A_minus_D'],group['A_minus_A0']+group['A0_minus_D'])
    for key,base in (('S_minus_D',expected['impact']),('A_minus_D',a['A_minus_D']),
                     ('A_minus_S',a['A_minus_S']),('A0_minus_D',earlier['A0_minus_D']),
                     ('A_minus_A0',earlier['A_minus_A0'])):
        d=body['effects'][key]
        m=base['all']['mean']
        same(np.asarray(d['closing']),np.array([m['stock'],m['stock']-m['held'],
              m['stock']-m['held']-m['client'],m['free']]))
        same(np.asarray(d['closing'][0]),np.asarray(m['held']+m['client']+m['earmarked']+m['free']))
        same(np.asarray(d['opening'][0]),np.asarray(m['stock']-m['stock_change']))
        older_order=0. if key=='S_minus_D' else m['prev_move']
        same(np.asarray(_paid(np.asarray(d['opening']))),np.asarray(.09375*older_order))
    return advance.hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
