"""Joint test of active capacity, news and intra-month rescheduling with a fresh portfolio solution."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import root

from . import active_lines as lines
from .record import (VERIFY,read,require,close,check_hashes,fingerprints,digest,write_json,
                     private_directory)

ed,news,lead,pi = lines.ed,lines.news,lines.lead,lines.pi
FILES = [*lines.FILES,lines.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_active_revision_20261220.json'
PLAN = dict(seed=202612205002,paths=512,periods=69,early=[[0],[0,1,2]],ratios=[.25,1,4],
            note='Combine every line technology with demand-only or all economic information '
                 'at the intervening date. Same timing curvature ratios as 48d. Re-solve every portfolio. '
                 'Integrated linear moments, not realized monthly order records.')


def designs():
    for line,known,ratio in product(lines.designs(),PLAN['early'],PLAN['ratios']):
        yield dict(**line,known=known,ratio=ratio)


def augment(m,q,s,case):
    # First solve for the future deterministic arrivals and production decision.
    base = lead.augment(s,q)
    k = base['n']
    a,b = base['pencil_a'],base['pencil_b']
    tx,ty = b[:k,:k],b[:k,k:]
    fx,fy,fxp,fyp = b[k:,:k],b[k:,k:],-a[k:,:k],-a[k:,k:]
    H,W = base['H'],base['B']
    j = np.zeros(len(H))
    j[3] = m.k*m.c0.q/m.c0.spot
    mat = fy+(fxp+fyp@H)@ty
    direction = np.linalg.solve(mat,-j)
    alpha = np.zeros(4)
    alpha[case['known']] = 1/(1+case['ratio'])
    denom = 1-alpha*direction[0]
    require(np.min(denom)>0,'Early impact inverse')
    r = alpha*(H@W)[0]/denom
    # Recompute the impact from the simultaneous first-order equations, one column at a time.
    direct = []
    for i,w in enumerate(W.T):
        left = mat.copy()
        left[:,0] += j*alpha[i]
        direct.append(np.linalg.solve(left,-(fx+(fxp+fyp@H)@tx)@w))
    G = np.column_stack((H,np.outer(direction,r)))
    B = np.vstack((W,np.eye(4)))
    check = float(np.max(abs(G@B-np.array(direct).T)))
    require(check<1.e-10 and np.max(abs(r-alpha*(G@B)[0]))<1.e-12,'Conditional target')
    n = k+4
    TX = np.zeros((n,n))
    TX[:k,:k] = tx
    TY = np.vstack((ty,np.zeros((4,len(H)))))
    A = TX+TY@G
    FX = np.column_stack((fx,np.outer(j,r)))
    FXP = np.column_stack((fxp,np.zeros((len(H),4))))
    gap = np.max(abs(FX+fy@G+(FXP+fyp@G)@A))
    return dict(H=G,A=A,B=B,n=n,gap=float(gap),r=np.r_[np.zeros(k-m.ns),r],check=check,
                pencil_a=np.block([[np.eye(n),np.zeros((n,len(H)))],[-FXP,-fyp]]),
                pencil_b=np.block([[TX,TY],[FX,fy]]))


def solve(case):
    m = lines.Lines(case)
    q = news.queue(m,case)
    def at(h):
        s = lead.solve_linear(m,h)
        g = augment(m,q,s,case)
        a,var = lead.leading(m,g)
        return a,var,s,g
    ans = root(lambda h:at(h)[0],[-.1,.05],tol=1.e-9)
    residual,var,s,g = at(ans.x)
    eig = np.linalg.eigvals(g['A'])
    d = dict(optimizer=bool(ans.success),hedge=float(max(abs(residual))),variance=var,
             radius=float(max(abs(eig))),neutral=int(sum(abs(eig-1)<2.e-7)),linear=g['gap'],
             qz=lead.schur(g),direct=g['check'],holdings=s['holdings'].tolist(),
             margin=float(m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(s['holdings'][2])))
    require(d['hedge']<1.e-7 and max(d['linear'],d['qz'])<1.e-8 and d['neutral']==3 and
            d['radius']<1.00002 and min(d['margin'],var)>0,'Local equilibrium')
    return m,q,s,g,d


def raw(m,q,s,g,case,step):
    # Explicit decisions on all 16 x 16 sign pairs. The queue already revealed at t shifts at t+1.
    impact = step*(m.eps@g['B'].T)
    x,z = ed.revised(m,s,g,case,impact)
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    w = impact[:,m.ns:-4]
    nxt = (np.einsum('k,bkj->bj',m.prob,m.successors(x,z))-center)/m.scale+w@q['R'].T
    v = np.column_stack((nxt,w@q['S'].T,np.zeros((16,4))))
    _,f = ed.revised(m,s,g,case,(v[:,None,:]+impact[None,:,:]).reshape(-1,g['n']))
    f = {k:t.reshape(16,16,*t.shape[1:]) for k,t in f.items()}
    r = m.conditions(x,z,f,False).reshape(16,-1)
    df = m.p.beta*(f['consumption']/z['consumption'][:,None,:])**-np.array(m.p.gamma)
    r[:,10:13] = np.einsum('k,nks,nk->ns',m.prob,df,f['spot']-z['forward'][:,None])[:,1:]
    r[:,18] = np.sum(m.prob*df[:,:,1]*(z['planned'][:,None]-f['revision']),axis=1)
    P = ed.groups(m,case['known'])
    def interim(a):
        gap = case['ratio']*a['interim']-a['deviation']
        mu = (a['consumption'][...,1]/m.c0.consumption[1])**(-m.p.gamma[1])
        return (gap*mu)@P.T
    return np.column_stack((r,interim(z),interim(f)))


def one(case,tape):
    m,q,s,g,test = solve(case)
    support,obs = news.observations(m,s,g,tape)
    ir = obs[:,[0,1,4]].transpose(0,2,1)
    split,activation = lines.line_moments(m,s,g,ir)
    X = obs[:,5]*((1-m.e)*m.center[19]+m.e*m.c0.commitment/m.loss)/m.c0.q
    update = g['r'][-4:]
    z = ed.statistics(ir,update,X)
    level = abs(raw(m,q,s,g,case,1.))
    slope = (raw(m,q,s,g,case,1.e-3)-raw(m,q,s,g,case,-1.e-3))/2.e-3
    audit = dict(peak=float(level.max()),failed=int(sum(level.max(1)>1.e-8)),
                 slope=float(abs(slope).max()))
    require(audit['slope']<1.e-8,'Joint tangent')
    supported = min([support['minimum'],*split['floor']])>0
    impulse = np.concatenate((obs,activation),axis=1)
    return dict(test=test,support=support,supported=bool(supported),raw=audit,
                lines=split,update=update.tolist(),**z),impulse


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['market']==pi.target() and
            [r['case'] for r in v['cases']]==list(designs()),'Case order')
    for r in v['cases']:
        if 'error' in r:
            require(bool(r['error']),'Missing exception')
            continue
        test = r['test']
        require(test['variance']>0 and test['radius']<1.00002 and test['neutral']==3 and
                test['linear']<1e-8 and test['hedge']<1e-7 and test['qz']<1e-8 and test['margin']>0
                and test['direct']<1e-10 and r['raw']['slope']<1e-8 and r['target_error']<1e-10,
                'Tangent conditions')
        require(r['supported']==(min([r['support']['minimum'],*r['lines']['floor']])>0),'Domain')
        for t in ('now','lag'):
            g = r[t]
            close(g['total'],g['initial']+g['revision']+g['miss'])
            close(g['updated'],g['initial']+g['revision'])
            close(g['total'],g['assigned']+g['other'])
            close(g['total'],r['lines'][t][0])
            close(g['initial'],r['lines'][t][1])
        close(r['now']['total'],sum(r['lines'][k] for k in ('capacity','running','intensity')))
        require(all(v==0. for k,v in enumerate(r['update']) if k not in r['case']['known']),
                'Unobserved innovation')
    return v


def run(out,resume):
    lines.validate(read(lines.OUT))
    sig = fingerprints(FILES)
    key = dict(sha256_lf=sig,plan=PLAN,market=pi.target())
    if resume:
        require(read(out/'start.json')==key and not (out/'audit.json').exists(),'Resume identity')
    else:
        private_directory(out)
        write_json(out/'start.json',key)
    rng = np.random.default_rng(PLAN['seed'])
    tape = rng.integers(16,size=(PLAN['paths'],PLAN['periods']))
    rows = []
    for j,case in enumerate(designs()):
        checkpoint = out/f'result{j:03}.json'
        file = out/f'pulse{j:03}.npy'
        if not checkpoint.exists():
            try:
                z,ir = one(case,tape)
                with file.open('xb') as f:
                    np.save(f,ir,allow_pickle=False)
                row = dict(id=j,case=case,**z,pulse=digest(file))
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                row = dict(id=j,case=case,error=str(exc))
            write_json(checkpoint,row)
        r = read(checkpoint)
        require(r['id']==j and r['case']==case and ('error' in r or digest(file)==r['pulse']),
                'Checkpoint')
        rows.append(r)
        if j%24==23 or 'error' in r:
            print(j,r.get('error',r.get('now',{}).get('updated')),flush=True)
    require(sig==fingerprints(FILES),'Input changed')
    v = validate(dict(**key,cases=rows))
    write_json(out/'audit.json',v)
    return v


def portable(v):
    # Keep trajectories and individual positions private. Publish diagnostics by design.
    validate(v)
    keep = []
    for r in v['cases']:
        if 'error' in r:
            keep.append(r)
            continue
        def cut(d,remove):
            return {k:w for k,w in d.items() if k not in remove}
        row = cut(r,{'pre'})
        row['test'] = cut(r['test'],{'holdings'})
        row['lines'] = cut(r['lines'],{'by_source','tracking','forecast','share','chi'})
        for t in ('now','lag'):
            row[t] = cut(r[t],{'sources'})
        keep.append(row)
    return validate(dict(v,cases=keep))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.out,args.resume)
    if args.publish:
        write_json(OUT,portable(v))
