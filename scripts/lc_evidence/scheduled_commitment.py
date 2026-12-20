"""Dynamic operating experiment with a real resource cost for changing the next target.

The pre-existing grid is repeated only for distinct positive planning costs.
Zero-cost cases are nested and checked separately against start_rigidity.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import root

from . import start_rigidity as sr
from .record import (VERIFY,read,require,close,check_hashes,digest,fingerprints,write_json,
                     private_directory)

lead,news,ed,pi = sr.lead,sr.news,sr.ed,sr.pi
FILES = [*sr.FILES,sr.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_scheduled_commitment_20261220.json'
PLAN = dict(seed=202612205801,draws=512,months=69,strengths=[.25,1,4],
            note='Combine the output-referenced planning cost of 47f with all 288 operating '
                 'and start cases. Charge resources at t when S_t is set. No calibration or tuning. '
                 'Retain all local failures. Correct for the hidden part of the current shock.')


def designs():
    for cost,case in product(PLAN['strengths'],sr.designs()):
        yield dict(case,organize=cost)


class Planned(sr.Starts):
    def __init__(self,case):
        super().__init__(case)
        self.nominal = self.k
        self.extra = case['organize']*self.nominal
        self.early = bool(case['known'])
        self.blend = 1/(1+case['ratio']) if self.early else 0.
        self.hidden = sorted(set(range(4))-set(case['known'])) if self.early else []
        self.k = self.nominal*(1-self.blend)
        self.target_share = self.p.beta/(self.p.beta+self.extra/self.k)
        self.survey_share = self.blend+(1-self.blend)*self.target_share

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        gap = z['planned']-z['q']
        z['planning_gap'] = gap
        change = .5*self.extra*gap**2
        charge(z,change)
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        v = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),self.nu)
        v[:,3] += self.extra*a['planning_gap']/(self.c0.spot if scaled else 1.)
        v[:,18] += self.extra/self.k*a['planning_gap']/(self.qref if scaled else 1.)
        return v.ravel()


def charge(z,extra):
    z['extra'] += extra
    z['next_bonds'][:,1] -= extra/z['bond_price']
    z['next_bonds'][:,3] += extra/z['bond_price']
    z['raw_bond_sum'] -= extra/z['bond_price']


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
    # Equation 9 sees the additional unannounced output error at full marginal cost.
    # Hidden innovations have k/k_eff=1+1/h. Public signals retain k_eff.
    alpha = np.zeros(4)
    alpha[m.hidden] = -1/case['ratio']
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
    m = Planned(case)
    q = news.queue(m,case)
    def at(h):
        s = lead.solve_linear(m,h)
        g = augment(m,q,s,case)
        r,var = lead.leading(m,g)
        return r,var,s,g
    ans = root(lambda h:at(h)[0],[-.1,.05],tol=1e-9)
    residual,var,s,g = at(ans.x)
    eig = np.linalg.eigvals(g['A'])
    d = dict(optimizer=bool(ans.success),hedge=float(max(abs(residual))),variance=var,
             radius=float(max(abs(eig))),neutral=int(sum(abs(eig-1)<2.e-7)),linear=g['gap'],
             qz=lead.schur(g),direct=g['check'],
             margin=float(m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(s['holdings'][2])))
    require(d['hedge']<1.e-7 and max(d['linear'],d['qz'])<1.e-8 and d['neutral']==3 and
            d['radius']<1.00002 and min(d['margin'],var)>0,'Local equilibrium')
    return m,q,s,g,d


def levels(m,s,g,v):
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    x = center+m.scale*v[:,:m.ns]
    z = m.recover(x,m.positive_anchor*np.exp(v@g['H'].T),np.tile(s['holdings'],(len(x),1)))
    old = x[:,17]
    impact = (g['H']@g['B'])[0]
    hide = v[:,-4:][:,m.hidden]@impact[m.hidden]
    pred = z['q']*np.exp(-hide)
    R = old+m.blend*(pred-old)
    execution = z['q']-R
    now = .5*m.nominal*(execution**2+(R-old)**2)
    charge(z,now-.5*m.k*z['deviation']**2)
    z['deviation'] = execution*m.nominal/m.k
    z.update(revision=R,change=R-old,execution=execution)
    return x,z


def raw(m,q,s,g,case,step):
    # Current and all 16 future branches, without the linear elimination of early choices.
    require(case['ratio']==1.,'Unit relative replanning cost')
    impact = step*(m.eps@g['B'].T)
    x,z = levels(m,s,g,impact)
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    w = impact[:,m.ns:-4]
    nxt = (np.einsum('k,bkj->bj',m.prob,m.successors(x,z))-center)/m.scale+w@q['R'].T
    v = np.column_stack((nxt,w@q['S'].T,np.zeros((16,4))))
    _,f = levels(m,s,g,(v[:,None,:]+impact[None,:,:]).reshape(-1,g['n']))
    f = {k:t.reshape(16,16,*t.shape[1:]) for k,t in f.items()}
    r = m.conditions(x,z,f,False).reshape(16,-1)
    df = m.p.beta*(f['consumption']/z['consumption'][:,None,:])**-np.array(m.p.gamma)
    r[:,10:13] = np.einsum('k,nks,nk->ns',m.prob,df,f['spot']-z['forward'][:,None])[:,1:]
    r[:,18] = (m.nominal*np.sum(m.prob*df[:,:,1]*(z['planned'][:,None]-(f['revision'] if m.early else f['q'])),axis=1)
               +m.extra*z['planning_gap'])
    if not m.early:
        return r
    P = ed.groups(m,case['known'])
    def interim(a):
        mu = (a['consumption'][...,1]/m.c0.consumption[1])**(-m.p.gamma[1])
        return ((a['change']-a['execution'])*mu)@P.T
    return np.column_stack((r,interim(z),interim(f)))


def moments(m,case,obs):
    # Do not substitute a conditional expectation for the actual prior decision.
    p,l,y,G,u = pi.expose(np.stack([obs[:,0],obs[:,1],
                            np.vstack((obs[1:,1],np.zeros((1,4))))],axis=2))[0]
    t = np.arange(pi.START,pi.END)
    k = t[:,None]-1-np.arange(pi.END)
    S = np.where((k>=0)[:,:,None],(obs[:,4]-obs[:,1])[k,:3],0.)
    gap = abs(obs[:-1,4]-obs[:-1,1]-m.target_share*(obs[1:,1]-obs[:-1,1])).max()
    require(gap<1e-10 and np.max(abs(S-m.target_share*G))<1e-10,'Prior decision')
    revealed = np.zeros_like(u)
    revealed[:,:,case['known']] = u[:,:,case['known']]
    R = (1-m.blend)*S+m.blend*(G+revealed)
    require(np.max(abs(R-m.survey_share*G-m.blend*revealed))<1e-10,'Revision')
    out = dict(tracking=ed.si.agreement(y,R,p),target=float(m.target_share),
               announced=float(m.survey_share),blend=float(m.blend),gap=float(gap))
    den = pi.gram(y,y).trace()
    out['lag_miss'] = float(pi.gram(l,y-R).trace()/den)
    out['orthogonal'] = float(np.sum(l*u)/den)
    for key,x in [('now',p),('lag',l)]:
        scale = np.sqrt(pi.gram(x,x).trace()*den)
        def part(j):
            return float(pi.gram(x,j).trace()/scale)
        out[key] = dict(total=part(y),prior=part(S),updated=part(R),miss=part(y-R),
                        expected_miss=part((1-m.survey_share)*G),
                        surprise=part(u-m.blend*revealed))
    return out


def trial(case,tape):
    m,q,s,g,test = solve(case)
    support,obs = news.observations(m,s,g,tape)
    dummy = np.vstack((obs[1:,1],np.zeros((1,4))))
    aux,lines = sr.rev.lines.line_moments(m,s,g,np.stack((obs[:,0],obs[:,1],dummy),axis=2))
    full = np.concatenate((obs,lines),axis=1)
    curve = moments(m,case,obs)
    gap = abs(raw(m,q,s,g,case,1.))
    derivative = abs(raw(m,q,s,g,case,.001)-raw(m,q,s,g,case,-.001)).max()/.002
    require(derivative<1e-8,'Tangent derivative')
    return dict(test=test,**curve,window=sr.projected_window(full),
                minimum=min([support['minimum'],*aux['floor']]),
                raw=dict(peak=float(gap.max()),failed=int(sum(gap.max(1)>1e-8)),
                         derivative=float(derivative))),full


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [r['case'] for r in v['cases']]==list(designs()),'All designs')
    for i,r in enumerate(v['cases']):
        require(r['id']==i,'Order')
        if 'error' in r:
            require(bool(r['error']),'Failure details')
            continue
        a = r['test']
        require(a['hedge']<1.e-7 and max(a['linear'],a['qz'],r['raw']['derivative'])<1.e-8
                and a['variance']>0 and a['neutral']==3 and a['radius']<1.00002 and
                a['margin']>0 and a['direct']<1.e-10 and abs(r['orthogonal'])<1e-10,'Solve')
        require(0<r['target']<=r['announced']<=1 and r['gap']<1e-10,'Planning')
        for k in ('now','lag'):
            p = r[k]
            close(p['total'],p['updated']+p['miss'])
            close(p['miss'],p['expected_miss']+p['surprise'])
    return v


def run(out,resume):
    sr.validate(read(sr.OUT))
    key = dict(sha256_lf=fingerprints(FILES),plan=PLAN)
    if resume:
        require(read(out/'start.json')==key and not (out/'audit.json').exists(),'Wrong settings')
    else:
        private_directory(out)
        write_json(out/'start.json',key)
    tape = np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['draws'],PLAN['months']))
    data = []
    for i,case in enumerate(designs()):
        dest = out/f'group{i:03}.json'
        f = dest.with_suffix('.npy')
        if not dest.exists():
            try:
                z,v = trial(case,tape)
                with f.open('xb') as stream:
                    np.save(stream,v,allow_pickle=False)
                row = dict(id=i,case=case,**z,pulse=digest(f))
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                row = dict(id=i,case=case,error=str(exc))
            write_json(dest,row)
        row = read(dest)
        require(row['case']==case and ('error' in row or row['pulse']==digest(f)),'Case')
        data.append(row)
        if i%36==35 or 'error' in row:
            print(i,row.get('error',row.get('lag_miss')),flush=True)
    v = validate(dict(**key,cases=data))
    write_json(out/'audit.json',v)
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    opts = cli.parse_args()
    run(opts.out,opts.resume)
