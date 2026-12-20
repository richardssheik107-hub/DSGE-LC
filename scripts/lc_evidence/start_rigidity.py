"""Simultaneous running-line and start-up plans, with a resource cost for changing project starts."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import root

from . import active_revision as rev
from .record import (VERIFY,read,check_hashes,require,close,fingerprints,
                     private_directory,digest,write_json)

ed,news,lead,pi = rev.ed,rev.news,rev.lead,rev.pi
FILES = [*rev.FILES,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_start_rigidity_20261220.json'
PLAN = dict(advance=.25,schedules=['current','three'],elasticities=[.25,.5,.75],delays=[0,1],
            line_costs=[1,4],changes=[0,.25,1,4],information=[[],[0],[0,1,2]],ratio=1.,
            seed=202612205201,months=69,paths=512,
            note='All 288 cases. Only ramping a project start relative to last month adds a cost. '
                 'Separate sensitivity. Original delivery share, capital lag, ramp weights and news '
                 'magnitudes. No changes to the original investment or inventory coefficients.')


def designs():
    for schedule,lam,lag,h,k,known in product(*(PLAN[p] for p in ('schedules','elasticities',
                        'delays','line_costs','changes','information'))):
        yield dict(advance=PLAN['advance'],schedule=schedule,norm='energy',scale=1,
                   elasticity=lam,lag=lag,friction=h,project=k,known=known,ratio=PLAN['ratio'])


class Starts(rev.lines.Lines):
    def __init__(self,case):
        super().__init__(case)
        require(self.l>=1 and case['project']>=0,'Start cost')
        self.change = case['project']*self.p.pj_bar/self.c0.investment

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        # Last queue cell has remaining duration L-1. Its current value is J_{t-1}.
        diff = z['j']-x[:,6+self.l]
        charge = .5*self.change*diff**2
        z['cj'] += charge
        z['next_bonds'][:,1] -= charge/z['bond_price']
        z['next_bonds'][:,3] += charge/z['bond_price']
        z['raw_bond_sum'] -= charge/z['bond_price']
        z.update(dJ=self.change*diff)
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        v = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),self.nu)
        # In the state-value representation, the future derivative enters through
        # the queue envelope. Do not put it in the current project FOC a second time.
        v[:,4] += a['dJ']/(self.p.pj_bar if scaled else 1.)
        v[:,13+self.l] -= a['dJ']/(self.positive_anchor[11+self.l] if scaled else 1.)
        return v.ravel()


def solve(case):
    m = Starts(case)
    q = news.queue(m,case)
    def at(h):
        s = lead.solve_linear(m,h)
        g = rev.augment(m,q,s,case)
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


def original_raw(m,q,s,g,case,step):
    if case['known']:
        return rev.raw(m,q,s,g,case,step)
    # Without revision the original S condition applies. The R FOC is absent.
    vals = rev.raw(m,q,s,g,case,step)[:,:m.nu]
    impact = step*(m.eps@g['B'].T)
    x,z = ed.revised(m,s,g,case,impact)
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    w = impact[:,m.ns:-4]
    nxt = (np.einsum('k,bkj->bj',m.prob,m.successors(x,z))-center)/m.scale+w@q['R'].T
    v = np.column_stack((nxt,w@q['S'].T,np.zeros((16,4))))
    _,f = ed.revised(m,s,g,case,(v[:,None,:]+impact[None,:,:]).reshape(-1,g['n']))
    df = m.p.beta*(f['consumption'][:,1].reshape(16,16)/z['consumption'][:,1,None])**-m.p.gamma[1]
    vals[:,18] = np.sum(df*m.prob*(z['planned'][:,None]-f['q'].reshape(16,16)),axis=1)
    return vals


def projected_window(load):
    # January 2023 through September 2025, 32 changes on adjacent original dates.
    t = np.arange(37,69)
    dt = t[:,None]-np.arange(69)
    def expose(k):
        return np.where((k>=0)[:,:,None,None],load[k,:,:3],0.)
    change = expose(dt)-expose(dt-1)
    change = change-change.mean(axis=0)
    def col(j):
        return change[:,:,j].ravel()
    p,q,K,A,Z = map(col,[0,1,15,16,17])
    require(abs(q-K-A-Z).max()<1e-11,'Additive log components')
    den = np.linalg.norm(q)
    pd = np.linalg.norm(p)*den
    return dict(relative=float(np.linalg.norm(p)/den),
        effective=float(np.linalg.norm(K)/den),active=float(np.linalg.norm(A)/den),
        intensity=float(np.linalg.norm(Z)/den),utilization=float(np.linalg.norm(A+Z)/den),
        total=float((p@q)/pd),split=[float((p@z)/pd) for z in (K,A,Z)])


def trial(case,tape):
    m,q,s,g,test = solve(case)
    support,obs = news.observations(m,s,g,tape)
    ir = obs[:,[0,1,4]].transpose(0,2,1)
    split,activation = rev.lines.line_moments(m,s,g,ir)
    X = obs[:,5]*((1-m.e)*m.center[19]+m.e*m.c0.commitment/m.loss)/m.c0.q
    update = g['r'][-4:]
    stats = ed.statistics(ir,update,X)
    d = abs(original_raw(m,q,s,g,case,1.))
    slope = abs((original_raw(m,q,s,g,case,1e-3)-original_raw(m,q,s,g,case,-1e-3))/.002)
    require(slope.max()<1.e-8,'Level derivative')
    raw = dict(peak=float(d.max()),failed=int(sum(d.max(1)>1.e-8)),slope=float(slope.max()))
    impulse = np.concatenate((obs,activation),axis=1)
    out = dict(test=test,minimum=min([support['minimum'],*split['floor']]),raw=raw,
               cost=float(m.change),window=projected_window(impulse),update=update.tolist(),**stats)
    return out,impulse


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['market']==pi.target() and
            [r['case'] for r in v['cases']]==list(designs()),'Experiment')
    for r in v['cases']:
        if 'error' in r:
            require(bool(r['error']),'Error label')
            continue
        test = r['test']
        require(test['variance']>0 and test['radius']<1.00002 and test['neutral']==3 and
                test['linear']<1e-8 and test['hedge']<1e-7 and test['qz']<1e-8 and test['margin']>0
                and test['direct']<1e-10 and r['raw']['slope']<1e-8,'Local conditions')
        for t in ('now','lag'):
            p = r[t]
            close(p['total'],p['initial']+p['revision']+p['miss'])
            close(p['updated'],p['initial']+p['revision'])
            close(p['total'],p['assigned']+p['other'])
        close(r['window']['total'],sum(r['window']['split']))
        require(all(y==0. for k,y in enumerate(r['update']) if k not in r['case']['known']),
                'Timing')
    return v


def run(out,resume=False):
    sig = fingerprints(FILES)
    key = dict(sha256_lf=sig,plan=PLAN,market=pi.target())
    if resume:
        require(read(out/'start.json')==key and not (out/'audit.json').exists(),'Wrong run')
    else:
        private_directory(out)
        write_json(out/'start.json',key)
    tape = np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['paths'],PLAN['months']))
    table = []
    for j,case in enumerate(designs()):
        target = out/f'case{j:03}.json'
        src = out/f'load{j:03}.npy'
        if not target.exists():
            try:
                r,ir = trial(case,tape)
                with src.open('xb') as f:
                    np.save(f,ir,allow_pickle=False)
                row = dict(case=case,**r,pulse=digest(src))
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                row = dict(case=case,error=str(exc))
            write_json(target,row)
        kept = read(target)
        require(kept['case']==case and ('error' in kept or kept['pulse']==digest(src)),'File')
        if 'error' in kept or j%24==23:
            print(j,kept.get('error',kept.get('now',{}).get('total')),flush=True)
        table.append(kept)
    require(sig==fingerprints(FILES),'Source')
    v = validate(dict(**key,cases=table))
    write_json(out/'audit.json',v)
    return v


def portable(v):
    validate(v)
    def cut(d,*drop):
        return {k:a for k,a in d.items() if k not in drop}
    rows = []
    for z in v['cases']:
        if 'error' in z:
            rows.append(z)
            continue
        row = cut(z,'pre')
        for name in ['now','lag']:
            row[name] = cut(z[name],'sources')
        row['test'] = cut(z['test'],'holdings')
        rows.append(row)
    return validate(dict(v,cases=rows))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.out,args.resume)
    if args.publish:
        write_json(OUT,portable(v))
