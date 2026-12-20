"""Local test of costly changes to the production target. No changes to the formal economy."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import plan_innovations as pi
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,
                     require,write_json,rows)

grid = pi.db.rg
FILES = [*pi.FILES,pi.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_schedule_inertia_20261220.json'
PLAN = dict(advance=[0.,.25],notice=[0,1],relative=[0,.25,1.,4.],compare=['output','plan'],
            seed=202612200479,months=69,count=512,
            scope='Re-solve each alternative locally. Use original sign magnitudes. '
                  'Exact overlap at no revision cost. Retain all failures.')


def cases():
    for e in PLAN['advance']:
        for n in PLAN['notice']:
            for h in PLAN['relative']:
                for k in PLAN['compare']:
                    if h or k=='output':
                        yield dict(grid.SCOPE['chosen'],advance=e,notice=n,h=h,relative=k)


class Rigid(grid.rv.Reserved):
    def __init__(self,h,relative,**settings):
        super().__init__(**settings)
        require(h>=0 and relative in PLAN['compare'] and self.interior,'Branch')
        self.strength,self.lag = h,relative=='plan'

    def recover(self,x,y,h):
        z = super().recover(x,y,h)
        base = x[:,17] if self.lag else z['q']
        gap = z['planned']-base
        expense = .5*self.strength*self.k*gap**2
        z.update(target_gap=gap,revision=expense,extra=z['extra']+expense)
        cost = expense/z['bond_price']
        z['next_bonds'][:,1] -= cost
        z['next_bonds'][:,3] += cost
        z['raw_bond_sum'] -= cost
        return z

    def conditions(self,x,a,f,scaled=True,probabilities=None):
        r = super().conditions(x,a,f,scaled,probabilities).reshape(len(x),21)
        h = self.strength
        signal = h*a['target_gap']
        if self.lag:
            prob = self.prob if probabilities is None else probabilities
            mi = self.p.beta*(f['consumption'][:,:,1]/a['consumption'][:,None,1])**-self.p.gamma[1]
            signal -= h*np.sum(prob*mi*f['target_gap'],axis=1)
        else:
            r[:,3] += self.k*signal/(self.c0.spot if scaled else 1.)
        r[:,18] += signal/(self.qref if scaled else 1.)
        return r.ravel()


def agreement(q,plan,x):
    norm = lambda a:float(np.linalg.norm(pi.center(a)))
    corr = np.sum(pi.center(q)*pi.center(plan))/(norm(q)*norm(plan))
    return dict(predicted=norm(plan)/norm(q),miss=norm(q-plan)/norm(q),
                correlation=float(corr),p_over_q=norm(x)/norm(q))


def market(base):
    path = base/'合同与生产_20261220/排产分解/正式核验/monthly.csv'
    raw = rows(path,read(pi.empirical.OUT)['local_sha256']['monthly.csv'])[:28]
    require([r['month'] for r in raw]==pi.empirical.months(*pi.PLAN['window']),'Window')
    x,q,plan = np.array([[float(r[k]) for k in ('price','book','plan')] for r in raw]).T
    close(np.corrcoef(x,q)[0,1],pi.target()[0][0])
    return agreement(q,plan,x)


def plans(ir,m):
    x,l,q,_,u = pi.expose(np.stack((ir[:,:,0],ir[:,:,1],
        np.vstack((ir[1:,:,1],np.zeros((1,4))))),axis=-1))[0]
    t = np.arange(pi.START,pi.END)
    k = t[:,None]-1-np.arange(pi.END)
    def at(column):
        return np.where((k>=0)[:,:,None],ir[k,:3,column],0.)
    plan = at(3)-at(1)
    old = np.vstack([np.zeros((1,4)),ir[:-1,:,3]])
    lhs = m.p.beta*(ir[:-1,:,3]-ir[1:,:,1])
    if m.lag:
        lhs += m.strength*((ir[:-1,:,3]-old[:-1])-
                           m.p.beta*(ir[1:,:,3]-ir[:-1,:,3]))
    else:
        lhs += m.strength*(ir[:-1,:,3]-ir[:-1,:,1])
    check = float(np.max(abs(lhs)))
    require(check<1e-10,'Independent target equation')
    output = dict(equation=check,tracking=agreement(q,plan,x))
    for label,z in [('now',x),('lag',l)]:
        g = pi.moments(z,q,q-u,u)
        scale = np.sqrt(pi.gram(z,z).trace()*pi.gram(q,q).trace())
        load = pi.gram(z,plan)
        intentional = pi.gram(z,q-u-plan)
        a,b = [w.trace()/scale for w in (load,intentional)]
        ratio = np.sqrt(pi.gram(z,z).trace()/pi.gram(q,q).trace())
        den = np.sqrt(np.diag(pi.gram(z,z))*np.diag(pi.gram(q,q)))
        output[label] = dict(total=g['joint'][0],schedule=float(a),expected_gap=float(b),
                             unanticipated=g['joint'][2],p_over_q=float(ratio),
                             schedule_single=(load.diagonal()/den).tolist())
    return output


def solve(setting,tape):
    m = Rigid(**setting)
    h = grid.rv.b.op.re.select_portfolio(m)
    s = h['solution']
    x = s['closed_eigenvalues']
    diag = dict(anchor=m.stationary_check(s),linear=float(s['linear_equation_max_residual']),
                hedge=float(h['portfolio_scaled_residual']),solver=bool(h['portfolio_solver_success']),
                margin=float(h['zero_risk_anchor_collateral_slack']),radius=float(np.max(abs(x))),
                neutral=int(np.sum(abs(x-1)<2.e-7)))
    require(diag['linear']<1e-8 and diag['hedge']<1e-7 and diag['margin']>0 and
            diag['neutral']==3 and diag['radius']<1.00002,'Local gate')
    ir,_ = grid.bg.og.loadings(m,h)
    if not m.strength:
        ref = grid.solve({k:v for k,v in setting.items() if k not in ('h','relative')})
        diag['nesting'] = float(np.max(abs(ir-grid.bg.og.loadings(*ref[:2])[0])))
        require(diag['nesting']<1e-10,'Original policy mismatch')
    bounds,witness = grid.supports(m,h,tape)
    return dict(diagnostic=diag,support=bounds['min_relevant'],breaches=bounds['crossed'],
                raw=grid.impact(m,h),**plans(ir,m)),ir,witness


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['market']==pi.target(),'Setup')
    require([r['spec'] for r in v['runs']]==list(cases()),'Coverage')
    for t in [v['observed']]+[r['tracking'] for r in v['runs'] if not 'error' in r]:
        require(t['predicted']>0 and t['p_over_q']>0 and -1<=t['correlation']<=1,'Comparison')
        close(t['miss']**2,1+t['predicted']**2-2*t['correlation']*t['predicted'])
    for r in v['runs']:
        if 'error' in r:
            require(r['error'],'Silent failure')
            continue
        d = r['diagnostic']
        require(d['linear']<1.e-8 and d['hedge']<1.e-7 and d['margin']>0 and d['neutral']==3
                and d['radius']<1.00002 and r['equation']<1.e-10,'Gate')
        require(r['support']<=0 or not r['breaches'],'Branch')
        for key in ('now','lag'):
            z = r[key]
            close(z['total'],z['schedule']+z['expected_gap']+z['unanticipated'])
            if not r['spec']['h']:
                close(z['expected_gap'],0.)
            if r['spec']['relative']=='output':
                close(z['expected_gap'],r['spec']['h']/.99*z['schedule'])
    return v


def run(base,out):
    folder = private_directory(out)
    sig = fingerprints(FILES)
    tape = np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['count'],PLAN['months']))
    entries,local = [],[]
    for i,case in enumerate(cases()):
        try:
            v,ir,witness = solve(case,tape)
            entries.append(dict(spec=case,**v))
            local.append(dict(case=i,kernel=json.dumps(ir.tolist()),witness=json.dumps(witness)))
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as err:
            entries.append(dict(spec=case,error=str(err)[:240]))
    record = validate(dict(plan=PLAN,sha256_lf=sig,market=pi.target(),observed=market(base),runs=entries))
    return finish(folder,record,{'loads.csv':local})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.out or not args.publish,'Need fresh results')
    require(bool(args.base)==bool(args.out),'Need both directories')
    r = run(args.base,args.out) if args.out else validate(read(OUT))
    if args.publish:
        write_json(OUT,r)
    for k,s in enumerate(r['runs']):
        print(k,s.get('error') or [round(s['now'][j],4) for j in ['total','schedule','expected_gap']])
