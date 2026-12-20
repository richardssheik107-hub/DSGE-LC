"""Invert the inventory complementarity at a deterministic candidate anchor.

Compare the same amount of storage in two different delivery calendars. Do
not impose either total or free storage on the firm's choice equations.
"""
import argparse
from pathlib import Path

from scipy.optimize import brentq

from . import batch_custody as two
from .record import (VERIFY, require, close, fingerprints, check_hashes, read,
                     private_directory, finish, write_json)

one = two.grid
OUT = VERIFY/'lc_evidence_inventory_switch_20261220.json'
FILES = list(dict.fromkeys([*two.FILES,one.OUT,two.OUT,Path(__file__).resolve()]))
PLAN = dict(reference=68, short=26, long=20, match=['total','level'],
            bisect=13, root_tol=1.e-12, tolerance=1.e-10, grids=[90,45],
            note='Match storage/output or storage level separately, holding second and '
                 'toll shares at one half. An existence example conditional on the designs, '
                 'not a comparison at identical prices, capacity or orders. No new shocks.')


def rules(m):
    p = m.p
    return dict(a=p.inventory_survival,d=m.share,beta=float(p.beta),u=float(m.u),
                fixed=p.storage_linear,convex=p.storage_quadratic)


def invert(r,price,q,new):
    """Solve the scalar complementarity given endogenous price, q, new prebuild."""
    a,b,d = r['a'],r['beta'],r['d']
    require(0<a<=1 and 0<b<1 and 0<d<1 and min(q,price,r['u'])>0 and new>=0 and
            min(r['fixed'],r['convex'])>=0,'Admissible inputs')
    g = d+a*b*(1-d)
    h = a+d*(1-a)
    cost = (1-a*b)*price+r['fixed']
    benefit0 = g*r['u']*max(d*(q-new),0.)
    slope = r['convex']+g*r['u']*h
    free = max(0.,benefit0-cost)/slope
    rush = r['u']*max(d*(q-new)-h*free,0.)
    gap = cost+r['convex']*free-d*rush-a*b*(1-d)*rush
    require(gap>=-1.e-11 and abs(gap*free)<=1.e-11,'KKT')
    return dict(free=free/q,gap=gap,limit=1-cost/(g*r['u']*d*q),cost=cost,
                benefit0=benefit0,slope=slope,rush=rush)


def ledger(r,case,z):
    w = case['second']*case.get('early_second',0.)
    new = z['order']*(case['advance']*(1-w)/r['a']+w/r['a']**2)
    kept = z['order']*w/r['a']
    own = invert(r,z['spot'],z['q'],new)
    for k in ('free','gap'):
        close(own[k],z[k],1.e-10)
    share = (new+kept)/z['q']
    close(share+own['free'],z['total'],1.e-10)
    close(z['customer'],case['processing']*share,1.e-10)
    close(z['reserved'],(1-case['processing'])*share,1.e-10)
    return dict(**own,new=new/z['q'],old=kept/z['q'],total=z['total'],
                level=z['total']*z['q'],q=z['q'],price=z['spot'],order=z['order'],
                client=z['customer'],reserved=z['reserved'])


def tables():
    x = one.validate(read(one.OUT))
    y = two.validate(read(two.OUT))
    require(not x['failures'] and all('error' not in k for k in y['cases']),'Incomplete tables')
    return x['cases'],y['cases']


def boundaries(config,case,key,lo,hi):
    # Each endpoint is a re-solved stationary regime. Do not evaluate at the
    # switch itself: the original solver requires a strictly slack other side.
    def at(v):
        c = dict(case,**{key:v})
        m = two.Custody(**c) if 'early_second' in c else one.rv.Reserved(**c)
        require(rules(m)==config,'Cost schedule')
        stats = ledger(config,c,m.anchor_check)
        require((stats['free']>0)==m.interior,'Regime')
        return dict(x=v,inside=m.interior,**stats)
    left,right = at(lo),at(hi)
    require(left['inside'] and not right['inside'],'Bracket')
    for _ in range(PLAN['bisect']):
        trial = at((left['x']+right['x'])/2)
        if trial['inside']:
            left = trial
        else:
            right = trial
    return dict(case=case,key=key,left=left,right=right)


def match(config,target,case,key):
    def at(rho):
        m = two.Custody(**dict(case,early_second=rho))
        require(rules(m)==config,'Fixed technology')
        return ledger(config,dict(case,early_second=rho),m.anchor_check)[key]-target[key]
    root = brentq(at,0.,1.,xtol=PLAN['root_tol'])
    chosen = dict(case,early_second=root)
    v,_ = two.trial(chosen)
    z = ledger(config,chosen,v['anchor'])
    require(v['interior'] and z['free']>0,'Contrasting regime')
    close(z[key],target[key],PLAN['tolerance'])
    return dict(case=chosen,inventory=z,checks=v['test'],raw=v['raw'],
                minimum=v['support']['minimum'],now=v['now'],lag=v['lag'])


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['pairs'])==PLAN['match'],'Settings')
    x,y = tables()
    config = v['technology']
    for j,s in enumerate((x,y)):
        tag = 'case' if j else 'design'
        data = [ledger(config,r[tag],r['anchor']) for r in s]
        counts = v['grid'][j]
        require(len(data)==PLAN['grids'][j] and counts['positive']==sum(a['free']>0 for a in data)
                and counts['zero']==sum(a['free']==0 for a in data),'Counts')
        for a in data:
            require((a['free']>0)==(a['new']<a['limit']),'Inventory decision')
    a = x[PLAN['reference']]
    require(v['target']==ledger(config,a['design'],a['anchor']) and v['target']['free']==0.,
            'Anchor target')
    for k,r in v['pairs'].items():
        c = r['case']
        require(c==dict(y[PLAN['long']]['case'],early_second=c['early_second']) and
                0<=c['early_second']<=1 and r['raw']['derivative']<1.e-8 and
                r['raw']['stationary']<1.e-10 and r['checks']['linear']<1.e-8 and
                r['inventory']['free']>0,'Alternative')
        close(r['inventory'][k],v['target'][k],1.e-10)
    require(len(v['brackets'])==6,'Brackets')
    for br in v['brackets']:
        l,h = br['left'],br['right']
        require(l['free']>0 and h['free']==0 and h['gap']>0 and l['x']<h['x']
                and h['x']-l['x']<=.25/2**PLAN['bisect'],'Crossing')
    return v

def run(out):
    private_directory(out)
    x,y = tables()
    config = rules(one.rv.Reserved(**x[PLAN['short']]['design']))
    rows,counts = [],[]
    for j,table in enumerate([x,y]):
        tag = 'case' if j else 'design'
        stats = [ledger(config,a[tag],a['anchor']) for a in table]
        pos = int(sum(s['free']>0 for s in stats))
        counts.append(dict(positive=pos,zero=len(stats)-pos))
        rows.extend(dict(calendar=j+1,id=i,**v) for i,v in enumerate(stats))
    a = x[PLAN['reference']]
    target = ledger(config,a['design'],a['anchor'])
    case = y[PLAN['long']]['case']
    for key in ['processing','second','notice','routing']:
        require(a['design'][key]==case[key],'Matching calendar')
    pairs = {k:match(config,target,case,k) for k in PLAN['match']}
    brackets = []
    for tau in (0.,.5,1.):
        c = dict(a['design'],processing=tau)
        brackets.append(boundaries(config,c,'advance',.5,.75))
    for i,j in [(13,14),(27,28),(41,42)]:
        c = y[i]['case']
        upper = y[j]['case']['early_second']
        require(y[j]['case']==dict(c,early_second=upper),'Only shift early completion')
        brackets.append(boundaries(config,c,'early_second',c['early_second'],upper))
    report = dict(plan=PLAN,technology=config,sha256_lf=fingerprints(FILES),target=target,
                  grid=counts,brackets=brackets,pairs=pairs)
    return finish(out,validate(report),{'ledger.csv':rows})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',required=True,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.out)
    if args.publish:
        write_json(OUT,result)
