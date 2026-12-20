"""Which of three candidate margins changes the price-output correlation?

All eight tangent policies are solved separately under the same anchor.
The endpoint link to the frozen nonlinear panels is a check, not a substitution.
"""
import argparse
from itertools import product, permutations
from pathlib import Path

import numpy as np

from . import start_rigidity as sr, reserved_grid as rv, prepared_lines as pl, operating_markets as market
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

FILES = list(dict.fromkeys([*sr.FILES,sr.OUT,*rv.FILES,rv.OUT,*pl.FILES,*market.FILES,
                           market.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_line_factorial_20261220.json'
PLAN = dict(factors=['line_change','start_change','revision'],grid=[[0,4],[0,1],[0,1]],
            endpoints={'000':'R26','110':'O114','111':'R116'},horizon=69,
            windows=market.PLAN['windows'],reference=26,seed=sr.PLAN['seed'],signs=512,
            note='Same three factors at existing levels or exact nesting. All eight first-order '
                 'solutions. Six orders of introduction. Not isolated nonlinear causal effects.')
METRICS = ['P','K','R','now_Q','lag_Q','now_K','now_R','lag_K','lag_R','auto','sd_q']


def make(bits):
    line,start,rev = map(int,bits)
    return dict(list(sr.designs())[114],friction=4*line,project=start,known=[0,1,2] if rev else [])


def contributions(values):
    """Average transitions over all orders; keep all matched pair contrasts too."""
    effects = {k:[] for k in PLAN['factors']}
    for order in permutations(range(3)):
        z = list('000')
        for i in order:
            last = values[''.join(z)]
            z[i] = '1'
            effects[PLAN['factors'][i]].append(values[''.join(z)]-last)
    out = {}
    for i,(name,x) in enumerate(effects.items()):
        pairs = {k:float(values[k[:i]+'1'+k[i+1:]]-v) for k,v in values.items() if k[i]=='0'}
        avg = float(np.mean(x))
        close(avg,sum(v*(1/6 if k.count('1')==1 else 1/3) for k,v in pairs.items()),1.e-11)
        out[name] = dict(average=avg,pairs=pairs)
    close(values['111']-values['000'],sum(x['average'] for x in out.values()),1.e-11)
    return out


def stats(load,case,w):
    x,_ = pl.replay(load,case,[w[0],w[1]+1])
    a = pl.o.scaled(x)
    x = (x-x.mean(1,keepdims=True)).reshape(8,-1,3)
    p,l,q,k = x[:4]
    a.update(auto=float(np.sum(p*l)/np.sum(q*q)),sd_q=float(np.linalg.norm(q)/np.sqrt(w[1]-w[0])))
    for n,m in [('now',p),('lag',l)]:
        den = np.linalg.norm(m)*np.linalg.norm(q)
        for tag,b in [('K',k),('R',q-k)]:
            a[n+'_'+tag] = float(np.sum(m*b)/den)
        close(a[n+'_Q'],a[n+'_K']+a[n+'_R'],1.e-11)
        parts = np.sum(m*q,axis=0)/den
        close(a[n+'_Q'],sum(parts),1.e-11)
        for tag,v in zip(['demand','material','investment'],parts,strict=True):
            a[n+'_'+tag] = float(v)
    return {key:float(a[key]) for key in METRICS+[k+'_'+j for k in ['now','lag']
                       for j in ['demand','material','investment']]}


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and sorted(v['designs'])==[format(n,'03b') for n in range(8)],'Factorial')
    main = market.validate(read(market.OUT))
    for key,r in v['designs'].items():
        require(r['case']==make(key) and r['link']<1.e-9 and r['test']['linear']<1.e-8 and
                r['raw']['slope']<1.e-8,'Link')
        for w,z in r['stats'].items():
            if key in PLAN['endpoints']:
                other = main['cases'][PLAN['endpoints'][key]]['windows'][w]['pooled']
                for k in ['now_Q','lag_Q','P','K']:
                    close(z[k]+r['difference'][w][k],other[k],1.e-10)
    require(v['effects']==effects(v['designs']),'Recount')
    return v


def effects(data):
    return {w:{k:contributions({i:j['stats'][w][k] for i,j in data.items()})
                for k in data['000']['stats'][w]} for w in PLAN['windows']}


def run(out):
    private_directory(out)
    active = sr.validate(read(sr.OUT))
    base = rv.validate(read(rv.OUT))['cases'][PLAN['reference']]
    m,h,_ = rv.solve(base['design'])
    ref,_ = rv.bg.og.loadings(m,h)
    main = market.validate(read(market.OUT))
    tape = np.random.default_rng(PLAN['seed']).integers(16,size=(512,69))
    data,table = {},[]
    for z in product('01',repeat=3):
        bits = ''.join(z)
        case = make(bits)
        r,pulse = sr.trial(case,tape)
        link = 0.
        via = 'new nested cell'
        if bits=='000':
            via = 'R26 direct spot and output'
            link = float(abs(pulse[:,:2,:].transpose(0,2,1)-ref[:,:,:2]).max())
        if case in list(sr.designs()):
            idx = list(sr.designs()).index(case)
            saved = active['cases'][idx]['window']
            via = '52 number '+str(idx)
            for k in ['relative','effective','active','intensity','total']:
                link = max(link,abs(saved[k]-r['window'][k]))
        record = dict(case=case,via=via,link=link,test=r['test'],raw=r['raw'],floor=r['minimum'],
                      stats={},difference={})
        for w,calendar in PLAN['windows'].items():
            cur = stats(pulse,case,calendar)
            record['stats'][w] = cur
            if bits in PLAN['endpoints']:
                other = main['cases'][PLAN['endpoints'][bits]]['windows'][w]['pooled']
                record['difference'][w] = {k:other[k]-cur[k] for k in ['now_Q','lag_Q','P','K']}
            table.append(dict(bits=bits,calendar=w,**cur))
        data[bits] = record
        print(bits,link,record['stats']['three']['now_Q'],flush=True)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),designs=data,effects=effects(data))
    return finish(out,validate(v),{'factorial.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.out)
    if args.publish:
        write_json(OUT,result)
