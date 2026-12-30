"""#963. Stock and dispatch along the one saved delay tangent. No direction or tree solves."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from . import dispatch_timing_signal as prior
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_timing_gate_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [*prior.FILES, prior.PUBLIC, REG, Path(__file__).resolve(),
         ROOT/'tests/test_lc_dispatch_timing_gate.py']
DAYS = ('2026-01','2025-10')
TOL, THETA, SURV, ADV, LATE, HELD = 1.e-10, .5, .99, .25, .25, .09375
FLOW = ('output','gate','flex','pick')
COLUMNS = (*FLOW,'stock','previous','net','cumulative','free','reserve','held',
           'log_stock','log_previous','log_growth','log_cumulative','log_output',
           'log_gate','log_flex','log_pick','log_q_previous','log_q_growth',
           'log_gate_ratio','log_flex_ratio','demand')
SIGN = np.r_[-np.ones(4),np.ones(4)]
seal = prior.seal


def signature():
    p = read(REG)
    require(p['id'] == 963 and tuple(p['sample']) == DAYS == prior.ref.NEW and p['parents_each'] == 8
            and [p[k] for k in ('theta','survival','advance','late','held','tolerance')]
            == [THETA,SURV,ADV,LATE,HELD,TOL], 'Frozen #961 rules')
    return seal(fingerprints(FILES))


def same(x,y):
    require(np.shape(x)==np.shape(y) and np.allclose(x,y,rtol=0.,atol=TOL),
            'Address, signal or material balance mismatch')


def stocks(x):
    """Opening free, advance reserve, prior held and current contractual pickup.

    Each expression is linear, so this also evaluates a signed state differential.
    """
    due,last = x[:,19],x[:,5]
    old = HELD*(due-(1.-LATE)*last)/LATE
    return x[:,18],ADV*due/SURV,old,due-HELD*last+SURV*old


def amounts(x,next_state):
    free0,res0,old,pick = stocks(x)
    free,reserve,held,_ = stocks(next_state)
    previous = free0+res0+old
    output = next_state[:,4]
    # Recover flexible dispatch from the separate free-goods and batch accounts.
    flex = output+SURV*free0-free-reserve-(1.-ADV)*x[:,19]
    gate = flex+pick
    stock = free+reserve+held
    same(stock-SURV*previous,output-gate)
    same(held,HELD*x[:,5])
    same(next_state[:,19],(1.-LATE)*next_state[:,5]+LATE*x[:,5])
    return dict(output=output,gate=gate,flex=flex,pick=pick,stock=stock,previous=previous,
                free=free,reserve=reserve,held=held,q_previous=x[:,4],order=next_state[:,5])


def following(a):
    """Each production and inventory decision is inherited by eight children."""
    kept = a[::8][:,[4,5,18,19]]
    same(np.repeat(kept,8,axis=0),a[:,[4,5,18,19]])
    return a[::8]


def log_effects(level,change):
    keys = (*FLOW,'stock','previous','q_previous','order')
    require(all((level[k]>0.).all() for k in keys),'Positive log inputs')
    d = {k:change[k]/level[k] for k in keys}
    return np.column_stack([d['output']-d['q_previous'], d['stock']-d['previous'],
                            d['gate']-d['q_previous'], d['flex']-d['q_previous'],
                            d['order']-d['q_previous'], d['pick']])


def signal(x,dx):
    u = x[1][:,0]-x[1][:,23]
    same(u,u[-1]*SIGN)
    require(u[-1]>0.,'First child sign order')
    same(dx[0],np.zeros_like(dx[0]))
    # A delayed part is removed at first arrival, added back once the next month.
    for j in range(1,5):
        before = np.repeat(dx[j-1][:,0],8)
        injection = np.repeat(u,8**(j-1)) * (-1 if j==1 else int(j==2))
        same(dx[j][:,0],.8*before+injection)
        same(dx[j][:,23],np.zeros(8) if j==1 else dx[j][:,0])
        same(dx[j][:,24],np.zeros(8**j))


def path(x,dx,dv,r,checks):
    signal(x,dx)
    result = []
    for j in range(4):
        y,dy = following(x[j+1]),following(dx[j+1])
        a,d = amounts(x[j],y),amounts(dx[j],dy)
        same(d['output'],a['output']*dv[j][:,0])
        same(d['order'],a['order']*dv[j][:,2])
        if j == 0:
            unit = a['output'][0]
            initial = d['stock'][0]
            first_log = initial/a['stock'][0]
            cumul = np.zeros(1)
            growth = np.zeros(1)
        else:
            for key,old in [('previous','stock'),('q_previous','output')]:
                same(a[key],np.repeat(last[old],8))
                same(d[key],np.repeat(diff[old],8))
            ratios = log_effects(a,d)
            if j <= 2:
                data = checks[j-1]
                same(data[:,[10,11,12,13,14]],np.column_stack(
                    [a[k] for k in ('output','stock','q_previous','previous','pick')]))
                same(data[:,[7,8,9]],np.log(np.column_stack(
                    [a[k]/a['q_previous'] for k in ('gate','flex','order')])))
            if j == 1:
                base = np.log(np.column_stack([a[k]/a['q_previous'] for k in ('output','gate','flex','order')]))
                same(base,np.asarray(r['base'])[:,[1,5,6,7]])
                same(np.log(a['stock']/a['previous']),np.asarray(r['base'])[:,2])
                same(np.log(a['pick']),np.asarray(r['base'])[:,20])
                same(ratios,np.asarray(r['delay'])[:,[1,2,5,6,7,20]])
            net = d['output']-d['gate']
            cumul = SURV*np.repeat(cumul,8)+net
            growth = np.repeat(growth,8)+ratios[:,1]
            same(cumul,d['stock']-SURV**j*initial)
            same(growth,d['stock']/a['stock']-first_log)
            levels = [d[k] for k in (*FLOW,'stock','previous')]+[net,cumul,d['free'],d['reserve'],d['held']]
            logs = [d[k]/a[k] for k in ('stock','previous')]+[ratios[:,1],growth]
            logs += [d[k]/a[k] for k in (*FLOW,'q_previous')]+[ratios[:,k] for k in (0,2,3)]
            block = np.column_stack([np.column_stack(levels)/unit,np.column_stack(logs),dx[j][:,0]])
            require(block.shape==(8**j,len(COLUMNS)) and np.isfinite(block).all(),'All descendants')
            result.append(100*THETA*block)
        last,diff = a,d
    return result


def split(values):
    """First-sign contrast, controlling for every other innovation on the same path."""
    require(values.ndim==3 and values.shape[0]==8 and values.shape[1] in (8,64,512)
            and values.shape[2]==len(COLUMNS) and np.isfinite(values).all(),'Eight complete roots')
    pair = values.reshape(8,2,-1,len(COLUMNS))
    delta = .5*(pair[:,1]-pair[:,0])
    pulse = delta.mean((0,1))
    sign = np.repeat(SIGN,values.shape[1]//8)
    same(pulse,(values*sign[None,:,None]).mean((0,1)))
    parent = values.mean(1)
    within = values-parent[:,None,:]
    between = parent-parent.mean(0)
    same((within**2).mean((0,1))+(between**2).mean(0),values.var((0,1)))
    current = values.reshape(-1,8,len(COLUMNS))
    mid = current.mean(1)
    siblings = current-mid[:,None,:]
    rest = mid-mid.mean(0)
    same((siblings**2).mean((0,1))+(rest**2).mean(0),values.var((0,1)))
    same(siblings[:,:,3],np.zeros(siblings.shape[:2]))
    same(siblings[:,:,1],siblings[:,:,2])
    def row(v):
        return {k:float(x) for k,x in zip(COLUMNS,v,strict=True)}
    def spread(v):
        return {k:float(np.sqrt(np.mean(v[...,COLUMNS.index(k)]**2))) for k in (*FLOW,'stock')}
    return dict(n=int(values.shape[0]*values.shape[1]),contrast=row(pulse),mean=row(parent.mean(0)),
                within=spread(within),between=spread(between),siblings=spread(siblings),other_parents=spread(rest),
                positive_stock=int((delta[:,:,COLUMNS.index('stock')]>0.).sum()))

def replay(lab,ed):
    ref = prior.ref
    home = prior.folder(lab)
    certificate = read(prior.PUBLIC)
    require(not prior.verify(certificate)['expand'], 'Preserve #961 stop')
    source = ref.signature()
    panels,proof = prior.old.b.s.load(lab,ed,'quote')
    require(proof==read(prior.old.b.PUBLIC)['quote'],'Original #956 physical layers')
    hashes,result = [],{}
    for day in DAYS:
        lanes = []
        for k in range(8):
            label = f'{day}_{k}'
            file = home/(label+ed+'.json')
            r = read(file)
            signed,stamp = ref.sealed(lab,day,k,source)
            stored = home/(label+'.npz')
            baseline = ref.folder(lab)/day/f'pair{k}'
            archive = baseline/'tree.npz'
            require(signed['numerical'] and signed['check']['support'] and r['source']==stamp
                    and r['code']==certificate['code'] and (r['day'],r['lane'])==(day,k)
                    and digest(archive)==read(baseline/'trial.json')['sha']
                    and digest(stored)==r['sha'] and read(home/(label+'A.json'))==r,
                    'Unchanged #875 solution and #961 tangent')
            hashes.append(digest(home/(label+'A.json')))
            with np.load(stored,allow_pickle=False) as direction, np.load(archive,allow_pickle=False) as tree:
                x = [tree[f'x{i}'] for i in range(5)]
                dx = [direction[f'x{i}'][0] for i in range(5)]
                dv = [direction[f'v{i}'][0] for i in range(4)]
            checks = [panels[tag+day][n*k:n*(k+1)] for tag,n in [('first',8),('second',64)]]
            lanes.append(path(x,dx,dv,r,checks))
        result[day] = [split(np.stack(v)) for v in zip(*lanes,strict=True)]
    require(seal(hashes)==certificate['proof'],'All 16 signed directions in original order')
    return result


def build(lab):
    a,b = (replay(lab.resolve(),ed) for ed in 'AB')
    require(a==b,'Matching paired archive replays')
    body = dict(id=963,source=signature(),prior=read(prior.PUBLIC)['proof'],pairs=16,editions=2,
                theta=THETA,solves=0,results=a)
    return dict(body,sha=seal(body))


def verify(z):
    require(set(z)=={'id','source','prior','pairs','editions','theta','solves','results','sha'}
            and z['id']==963 and z['source']==signature() and z['prior']==read(prior.PUBLIC)['proof']
            and (z['pairs'],z['editions'],z['theta'],z['solves'])==(16,2,THETA,0)
            and z['sha']==seal({k:v for k,v in z.items() if k!='sha'}) and tuple(z['results'])==DAYS,
            'Paired, aggregate-only, frozen release')
    for day,rows in z['results'].items():
        require(len(rows)==3,'All three decision dates')
        for i,row in enumerate(rows):
            require(set(row)=={'n','mean','contrast','within','between','siblings','other_parents','positive_stock'}
                    and row['n']==8**(i+2) and 0<=row['positive_stock']<=row['n']//2,
                    'Original pairing, no selected dates')
            for kind in ('within','between','siblings','other_parents'):
                require(set(row[kind])==set((*FLOW,'stock')) and
                        all(np.isfinite(v) and v>=0. for v in row[kind].values()),'Finite dispersion')
            same(row['siblings']['pick'],0.)
            same(row['siblings']['gate'],row['siblings']['flex'])
            for k in (*FLOW,'stock'):
                same(row['within'][k]**2+row['between'][k]**2,
                     row['siblings'][k]**2+row['other_parents'][k]**2)
            for name in ('mean','contrast'):
                s = row[name]
                require(set(s)==set(COLUMNS) and np.isfinite(list(s.values())).all(),'Finite moments')
                same(s['gate'],s['flex']+s['pick'])
                same(s['stock'],s['free']+s['reserve']+s['held'])
                same(s['net'],s['output']-s['gate'])
                same(s['net'],s['stock']-SURV*s['previous'])
                same(s['log_growth'],s['log_stock']-s['log_previous'])
                for k,y in [('log_q_growth','log_output'),('log_gate_ratio','log_gate'),('log_flex_ratio','log_flex')]:
                    same(s[k],s[y]-s['log_q_previous'])
                if i:
                    last = rows[i-1][name]
                    same(s['previous'],last['stock'])
                    same(s['cumulative'],SURV*last['cumulative']+s['net'])
                    same(s['log_cumulative'],last['log_cumulative']+s['log_growth'])
                else:
                    same(s['cumulative'],s['net'])
                    same(s['log_cumulative'],s['log_growth'])
        x = rows[0]
        same(x['within']['pick'],0.)
        same(x['within']['gate'],x['within']['flex'])
        for k in ('pick','previous','log_previous','log_q_previous'):
            same(x['contrast'][k],0.)
        saved = read(prior.PUBLIC)['results'][day]['signal']
        for i,k in [(1,'log_q_growth'),(2,'log_growth'),(5,'log_gate_ratio'),(6,'log_flex_ratio'),(20,'log_pick')]:
            same(x['contrast'][k],100*THETA*saved[i])
    return True


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Both signed editions required')
    report = build(args.lab) if args.lab else read(PUBLIC)
    verify(report)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,report)
    require(report==read(PUBLIC),'Match public record')
    print(report['id'],report['pairs'],report['solves'])
