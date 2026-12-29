"""#888. Real debt price and seller inventory FOC, unchanged physical quantities."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_industry_bond_scale as scale, dispatch_industry_spot_leg as spot
from .record import ROOT, VERIFY, read, require, fingerprints, digest

REG = ROOT/'references/lc_evidence_dispatch_industry_funded_storage_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*scale.FILES,scale.PUBLIC,spot.PUBLIC,*spot.move.FILES,
                            REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_funded_storage.py']))
T,EPS,BAND = 1.e-8,spot.move.EPS,spot.move.BAND


def code():
    require(read(REG)['id']==888 and BAND==.01 and EPS==1.e-10,'Original criterion')
    return scale.move.issue.basis.canonical(fingerprints(FILES))


def reached(lo,hi,b):
    """Work in positive gross F/P units including a nonpositive lower endpoint."""
    require(np.all(lo<=hi) and np.isfinite(b),'Ordered endpoints')
    l,h = np.maximum(np.exp(b-BAND),lo),np.minimum(np.exp(b+BAND),hi)
    joint = l<=h
    if b>EPS:
        return joint & (h>np.exp(EPS))
    if b<-EPS:
        return joint & (l<np.exp(-EPS))
    return joint & (l<=np.exp(EPS)) & (h>=np.exp(-EPS))


def parts(r):
    p,F,I,q = (r[k+'1'] for k in ('P','F','free','bond'))
    m = r['prob2']*r['M2'][:,:,:,1]
    mass = m.sum(-1)
    def mean(key):
        return (m*r[key+'2']).sum(-1)/mass
    a,d,k = (r[name][:,None] for name in ('loss','share','k_stock'))
    spotval = mean('P')
    gap = (F-spotval)/p
    cost = r['storage_linear'][:,None]+r['storage_quadratic'][:,None]*I
    net = cost+k*(I-r['free_prev1'])-d*r['U1']
    services = (1.-d)*mean('U')+k/a*(mean('free')-I)
    g = p+net-mass*a*(spotval+services)
    holding = (p+net-g)/(a*p)
    service = -services/p
    err = float(np.max(abs(holding/mass+gap+service-F/p)))
    require(np.max(abs(mass-q))<=T and np.all(I>=-T) and np.all(g>=-T) and
            np.max(abs(I*g))<=T and np.all(holding>0.) and err<1.e-11,'Inventory and common price')
    require(np.min(F-spotval)>=-T and np.all(r['volume'][:,None]-r['h1'][:,:,0]>T),
            'Producer not at long cap, normalized valuation not above quote')
    return holding,service,gap,g,I,mass,err


def bounds(parts_,p,q0,q1):
    A,B,W,g,I,m,_ = parts_
    require(0.<q0<q1,'External scale')
    # Keep realized dual g under a pure scale change. In the wider check
    # retain it only at positive stock, allow zero stock any nonnegative dual.
    low = A/q1+B+W
    high = A/q0+B+W
    weak = np.where(I>T,A/q1+B-T/p,0.)
    return low,high,weak

def masks(y,x,low,high,weak):
    require(x.shape[1]==6 and len(y)==6,'Contemporaneous basis in column four')
    same = (spot.sign(x[:,:4])==spot.sign(y[:4])) & (abs(x[:,:4]-y[:4])<=BAND)
    physical = same[:,:3].all(1)
    E = reached(low.ravel(),high.ravel(),y[3])
    W = reached(weak.ravel(),np.inf,y[3])
    D = same[:,3]
    require(np.all(W|~E),'Wider range')
    return dict(original=D,scale=E,wider=W,new=E & ~D,lost=D & ~E,
                raw=physical & D,scaled=physical & E,widened=physical & W,
                physical=physical,quantities=same[:,1:3].all(1))


def summary(rows,mark):
    merged = {}
    for k in rows[0]['marks'][mark]:
        a = [np.asarray(row['marks'][mark][k]) for row in rows]
        merged[k] = dict(addresses=sum(int(x.sum()) for x in a),
                         windows=sum(int(x.any()) for x in a),
                         equal=float(np.mean([x.mean() for x in a])))
    return merged


def compute(lab,ed):
    signed = code()
    root = lab/'夜间_20261229'
    bond = root/'债券外核'/f'scale887{ed}.json'
    legs = root/'同码现货'/f'rows{ed}.json'
    old = read(scale.PUBLIC)
    scale.verify(old)
    require(digest(bond)==old['private'] and digest(legs)==read(spot.PUBLIC)['private'],
            'Matched D archives')
    curve,market = read(bond),read(legs)
    lo,hi = 1.+np.array(old['cpi'])/100.
    results = []
    for t,r in scale.resource.load(lab,ed):
        item = curve[t]
        x = np.asarray(market[t]['model'])
        p = r['P1']
        require(np.array_equal(item['q'],r['bond1']) and
                np.max(abs(np.log(r['F1']/p).ravel()-x[:,3]))<EPS and
                np.max(abs(np.log(r['Q1']/r['parent_Q'][:,None]).ravel()-x[:,1]))<EPS,
                'Same debt, output, price, order')
        pieces = parts(r)
        A,B,W,g,I,m,err = pieces
        qN = item['qN'][0]
        low,high,weak = bounds(pieces,p,lo*qN,hi*qN)
        marks = {}
        for key in spot.MARKS:
            y = np.asarray(market[t]['actual'][key])
            z = masks(y,x,low,high,weak)
            marks[key] = {k:v.tolist() for k,v in z.items()}
        results.append(dict(t=t,err=err,zero=int((I<=T).sum()),marks=marks,
                            terms=[v.tolist() for v in (A,B,W,g,I,m,low,high,weak)]))
    require(len(results)==20 and code()==signed,'All dates')
    output = root/'债券外核'/f'funded888{ed}.json'
    scale.save(output,results)
    return dict(id=888,code=signed,detail=digest(output),peak=max(v['err'] for v in results),
                zero=sum(v['zero'] for v in results),marks={k:summary(results,k) for k in spot.MARKS})

def verify(x):
    require(x['id']==888 and x['code']==code() and len(bytes.fromhex(x['detail']))==32
            and 0<=x['zero']<=1728 and 0<=x['peak']<1.e-11 and set(x['marks'])==set(spot.MARKS),
            'Aggregate review')
    for v in x['marks'].values():
        for a in v.values():
            require(0<=a['windows']<=20 and a['windows']<=a['addresses']<=1728
                    and 0.<=a['equal']<=1.,'Valid counts')
        for k in ('addresses','windows','equal'):
            require(v['scale'][k]<=v['wider'][k] and
                    v['scaled'][k]<=v['widened'][k]<=v['physical'][k]<=v['quantities'][k],
                    'Nested relaxations')
        require(v['scale']['addresses']==v['original']['addresses']+v['new']['addresses']
                -v['lost']['addresses'],'Net change')
    return x['marks']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Publish only signed double replay')
    if a.lab:
        require(not a.lab.is_relative_to(ROOT),'Private outside repository')
        x = compute(a.lab,'A')
        require(x==compute(a.lab,'B'),'Identical D and date clocks')
        print(verify(x))
        if a.publish:
            scale.save(PUBLIC,x)
    else:
        print(verify(read(PUBLIC)))
