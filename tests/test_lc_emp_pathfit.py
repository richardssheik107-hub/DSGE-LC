"""Replay #346 by state recursion and its adjoint, without any SVD or refits."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_pathfit as m
from scripts.lc_evidence.record import digest, months, read, require, rows

WINDOW = {'prior':22, 'extended':26}
QUOTES = [['original','close'], ['wind','close'], ['original','settle'], ['wind','settle']]
LIMITS = [1,10,100,1000]
FAMILY = ['common'] + ['slots']*12 + ['arrivals']*12 + ['both']*12
COLUMNS = {'spot':[0], 'volume':[1], 'routes':[1,4,5], 'physical':[1,2,4,5],
           'contract':[0,3], 'market':[0,1,2,3], 'joint':list(range(6))}
STORED = {'x'+str(k):[k] for k in range(6)}
STORED.update({k:v for k,v in COLUMNS.items() if len(v)>1})
EPS = 1.e-6
BURN = 20


def close(x, y, tol=2.e-9):
    require(np.all(np.abs(np.array(x)-y)<tol), 'Numerical mismatch')


def public(cert):
    m.validate(cert)
    plan = cert['plan']
    require(plan['blocks']==COLUMNS and plan['factors']==LIMITS and cert['sources']==QUOTES
            and plan['weights']==[0,.5,1] and m.BURN==BURN and plan['day']==10
            and m.S.KEYS==FAMILY and plan['checks']['gap']==EPS, 'Fixed specification')
    require(len(set(cert['archives']))==37 and all(len(bytes.fromhex(h))==32
            for h in cert['archives']) and 0<=cert['gap']<EPS, 'Frozen archives')
    index = {(r['key'],r['group'],r['factor']):r for r in cert['results']}
    require(set(index)==set(product(WINDOW,COLUMNS,LIMITS)), 'Coverage')
    for (key,name,f), r in index.items():
        require(0<=r['case']<37 and 0<=r['index']<37 and r['inv'] in range(3)
                and r['source'] in range(4) and set(r['families'])==set(FAMILY)
                and r['primary_penalty']>=0. and 0<=r['separate_here']<=r['floor']+EPS, 'Candidate identity')
        close(r['families'][FAMILY[r['case']]],r['primary'])
        close(r['primary']**2,r['separate']**2+r['primary_penalty']**2)
        if f>1:
            prev = index[key,name,f//10]
            require(r['floor']<=prev['floor']+EPS and all(v<=prev['families'][k]+EPS
                    for k,v in r['families'].items()), 'Expanding feasible sets')
        if len(COLUMNS[name])==1:
            close(r['floor'],r['separate_here'])
            close(r['primary'],r['separate'])
    return index


def empirical(data, n):
    dated = [r for r in data if int(r['rank'])==10][:n]
    require([r['month'] for r in dated]==months('2024-05','2026-06')[:n], 'Monthly sequence')
    def col(k):
        return np.array([float(r[k]) for r in dated])
    a,b,c = map(col, ('sc','mica','salt'))
    values = []
    for name, q in QUOTES:
        p = col('spot' if name=='original' else 'p216_lc_battery_wind')
        u = np.diff(np.log(np.stack([p/col('cpi'),a+b+c,col('mysteel'),a/(b+c),b/c],1)),axis=0)
        x = np.column_stack([u[:,:3], np.log(col(q)/p)[1:], u[:,3:]])
        values.append(x-x.mean(0))
    sd = np.std(values[0],axis=0)
    require(np.isfinite(sd).all() and sd.min()>0., 'Positive reference scale')
    return np.stack(values)/sd,sd


def operators(z, inv):
    obs = dict(zip(z['names'], z['M'], strict=True))
    C = np.stack([obs['spot'],obs['q'],obs[('free','main','gross')[inv]],
                  obs['forward']-obs['spot'],obs['sc']-obs['rest'],obs['mica']-obs['salt']])
    return z['T'], z['W'][:,np.arange(z['W'].shape[1])!=3], C


def forward(op, a, sd):
    """Each row is a complete monthly history. The first observed level follows 20 burn months."""
    T,W,C = op
    state = np.zeros((len(a),len(T)))
    levels = []
    for t, news in enumerate(a.transpose(1,0,2)):
        state = state@T.T + news@W.T
        if t>=BURN:
            levels.append(state@C.T)
    logs = np.stack(levels,1)
    y = np.diff(logs,axis=1)
    y[:,:,3] = logs[:,1:,3]
    return (y-y.mean(1,keepdims=True))/sd


def backward(op, d, sd):
    """Push any saved dual through scale, mean, difference, observation and state adjoints."""
    T,W,C = op
    q = (d-d.mean(1,keepdims=True))/sd
    obs = np.zeros((len(q),q.shape[1]+1,6))
    obs[:,1:] = q
    obs[:,:-1] -= q
    obs[:,:-1,3] += q[:,:,3]
    state = np.zeros((len(q),len(T)))
    out = []
    for t in reversed(range(BURN+obs.shape[1])):
        if t>=BURN:
            state += obs[:,t-BURN]@C
        out.append(state@W)
        state = state@T
    return np.stack(out[::-1],1)


def norm(a):
    return np.sqrt(np.sum(a*a,axis=(1,2)))


def replay(op, arrays, data):
    x,sd = data
    h = len(x[0])+1+BURN
    dim = h*op[1].shape[1]
    params,duals,fields = [],[],[]
    for name,ids in STORED.items():
        raw = arrays[name]
        require(raw.shape==(16,dim+len(x[0])*len(ids)), 'Saved primal and dual lengths')
        params.append(raw[:,:dim].reshape(16,h,-1))
        d = np.zeros((16,len(x[0]),6))
        d[:,:,ids] = raw[:,dim:].reshape(16,len(x[0]),len(ids))
        duals.append(d)
        fields.append(np.isin(np.arange(6),ids))
    a,d = np.concatenate(params),np.concatenate(duals)
    active = np.repeat(fields,16,axis=0)[:,None,:]
    scale = np.sqrt(active.sum(2).ravel()*len(x[0]))
    radius = np.tile(LIMITS,4*len(arrays))*np.sqrt(dim)
    y = np.tile(np.repeat(x,4,axis=0),(len(arrays),1,1))
    require(np.max(norm(d))<=1.+1.e-12 and np.max(norm(a)-radius)<1.e-9, 'Feasible bounds')
    fit = forward(op,a,sd)
    grad = backward(op,d,sd)
    close(np.sum(grad*a,(1,2)),np.sum(fit*d,(1,2)))
    intercept = np.sum(d*y,(1,2))
    slope = norm(grad)
    lower = np.maximum(0.,intercept-radius*slope)/scale
    upper = norm((y-fit)*active)/scale
    gap = upper-lower
    require(gap.min()>-1.e-9 and gap.max()<EPS,'Unrestricted primal-dual gap')
    # Necessary innovation RMS to reach a residual of EPS or less, from the saved directions.
    needed = np.divide(np.maximum(0.,intercept-EPS*scale),slope*np.sqrt(dim),
                       out=np.zeros_like(slope),where=slope>0.)
    used = norm(a)/np.sqrt(dim)
    bracket = np.stack((upper,gap,used,needed),axis=1).reshape(len(STORED),4,4,4)
    return dict(zip(STORED,bracket,strict=True))


def compare(stored, ledger, i, key, inv):
    error = 0.
    for group, fields in COLUMNS.items():
        key0 = 'x'+str(fields[0]) if len(fields)==1 else group
        for src, j in product(range(4),range(4)):
            factor = LIMITS[j]
            data = stored[key0][src,j]
            separate = np.sqrt(np.mean([stored['x'+str(k)][src,j,0]**2 for k in fields]))
            rms,gap,use,_ = data
            penalty = np.sqrt(max(0.,rms**2-separate**2))
            require(rms+EPS>=separate, 'Individual relaxation')
            row = ledger[key,group,factor][i,inv,src]
            expect = np.array([rms,gap,use,separate,penalty])
            close(expect,row)
            error = max(error,max(abs(expect-row)))
    return error


def summary(spec, ledger):
    for k, r in spec.items():
        block = ledger[k]
        require(len(block)==444,'Complete membership')
        main = np.array([block[i,1,0] for i in range(37)])
        a,b = main[r['case']],block[r['index'],r['inv'],r['source']]
        close(a[[0,3,4]],[r['primary'],r['separate'],r['primary_penalty']],1.e-13)
        close(b[[0,3]],[r['floor'],r['separate_here']],1.e-13)
        close(a[0],main[:,0].min(),1.e-13)
        close(b[0],min(t[0] for t in block.values()),1.e-13)
        for family,best in r['families'].items():
            close(main[np.array(FAMILY)==family,0].min(),best,1.e-13)


def local(folder, join, run):
    cert = read(m.OUT)
    spec = public(cert)
    require(cert==read(run/'audit.json'), 'Same run')
    supply = m.S.validate(read(m.S.OUT))['records']
    market = rows(join/'clocks.csv',read(m.src.layer.OUT)['local_sha256']['clocks.csv'])
    data = {key:empirical(market,n) for key,n in WINDOW.items()}
    table = rows(run/'fits.csv',cert['local_sha256']['fits.csv'])
    ledger = {k:{} for k in spec}
    for row in table:
        k = row['key'],row['group'],int(row['factor'])
        idx = tuple(int(row[a]) for a in ('i','inv','source'))
        ledger[k][idx] = np.array([float(row[c]) for c in ('rms','gap','use','separate','penalty')])
    require(len(table)==cert['count']==24864,'Rows')
    summary(spec, ledger)
    close(max(t[1] for block in ledger.values() for t in block.values()),cert['gap'],1.e-15)
    # Post-check at the same candidate and the same quoted history: both blocks
    # can be matched with a much smaller total norm when allowed different news.
    for key in WINDOW:
        selected = spec[key,'joint',100]
        require((selected['case'],selected['index'],selected['inv'],selected['source'])
                ==(36,36,0,3), 'Common 100x winner')
        for inv,src in [(1,0),(0,3)]:
            r = [ledger[key,g,100][36,inv,src] for g in ('physical','contract','joint')]
            norm2 = np.hypot(r[0][2],r[1][2])
            require(max(r[0][0],r[1][0])<1.e-13 and norm2<26. and r[2][0]>.29
                    and ledger[key,'joint',10][36,inv,src][3]<1.e-13, 'Partition check')
            print(key,inv,src,'RMS inputs for physical / contract / total, joint residual',
                  r[0][2],r[1][2],norm2,r[2][0])
    stats = np.zeros(4)
    energy = {key:np.full((2,2),np.inf) for key in WINDOW}
    count = 0
    for i, signature in enumerate(cert['archives']):
        meta,z = m.S.sp.load(folder,i)
        require(meta['artifact']==supply[i]['artifact'], 'Fixed policy')
        ghost = z['W'][:,3]
        for t in range(46):
            require(np.max(abs(z['M']@ghost))<1.e-12,'Zero collateral contribution')
            ghost = z['T']@ghost
        file = run/f'fit{i:02}.npz'
        require(digest(file)==signature, 'Primal and dual archive')
        with np.load(file,allow_pickle=False) as ar:
            require(len(ar.files)==70,'Complete arrays')
            for key, (x,sd) in data.items():
                err = max(abs(x-ar[key+'_panel']).max(),abs(sd-ar[key+'_sd']).max())
                require(err<1.e-11, 'Raw panel')
                for inv in range(3):
                    arrays = {k:ar[f'{key}_{inv}_{k}'] for k in STORED}
                    fit = replay(operators(z,inv),arrays,(x,sd))
                    mismatch = compare(fit,ledger,i,key,inv)
                    a = np.stack(list(fit.values()))
                    count += a.size//4
                    stats = np.maximum(stats,[err,mismatch,a[...,1].max(),-a[...,1].min()])
                    for src,v in enumerate(fit['joint']):
                        lower = v[:,3].max()
                        upper = np.min(np.where(v[:,0]<=EPS,v[:,2],np.inf))
                        require(lower<=upper+1.e-7,'Energy bounds')
                        for rank in ([0,1] if (src,inv)==(0,1) else [1]):
                            energy[key][rank] = np.minimum(energy[key][rank],[lower,upper])
    require(count==39072,'All certificates including singletons')
    print('replays, private rows, panel / ledger error, max gap, max negative gap',
          count,len(table),stats)
    for k,val in energy.items():
        print(k,'innovation RMS necessary / feasible, main then most permissive',val)


class Pathfit(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(len(public(read(m.OUT))),56)

    def test_tamper(self):
        source = read(m.OUT)
        for field,value in [('source',4), ('primary_penalty',-2), ('separate_here',2)]:
            cert = deepcopy(source)
            cert['results'][0][field] = value
            with self.assertRaises(ValueError):
                public(cert)

    def test_forward_backward(self):
        rng = np.random.default_rng(346)
        t = np.diag(np.array([.3,.5,.7,.97]))
        w = np.eye(4)
        h = rng.normal(size=(17,4))
        h[:,3] = 0.
        z = dict(T=t,W=w,M=h,names=m.S.sp.OBS)
        sd = np.arange(1.,7.)
        a = rng.normal(size=(5,27,3))
        d = rng.normal(size=(5,6,6))
        for inv in range(3):
            op = operators(z,inv)
            A = m.map_response(z,7,inv,sd).reshape(36,-1)
            y = forward(op,a,sd)
            g = backward(op,d,sd)
            close(y.reshape(5,-1),a.reshape(5,-1)@A.T,1.e-12)
            close(g.reshape(5,-1),d.reshape(5,-1)@A,1.e-12)
            close(np.sum(g*a,(1,2)),np.sum(y*d,(1,2)),1.e-12)

    def test_analytic_dual(self):
        A = np.array([[1.,0.],[0.,0.]])
        y = np.array([[2.,1.],[1.,0.]])
        for row,f,rms,gap,a,d in m.best(A,y):
            expected = np.hypot(max(0.,y[row,0]-f*np.sqrt(2)),y[row,1])/np.sqrt(2)
            self.assertLessEqual(np.linalg.norm(a),f*np.sqrt(2)+1.e-12)
            self.assertLessEqual(np.linalg.norm(d),1.+1.e-12)
            self.assertAlmostEqual(rms,expected,places=12)
            self.assertLess(abs(gap),1.e-12)

    def test_primal_tamper(self):
        R = np.random.default_rng(347)
        op = np.eye(2)*.3, np.eye(2), R.normal(size=(6,2))
        sd = np.ones(6)
        x = np.zeros((4,3,6))
        arrays = {k:np.zeros((16,48+3*len(ids))) for k,ids in STORED.items()}
        replay(op,arrays,(x,sd))
        for j in [0,-1]:
            arrays['joint'][0,j] = 10.
            with self.assertRaises(ValueError):
                replay(op,arrays,(x,sd))
            arrays['joint'][0,j] = 0.
        x[0,0,0] = 1.
        with self.assertRaises(ValueError):
            replay(op,arrays,(x,sd))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
