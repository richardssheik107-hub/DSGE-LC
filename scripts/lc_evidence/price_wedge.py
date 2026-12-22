"""Localize the inventory / flexible input / start conflict in the 20 realized spreads."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, eye, block_diag

from . import innovation_capacity as ic
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_price_wedge_20261222.json'
FILES = [*ic.FILES,ic.OUT,Path(__file__).resolve()]
SETS = {'free_starts':[0,8],'free_input':[0,4],'input_starts':[4,8],
        'triple':[0,4,8],'running':[0,6,8],'physical':[0,4,6,7,8]}
PLAN = dict(sets=SETS,n=20,measure=ic.PLAN['errors'],sensitivity='all 20 omissions at strength 4',
            note='No positive-rush restriction. Daily quote clock fixed. Preserve all dates '
                 'when relaxing one observation. Each date has its own innovation direction. '
                 'Unknown constant level difference plus minimum time-varying log discrepancy.')


def minimum(L,h,y,skip=None):
    # Here monthly innovation vectors are grouped in columns by shock type.
    # One triangular block per tested quantity. No need to track zero future entries.
    n,k = len(y),len(h)
    now,then = np.tril_indices(n)
    count = len(now)
    groups = len(L)
    diag = np.eye(n)[then]
    op = vstack([hstack([csr_matrix(diag*M[now-then,i,None]) for i in range(k)]) for M in L])
    need = count*groups
    C = block_diag([csr_matrix(np.eye(n)[now].T)]*groups)
    E = eye(need)
    support = hstack([vstack([op,-op,csr_matrix((n*groups,n*k))]),
                      vstack([-E,-E,C]),csr_matrix((need*2+n*groups,2))])
    B = np.hstack([value*np.eye(n) for value in h])
    keep = np.ones(n,dtype=bool)
    if skip is not None:
        keep[skip] = False
    G = np.column_stack([B,np.ones(n)])[keep]
    map_rows = np.vstack([G,-G])
    obs = hstack([csr_matrix(map_rows[:,:-1]),csr_matrix((len(map_rows),need)),
                  csr_matrix(map_rows[:,[-1]]),-np.ones((len(map_rows),1))])
    A = vstack([support,obs],format='csr')
    b = np.r_[np.zeros(2*need),np.ones(n*groups),y[keep],-y[keep]]
    c = np.zeros(A.shape[1])
    c[-1] = 1.
    r = linprog(c,A,b,bounds=(None,None),method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    require(r.success,r.message)
    w = r.x[:k*n].reshape(k,n).T
    offset = r.x[-2]
    diff = y-offset-w@h
    gap = np.max(abs(diff[keep]))
    peak = np.max([np.sum(abs(np.einsum('ijk,jk->ij',L[:,:j+1],w[j::-1])),axis=1)
                   for j in range(n)],axis=0)
    dual = r.ineqlin.marginals
    check = max(abs(gap-r.fun),max(peak)-1.,abs(r.fun-b@dual),
                np.max(abs(A.T@dual-c)),max(dual),max(A@r.x-b))
    require(check<1e-7,'Discrepancy certificate')
    return dict(gap=float(gap),check=float(check),use=peak.tolist()),np.column_stack([w,diff])


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['cases'])==21,'Scope')
    for row,old in zip(v['cases'],read(ic.OUT)['cases'],strict=True):
        require(row['id']==old['id'],'Ordering')
        for key in PLAN['measure']:
            tests = row['results'][key]
            require(set(tests)==(set(SETS) if key=='real_close' else {'triple'}),'Conditions')
            for test in tests.values():
                require(test['check']<1e-7 and max(test['use'])<1.0000001 and test['gap']>=0,'LP')
            if key=='real_close':
                before = old['dated'][key]['stock_start']['required']
                require((before<=1)==(tests['free_starts']['gap']<1e-7),'Independent feasibility')
                for small in ['free_input','free_starts','input_starts']:
                    require(tests[small]['gap']<=tests['triple']['gap']+1e-7,'Nested')
                require(max(tests[k]['gap'] for k in ['triple','running'])<=
                        tests['physical']['gap']+1e-7,'Physical')
                require(len(row['leave'])==(20 if row['id'][1]==4. else 0) and
                        all(0<=t<=tests['triple']['gap']+1e-7 for t in row['leave']),'Omissions')
    return v


def run(src,quotes,out):
    private_directory(out)
    ec = ic.lag.cr.ec
    src_rows = rows(quotes/'levels.csv',read(ec.OUT)['local_sha256']['levels.csv'])
    data = [r for r in src_rows if r['clock']=='tenth'][1:]
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases=[])
    witness = []
    for r in ic.lag.validate(read(ic.lag.OUT))['results']:
        code = f"{r['rule']}_{r['adjust']}"
        path = src/(code+'.npy')
        require(digest(path)==r['sha'],'Load')
        L,h = ic.constraints(r,np.load(path,allow_pickle=False))
        results = {}
        case = dict(id=[r['rule'],r['adjust']],results=results,leave=[])
        v['cases'].append(case)
        for label in PLAN['measure']:
            unit,field = label.split('_')
            e = np.log([float(x['target'])/float(x[field]) for x in data])
            if unit=='real':
                e += np.log([float(x['cpi_now'])/float(x['cpi_after']) for x in data])
            results[label] = {}
            for name,which in SETS.items():
                if label!='real_close' and name!='triple':
                    continue
                test,w = minimum(L[which,:20],h,e)
                results[label][name] = test
                for j,(a,b,c,d) in enumerate(w):
                    witness.append(dict(id=code,measure=label,check=name,date=data[j]['end'],
                                        demand=a,input=b,project=c,remainder=d))
                if label=='real_close' and name=='triple' and r['adjust']==4.:
                    case['leave'] = [minimum(L[which,:20],h,e,j)[0]['gap'] for j in range(20)]
        print(code,round(results['real_close']['triple']['gap'],5),flush=True)
    return finish(out,validate(v),{'witnesses.csv':witness})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--quotes',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.source,args.quotes,args.out)
    if args.publish:
        write_json(OUT,result)
