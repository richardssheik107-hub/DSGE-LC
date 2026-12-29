"""#841. Conditional magnitude and dating of the forced simultaneous starts."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_industry_split as split
from .record import ROOT,VERIFY,digest,read,require,fingerprints,rows

REG = ROOT/'references/lc_evidence_dispatch_industry_timing_bound_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*split.FILES,split.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_timing_bound.py']))
basis,scale,co = split.basis,split.scale,split.pair.co
T = 1.e-8


def signature():
    require(read(REG)['id']==841,'Selected after the investment split')
    return basis.canonical(fingerprints(FILES))


def provenance(lab,p):
    src = lab/'通惠版次'
    files = read(REG)['reprints']
    known = set()
    for row in rows(src/'来源.csv',files['来源.csv']):
        f = (lab.parent.parent/row['pdf']).resolve()
        require(f.is_relative_to(lab.parent.parent) and digest(f)==row['sha256']
                and row['edition'] not in known,'Original PDF bytes')
        known.add(row['edition'])
    origins = {k:set() for k in p['month'] if '2025-05'<=k<='2025-10'}
    count = 0
    for r in rows(src/'逐版逐期.csv',files['逐版逐期.csv']):
        k,ed = r['month'],r['edition']
        require(ed in known and k in origins,'Known source')
        if r['complete_pair']=='True':
            i = list(p['month']).index(k)
            obs = [float(r[v]) for v in ('sc_t','mica_t','sc_pct','mica_pct')]
            require(r['closed']=='True' and ed not in origins[k] and
                    np.array_equal(obs,np.r_[p['q'][i,:2],p['rate'][i,:2]]),'Reprinted period conflict')
            origins[k].add(ed)
            count += 1
    common = set.intersection(*origins.values())
    require({'TH251111','TH2603','th0828'}<=common,'Early and late common issues')
    return dict(checked_pdfs=len(known),pairs=count,all_six=len(common),
                complete_critical=len(set.intersection(*(origins[d] for d in ('2025-06','2025-07','2025-08')))))


def witness(L,U,params,j,skip=None,value=0.):
    n = len(L)
    G = co._design(n,params)
    keep = np.arange(n)!=skip if skip is not None else np.ones(n,bool)
    columns = np.arange(G.shape[1])!=5+j
    scale = np.median(L)
    A = G[keep][:,columns]
    offset = G[keep,5+j]*value
    res = co._phase(np.vstack((-A,A)),np.r_[offset-L[keep],U[keep]-offset]/scale)
    if res.status==4 and 'HiGHS Status 0' in res.message:
        res = co._phase(np.vstack((-A,A)),np.r_[offset-L[keep],U[keep]-offset]/scale,single=False)
    require(res.success,'LP must return a candidate')
    x = np.zeros(G.shape[1])
    x[columns] = np.maximum(0.,res.x[:-1])*scale
    x[5+j] = value
    sim,_ = co._replay(n,x,params)
    err = float(max(0.,(L[keep]/sim[keep]-1).max(),(sim[keep]/U[keep]-1).max(),
                    abs(sim-G@x).max()/scale))
    require(err<=T and min(x)>=0 and sim.min()>0,'Full reconstruction at the threshold')
    return dict(cohorts=x.tolist(),stock=sim.tolist(),error=err)


def row_test(q,u,w,params,j):
    rho,w1,w2 = params
    a,b,c = j+1,j+2,j+3
    require((rho,w1,w2)==(.97,.45,.80) and j>=4 and c<len(q),'Internal three-date test')
    L,U = 100*(q-w)/(u+.5),100*(q+w)/(u-.5)
    # Positive at J(j) only. Nonpositive coefficients on all other starts.
    coefs = np.array([7*rho*rho,-16*rho,9.])/9
    row = coefs@co._design(len(q),params)[a:c+1]
    require(abs(row[5+j]-w1)<1.e-12 and np.delete(row,5+j).max()<1.e-12,'Three-date certificate')
    pos,neg = L[c]+coefs[0]*L[a],-coefs[1]*U[b]
    require(pos>neg>0,'Positive start restriction')
    amount = (pos-neg)/w1
    log_error = .5*np.log(pos/neg)
    july = (u[b]-.5)*(1-neg/pos)
    def limits(delta):
        ll,uu = L.copy(),U.copy()
        for k in (a,c):
            ll[k] = 100*(q[k]-w)/(u[k]+.5+delta)
        uu[b] = 100*(q[b]+w)/(u[b]-.5-delta)
        return ll,uu
    def excess(delta):
        l,h = limits(delta)
        return l[c]+coefs[0]*l[a]+coefs[1]*h[b]
    l,h = 0.,1.
    require(excess(h)<0.,'Root bracketing')
    for _ in range(48):
        t = .5*(l+h)
        if excess(t)>0:
            l = t
        else:
            h = t
    broad = U.copy()
    broad[b] = 100*(q[b]+w)/(u[b]-.5-july)
    tests = dict(minimum=witness(L,U,params,j,value=amount),
                 log=witness(L*np.exp(-log_error),U*np.exp(log_error),params,j),
                 middle=witness(L,broad,params,j),rate=witness(*limits(h),params,j))
    for k in (a,b,c):
        tests['omit_'+str(k)] = witness(L,U,params,j,skip=k)
    worst = max(v['error'] for v in tests.values())
    return tests,dict(log_error=float(log_error),july_pp=float(july),symmetric_pp=float(h),
                      bracket=float(h-l),omissions=3,witnesses=len(tests),error=worst)


def compute(lab):
    code = signature()
    home = basis.folder(lab)
    params = split.gates.parameters()
    signed = read(split.PUBLIC)
    split.verify(signed)
    tables,proof = scale.tables.load(lab)
    p = tables['single29']
    j = list(p['month']).index('2025-05')
    require(proof==read(scale.PUBLIC)['source'],'Same paper release')
    src = provenance(lab,p)
    saved = []
    for ed in 'AB':
        file = home/f'split{ed}.json'
        require(digest(file)==signed['private'],'Original date exclusion results')
        prior = read(file)['single29']
        details,brief = {},{}
        for k in ('printed','wide'):
            require([i for i,x in enumerate(prior[k]['evidence']['forced']) if all(x)]==[j],
                    'Only May requires overlap')
            details[k],brief[k] = {},{}
            for col,name in enumerate(('sc','mica')):
                details[k][name],brief[k][name] = row_test(p['q'][:,col],p['rate'][:,col],
                                                            scale.WIDTHS[k],params,j)
        f = home/f'timing_bound{ed}.json'
        basis.seal(f,details)
        body = dict(id=841,private=digest(f),code=code,source=src,results=brief)
        basis.seal(home/f'timing_bound_summary{ed}.json',body)
        saved.append(body)
    require(saved[0]==saved[1] and signature()==code,'Same conditional date')
    return saved[0]


def verify(d):
    require(d['id']==841 and d['code']==signature() and len(bytes.fromhex(d['private']))==32
            and d['source']['all_six']>=3,'Authenticated reprints and program')
    for w in ('printed','wide'):
        for k in ('sc','mica'):
            p = d['results'][w][k]
            require(p['error']<=T and p['bracket']<1.e-12 and p['witnesses']==7 and p['omissions']==3
                    and 0<p['symmetric_pp']<=p['july_pp'] and p['log_error']>0,'Threshold checks')
    return d['source'],d['results']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Original measurements required')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        basis.seal(PUBLIC,body)
