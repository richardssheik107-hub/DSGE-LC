"""Check owner restrictions against a primal inventory LP and a second PDF text extractor."""
from pathlib import Path
import re
import sys
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import supply_frontier as sf
from scripts.lc_evidence.record import digest, read, require, rows


def lp(d,i,mode,restore,customer_only):
    """Monthly decisions: standby ceiling, self-owned arrivals, new orders, physical ore balance."""
    n = len(d['lo'])
    b = d['b'][i,0]
    eye = np.eye(1+3*n)
    idle = eye[0]
    add,client,stock = np.split(eye[1:],3)
    a,k,t,r = [d[h][i] for h in ('a','k','t','r')]
    extra = mode in ('sc_only','linked')
    bounds = [(0,1)]+[(0,0 if customer_only else None)]*n+[(0,None if extra else 0)]*n+[(0,None)]*n
    bounds[-1] = (restore*b,None)
    equal,values,ineq,upper = [],[],[],[]
    for j in range(n):
        for line in range(3):
            share = d['d'][line]
            weight = t[j,line]/t[j,0] if mode=='linked' else float(line==0)
            regular = a[j,line]
            spare = k[j,line]-regular
            existing = t[j,line]
            own = d['lo'][j,line]-existing
            if mode=='pooled':
                ineq.append(-idle*spare)
                upper.append(regular-d['lo'][j,line])
            else:
                ineq.extend([weight*client[j]-idle*share*spare,
                             -weight*client[j]-idle*(1-share)*spare,weight*client[j]])
                upper.extend([regular*share-existing,regular*(1-share)-own,own])
        equal.append(stock[j]-add[j]-client[j]-(stock[j-1] if j else 0.))
        values.append((b if j==0 else 0.)+r[j,0]-d['lo'][j,0]+t[j,0])
    found = []
    for target in [idle,add.sum(0),client.sum(0)]:
        sol = linprog(target,ineq,upper,equal,values,bounds=bounds,method='highs',
                      options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        require(sol.success,'Independent primal plan infeasible')
        found.append(sol.fun)
        equal.append(target)
        values.append(sol.fun)
    return found


def steady():
    # Nontrivial synthetic data with a larger demand for the first route.
    one = np.ones((1,8,3))
    demand = np.array([[1.10,.95,.96],[1.30,.85,1.],[1.4,.65,1.02],[1.45,.6,1.1],
                       [1.46,.66,1.07],[1.48,.75,1.05],[1.54,.77,1.14],[1.4,.7,1.01]])
    return dict(lo=demand,hi=demand+.001,a=one*1.15,k=one*2.7,t=one*[.30,.12,.15],
                d=np.array([.30,.12,.15]),r=one[:,:,:2]*[.70,.88],b=np.array([[.7,.88]]),
                short=np.cumsum(demand[None,:,0]-1.,1),surplus=np.array([2.]))


class TestFrontier(unittest.TestCase):
    def test_optimization(self):
        d = steady()
        for mode in sf.PLAN['keys']:
            for flag in (0,1):
                for extra in [False,True] if mode in ('sc_only','linked') else [False]:
                    got,_ = sf.solve(d,mode,flag,extra)
                    np.testing.assert_allclose([got[k][0] for k in ('idle','buy','clients')],
                                               lp(d,0,mode,flag,extra),atol=1.e-8,rtol=0.)

    def test_shared_shift(self):
        d = steady()
        f,_ = sf.solve(d,'fixed',0,False)
        p,_ = sf.solve(d,'pooled',0,False)
        c,_ = sf.solve(d,'linked',1,True)
        s,_ = sf.solve(d,'sc_only',1,True)
        self.assertGreater(f['idle'][0],p['idle'][0])
        np.testing.assert_array_equal(f['buy'],p['buy'])
        self.assertGreater(c['mica_defer'][0],s['mica_defer'][0])
        self.assertAlmostEqual(s['clients'][0],d['short'][0,-1])

    def test_inventory_prefix(self):
        d = steady()
        # A late receipt cannot repair an earlier negative stock.
        d['short'][0,-1] = 0.
        d['r'][0,-1,0] += np.sum(d['lo'][:,0]-1.)
        answer,_ = sf.solve(d,'fixed',0,False)
        self.assertGreater(answer['buy'][0],0.)
        self.assertAlmostEqual(answer['buy'][0],d['short'][0,-2]-.7)

    def test_release(self):
        a = sf.validate(read(sf.OUT))
        self.assertEqual(a['quantity']['same_side'],8)
        self.assertEqual(len(a['cases']),2)
        for role in sf.RUN['roles']:
            self.assertEqual(len(a['cases'][role]['results']),48)

    def test_shocks(self):
        first = sf.tapes()
        self.assertEqual(first.shape,(256,74))
        np.testing.assert_array_equal(first[:,:69],sf.wr.wr.tape().reshape(-1,69))
        self.assertEqual(len(np.unique(first[:,69:])),16)


def pdf_check(base,private):
    import pdfplumber
    src = base/'第一阶段_产业依据与方程检验/研究复核/来源原件/TH2603.pdf'
    result = {}
    with pdfplumber.open(src) as pdf:
        for page in (14,15):
            words = pdf.pages[page-1].extract_words()
            for token in words:
                stamp = re.fullmatch(r'(20\d\d)/(\d{1,2})/(\d{1,2})',token['text'])
                if stamp:
                    date = f'{stamp[1]}-{int(stamp[2]):02d}'
                    if date in sf.DATES:
                        same = sorted((w['x0'],w['text']) for w in words if
                                      abs(w['top']-token['top'])<1.2 and w['x0']>token['x0'])
                        result[page,date] = [int(s) for _,s in same]
    for row,date in zip(private,sf.DATES,strict=True):
        qty,rates = result[14,date],result[15,date]
        require(date==row['month'] and qty[0]==sum(qty[3:]) and len(qty)==7 and
                len(rates)==5,'All products')
        expected = [float(row[k]) for k in ('total','sc','mica','salt','recycle',
                                            'sc_rate','mica_rate','salt_rate')]
        np.testing.assert_array_equal([qty[0],*qty[-4:],*rates[-3:]],expected)
    return np.array([result[14,date][-4:-1] for date in sf.DATES],float)


def independent_replay(base,role,batch):
    from scripts.lc_evidence import contingent as c
    from scripts.lc_evidence import feed_window_read as wr
    m,f = c.load(base/'夜间推进_20261223',sf.RUN['roles'][role])
    rng = np.random.default_rng(sf.RUN['seed'])
    t0 = rng.integers(0,16,size=256*69).reshape(256,69)
    np.testing.assert_array_equal(t0,wr.wr.tape().reshape(256,69))
    full = np.concatenate([t0,rng.integers(16,size=256*5).reshape(256,5)],axis=1)
    ids = [1,255]
    x = np.tile(m.base,(2,1))
    x[:,:4] += np.asarray(m.p.shock_scales)*m.eps[full[ids,0]]
    for t in range(74):
        choices = f(x)
        if t>=65:
            q = np.column_stack([choices['q_'+k] for k in sf.ROUTES])
            tol = choices['toll'][:,None]*m.mix
            a = np.column_stack([choices['a_'+k] for k in sf.ROUTES])*m.shares
            cap = choices['capacity'][:,None]*m.shares
            arrival = (choices['raw_end']-x[:,25:])*m.feed0+(q-tol)[:,:2]
            for label,z in [('q',q),('active',a),('cap',cap),('toll',tol),('arrivals',arrival)]:
                np.testing.assert_allclose(batch[label][ids,t-65],z,atol=1.e-12,rtol=0.)
        if t<73:
            x = m.successors(x,choices)[np.arange(2),full[ids,t+1]]


def check_actions(d,mode,target,staged,orders):
    buy = staged['buy'][:,None]
    n = len(d['lo'])
    cap = d['a']+staged['idle'][:,None,None]*(d['k']-d['a'])
    if mode=='linked':
        addition = d['t']*orders[:,:,None]/d['t'][:,:,[0]]
    else:
        addition = orders[:,:,None]*np.array([1.,0.,0.])
    client = d['t']+addition
    own = d['lo']-client
    require(np.min(own)>-1.e-9 and np.min(orders)>-1.e-9 and np.min(cap-own-client)>-1.e-9,
            'No reselling or double use')
    if mode!='pooled':
        require(np.min(cap*d['d']-client)>-1.e-9 and np.min(cap*(1.-d['d'])-own)>-1.e-9,
                'Dedicated cells')
    stock = d['b'][:,0]+buy[:,0]
    for j in range(n):
        stock += d['r'][:,j,0]-own[:,j,0]
        require(stock.min()>-1.e-9,'Negative ore')
    require(np.min(stock-target*d['b'][:,0])>-1.e-9,'Final reserve')
    np.testing.assert_allclose(stock,staged['balance'],atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(orders.sum(1),staged['clients'],atol=1.e-10,rtol=0.)
    mica_defer = (d['r'][:,:,1]+client[:,:,1]-d['hi'][:,1]).sum(1)
    np.testing.assert_allclose(mica_defer,staged['mica_defer'],atol=1.e-10,rtol=0.)


def verify(base,src,out):
    record = sf.validate(read(sf.OUT))
    require(digest(out/'audit.json')==digest(sf.OUT) and
            digest(src/'audit.json')==record['archive'],'Unchanged local material')
    meta = read(src/'audit.json')
    flows = rows(src/'flows.csv',meta['local_sha256']['flows.csv'])
    local = {k:rows(out/k,expected) for k,expected in record['local_sha256'].items()}
    q = pdf_check(base,local['survey.csv'])
    plans,actions = {},{}
    for pairs,key in [(plans,'plans.csv'),(actions,'orders.csv')]:
        for row in local[key]:
            pairs.setdefault((row['role'],row['case']),[]).append(row)
    checked = 0
    for role in sf.RUN['roles']:
        batch,_ = sf.tape_book(flows,meta,role)
        independent_replay(base,role,batch)
        for case,n,clock,restore,mode,client_only in sf.scenarios():
            d = sf.prepare(batch,q,n,clock)
            rec = record['cases'][role]['results'][case]
            by_path = plans[role,case]
            require([int(r['path']) for r in by_path]==list(range(256)),'All histories')
            data = {k:np.array([float(r[k]) for r in by_path]) for k in
                    ('idle','buy','clients','balance','mandatory','mica_defer','first')}
            for k,a in data.items():
                if k=='first':
                    np.testing.assert_array_equal(np.bincount(a.astype(int),minlength=n+1),rec['first_need'])
                else:
                    np.testing.assert_allclose(np.percentile(a,[0,50,100]),rec[k],atol=1.e-11,rtol=0.)
            by_month = actions[role,case]
            require([(x['date'],int(x['path'])) for x in by_month]==
                    [(t,i) for t in sf.DATES[1:n+1] for i in range(256)],'Timed actions')
            y = np.array([float(x['extra_sc']) for x in by_month]).reshape(n,256).T
            check_actions(d,mode,restore,data,y)
            for i in (0,64,128,192):
                x = lp(d,i,mode,restore,client_only)
                np.testing.assert_allclose(x,[data[k][i] for k in ('idle','buy','clients')],
                                           atol=1.e-8,rtol=0.)
                checked += 1
    print('PDF values, four complete frozen histories,',len(local['plans.csv']),'plans,',
          len(local['orders.csv']),'customer assignments,',checked,'lexicographic LP cases agree')


if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='--local':
        verify(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
