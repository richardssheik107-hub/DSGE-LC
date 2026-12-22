"""Independent common-window release checks. Add --local ROOT for dated accounts."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from scripts.lc_evidence import price_report as pr
from scripts.lc_evidence.record import close, digest, read, require


SAMPLES = {'matched':32,'second':8}
WINDOWS = {'short':[53,64],'extended':[53,68]}
DIRECT = {'pq':'production','ps':'stock','qs':'stock','now':'basis','future':'basis'}
FLOWS = ['spot','q','physical','inv','client','earmarked','forecast','forward','premium','basis',
         'active','toll','ds','U','c','due','due_next','planned','batch_new','adjustment']
ROUTES = ['sc','mica','salt']
EQUATIONS = ['E09.production_foc','E22.futures_I','E24.inventory.complementarity','stock_interior']


def records(v):
    for group,table in v['groups'].items():
        for key,case in table.items():
            yield group,key,case


def at(v,tag,period):
    return {g+'/'+k:w['results'][tag]['periods'][period] for g,k,w in records(v)}


def corr(row):
    return {k:sum(row[k].values()) for k in DIRECT}


def directions(z):
    return z['pq']>0. and z['ps']<0. and z['now']>0. and z['now']>z['future']


def differences(a):
    """All unordered dates in each history. No covariance helper or demeaning."""
    i,j = np.triu_indices(a.shape[1],1)
    return (a[:,j]-a[:,i]).ravel()


def size(a):
    n,t = a.shape
    d = differences(a)
    return np.sqrt(d@d/(n*t*(t-1)))


def ratios(a,b):
    return 2.*np.arctanh((a-b)/(a+b))


def conversion(a,b):
    return np.divide(ratios(a,b),a-b,out=2./(a+b),where=a!=b)


def remeasure(x,terms,mbar,e22,window):
    """Recombine account rows by date differences and symmetric atanh ratios."""
    lo,hi = window
    i,j,h = np.s_[:,lo:hi],np.s_[:,lo-1:hi-1],np.s_[:,lo+1:hi+1]
    P,Q,S,F,G = [x[k] for k in ['spot','q','physical','forward','forecast']]
    p,q,s = [ratios(v[i],v[j]) for v in [P,Q,S]]
    basis,expect,premium = ratios(F[i],P[i]),ratios(G[i],P[i]),ratios(F[i],G[i])
    lead = ratios(P[h],P[i])

    def decompose(y,x,data):
        close(float(np.max(abs(sum(data.values())-y))),0.,1.e-12)
        u,v = differences(y),differences(x)
        den = np.linalg.norm(u)*np.linalg.norm(v)
        return {key:float(differences(val)@v/den) for key,val in data.items()}

    def movement(key,v):
        return {k:(a[i]-a[j])*conversion(v[i],v[j]) for k,a in terms[key].items()}

    cost = movement('production',P)
    stock = movement('stock',S)
    carry = {k:v[i]*conversion(F[i],P[i]) for k,v in terms['basis'].items()}
    dt = {'expectation':expect,'premium':premium}
    step = e22[i]/mbar[i]
    error = 2.*np.arctanh(step/(2.*F[i]+step))
    price_gap = G[i]-F[i]
    close(float(np.max(abs(premium+error-ratios(F[i]+step,G[i])))),0.,1.e-14)
    require((np.sign(premium)==-np.sign(price_gap)).all(),'Signed premium')
    return dict(pq=decompose(p,q,cost),ps=decompose(s,p,stock),qs=decompose(s,q,stock),
                now=decompose(basis,p,carry),future=decompose(basis,lead,carry),
                today=decompose(basis,p,dt),next=decompose(basis,lead,dt),
                risk=dict(sd_premium=size(premium),sd_basis=size(basis),sd_expectation=size(expect),
                          sd_error=size(error),min_abs=abs(price_gap).min(),max_abs=abs(price_gap).max(),
                          e22=abs(e22[i]).max(),max_step=abs(step).max(),
                          unresolved=int((abs(price_gap)<=abs(step)).sum())),
                output=dict(sd_spot=size(p),sd_q=size(q),sd_s=size(s),sd_free=size(stock['free']),
                            sd_reserved=size(stock['own']+stock['client'])))


def table_distance(new,ref):
    require(new.keys()==ref.keys(),'Block coverage')
    worst = 0.
    for group,row in new.items():
        require(row.keys()==ref[group].keys(),'Term coverage')
        for k,a in row.items():
            b = ref[group][k]
            if k=='unresolved':
                require(a==b,'Numerical indeterminacy')
            # Tighten absolute tolerances for the small price-level and log disturbances.
            tol = 2.e-15 if group=='risk' else 1.e-12 if group=='output' else 1.e-10
            close(float(a),b,tol)
            worst = max(worst,abs(float(a)-b))
    return worst


def signed_rows(path,expected):
    """One streaming pass, including the original CSV bytes in the digest."""
    hasher = hashlib.sha256()
    with path.open('rb') as f:
        def lines():
            for line in f:
                hasher.update(line)
                yield line.decode('utf-8-sig')
        yield from csv.DictReader(lines())
    require(hasher.hexdigest()==expected,'Input hash')


def archived_data(folder,ref):
    rec = read(folder/'audit.json')
    require(digest(folder/'audit.json')==ref['archive'] and rec['accepted'] and
            rec['policy']==ref['policy'],'Source')
    tags = {tag:{} for tag in SAMPLES}
    impact = 0
    for z in signed_rows(folder/'rows.csv',rec['local_sha256']['rows.csv']):
        require(z['valid']=='True','Failed case')
        tag = z['tag']
        if tag=='impact':
            impact += 1
            continue
        store = tags[tag]
        idx = (int(z['path']),int(z['t']))
        require(idx not in store,'Repeated row')
        r = json.loads(z['raw'])
        store[idx] = ([float(z[k]) for k in FLOWS],
            [[float(z['q_'+j])-float(z['toll_'+j]),float(z.get('a_'+j,z['active']))]
             for j in ROUTES],json.loads(z['state']),[r[k] for k in EQUATIONS])
    require(impact==16,'Impact rows')
    for tag,n in SAMPLES.items():
        store = tags[tag]
        order = list(np.ndindex(n,69))
        require(set(store)==set(order),'Dated coverage')
        y,a,x,r = [np.array(v) for v in zip(*(store[k] for k in order),strict=True)]
        obs = {k:u.reshape(n,69) for k,u in zip(FLOWS,y.T,strict=True)}
        tags[tag] = obs,a,x,r
    return tags


def archived_terms(folder,ref):
    require(digest(folder/'audit.json')==ref['accounting'] and
            read(folder/'audit.json')['local_sha256']==ref['local'],'Source ledger')
    table = {k:{} for k in SAMPLES}
    for r in signed_rows(folder/'terms.csv',ref['local']['terms.csv']):
        z = table[r.pop('batch')]
        idx = (int(r.pop('path')),int(r.pop('t')))
        require(idx not in z,'Duplicate terms')
        z[idx] = r
    for tag,n in SAMPLES.items():
        obs = table[tag]
        order = list(np.ndindex(n,69))
        require(set(obs)==set(order),'Missing terms')
        mat = {k:np.array([float(obs[i][k]) for i in order]).reshape(n,69) for k in obs[order[0]]}
        groups = {k:{field:mat[k+'_'+field] for field in keys} for k,keys in pr.COLS.items()}
        table[tag] = groups,mat['risk']
    return table


def daily(m,data,ledger):
    """Check the terms against six physical cells and archived raw FOCs."""
    obs,tech,x,raw = data
    terms,risk = ledger
    b,prc,s = [terms[g] for g in ('basis','production','stock')]
    p = m.p
    P,Q,S,F,G,I,C,U = [obs[g] for g in ('spot','q','physical','forward','forecast','inv','c','U')]
    shape = Q.shape
    field = lambda j:x[:,j].reshape(shape)
    r9,r22,r24,gap = [a.reshape(shape) for a in raw.T]
    # Derive the stochastic discount factor mean from spoilage alone.
    mb = (1.-m.loss)*P/(m.loss*b['loss'])
    require(mb.min()>0.,'Nonpositive discount factor')
    D = m.loss*mb
    direct = m.other*tech[:,:,1]
    rates = tech[:,:,0]/direct
    unit = p.m_bar*np.expm1(x[:,1:2])*m.expo
    marginal = (rates-m.r0)*m.slopes+unit
    weights = direct/m.slopes
    material = ((weights*unit).sum(1)/weights.sum(1)).reshape(shape)
    soon = (1.-m.late)*C+m.late*field(5)
    lock = m.e*soon/m.loss
    lag = field(18)
    batch = (1.-m.e)*field(19)+lock
    errors = [marginal-(prc['processing']+prc['procurement']).reshape(-1,1),
              material-prc['procurement'],prc['constant']-(m.mc0+p.m_bar),
              prc['current_output']-p.adjustment_q*(Q-field(4)),
              prc['off_schedule']-m.k*(Q-field(17)),prc['rush']-m.share*U,
              prc['mismatch']+m.theta*m.xi*(obs['toll']-m.theta*Q),
              r9-prc['error'],r24-I*gap,b['error']+(gap+m.loss*r22)/D,
              sum(prc.values())-P,sum(b.values())-F+P,sum(s.values())-S,
              b['discount']*mb-(1.-mb)*P,
              b['storage']*D-p.storage_linear-p.storage_quadratic*I,
              b['rush']*D+m.share*U,b['inventory']*D-m.kI*(I-lag),
              U-m.u*(m.share*(obs['ds']+(1.-m.e)*field(19))-m.loss*lag),
              obs['adjustment']-.5*m.kI*(I-lag)**2,obs['due_next']-soon,
              obs['batch_new']-batch,obs['toll']-batch*m.tau,
              Q+m.loss*lag-obs['ds']-batch-I,s['free']-I,s['own']-obs['earmarked'],
              s['client']-obs['client'],s['client']-m.tau*lock,s['own']-(1.-m.tau)*lock,
              G-F-risk,risk-obs['premium'],obs['basis']-F+P]
    peak = max(float(np.max(abs(a))) for a in errors)
    require(np.isfinite(peak) and peak<1.e-9,'Dated accounting')
    return mb,r22,peak


def public_rows(v):
    for g,k,case in records(v):
        for tag,d in case['results'].items():
            for window,block in d['periods'].items():
                yield dict(group=g,key=k,tag=tag,period=window,
                           **{s+'_'+field:a for s,x in block.items() for field,a in x.items()})


def verify_files(v,root):
    for name in ['价格汇总A','价格汇总B']:
        d = root/name
        require(digest(d/'audit.json')==digest(pr.OUT),'Different signed report')
        stream = signed_rows(d/'common.csv',v['local_sha256']['common.csv'])
        for row,z in zip(stream,public_rows(v),strict=True):
            require(row.keys()==z.keys(),'Report columns')
            for k,a in z.items():
                require((row[k]==a if isinstance(a,str) else float(row[k])==a),'Report row')


def private(root):
    v = pr.validate(read(pr.OUT))
    verify_files(v,root)
    data_error = report_error = 0.
    total = windows = 0
    for g,k,case in records(v):
        m = pr.pc.instance(g,k)
        detailed = archived_data(root/pr.pc.FOLDER[g][1]/k,case)
        ledger = archived_terms(root/'价格恒等A'/g/k,case)
        for tag,series in detailed.items():
            mb,e22,gap = daily(m,series,ledger[tag])
            total += mb.size
            data_error = max(data_error,gap)
            for label,window in WINDOWS.items():
                res = remeasure(series[0],ledger[tag][0],mb,e22,window)
                expected = case['results'][tag]['periods'][label]
                report_error = max(report_error,table_distance(res,expected))
                windows += 1
        print(g,k,'verified',flush=True)
    require(total==66*40*69 and windows==264,'Private coverage')
    print('Verified',total,'dated decisions and',windows,'window rows.')
    print('Peak daily-account and report differences',data_error,report_error)


class PriceRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = pr.validate(read(pr.OUT))
        cls.rows = [r for tag in SAMPLES for label in WINDOWS for r in at(cls.v,tag,label).values()]

    def test_issued_cohort_and_reused_coefficients(self):
        self.assertEqual(self.v['plan']['dates'],WINDOWS)
        self.assertEqual({k:len(w) for k,w in self.v['groups'].items()},dict(m=7,p=7,q=18,r=18,t=16))
        self.assertEqual(len(self.rows),264)
        self.assertEqual(len(list(public_rows(self.v))),264)
        self.assertTrue(all(x['accepted'] for _,_,x in records(self.v)))
        count = Counter(x['policy'] for _,_,x in records(self.v))
        self.assertEqual(sorted(count.values()),[1]*63+[3])
        reuse = [g+'/'+k for g,k,w in records(self.v) if count[w['policy']]>1]
        self.assertEqual(reuse,['m/same_all','m/214_all','m/124_all'])

    def test_four_directions_depend_on_calendar_and_batch(self):
        both = {'t/same_all_peak_4','t/same_all_early_4'}
        extra = {'q/same_all_equal_1','q/same_all_equal_4','r/same_all_equal_all_sum'}
        for tag in SAMPLES:
            for label in WINDOWS:
                ok = {k for k,w in at(self.v,tag,label).items() if directions(corr(w))}
                if tag=='matched':
                    self.assertEqual(ok,both|extra if label=='extended' else both)
                else:
                    self.assertEqual(ok,both if label=='extended' else set())

    def test_noncausal_terms_and_joint_exposure(self):
        for row in self.rows:
            self.assertGreater(row['pq']['processing'],0.)
            self.assertLess(row['pq']['procurement'],0.)
            self.assertLess(row['pq']['labor'],0.)
            self.assertEqual(row['pq']['constant'],0.)
            self.assertEqual(row['ps']['own'],row['ps']['client'])
            self.assertEqual(row['qs']['own'],row['qs']['client'])
            self.assertGreater(row['qs']['client'],0.)
            self.assertLess(abs(row['pq']['error']),2.e-10)
            for leg in ('now','future'):
                self.assertLess(abs(row[leg]['error']),4.e-8)
        # A covariance contribution may exceed one in absolute value.
        w = at(self.v,'matched','extended')
        self.assertGreater(w['t/same_all_peak_4']['pq']['processing'],1.)
        self.assertLess(w['m/214_buffer']['ps']['free'],-1.)
        self.assertEqual(w['q/same_all_equal_0']['now']['expected_inventory'],0.)
        self.assertGreater(w['q/same_all_equal_4']['now']['expected_inventory'],0.)

    def test_risk_bounds_and_basis_sign(self):
        for w in self.rows:
            r = w['risk']
            self.assertEqual(r['unresolved'],0)
            self.assertGreater(r['min_abs'],r['max_step'])
            self.assertLess(r['sd_error']/r['sd_premium'],5.75e-5)
            self.assertLess(r['sd_premium']/r['sd_basis'],3.02e-5)
            for old,new in [('now','today'),('future','next')]:
                self.assertAlmostEqual(sum(w[new].values()),sum(w[old].values()),places=9)
                self.assertLessEqual(abs(w[new]['premium']),r['sd_premium']/r['sd_basis']+1.e-13)

    def test_premium_cannot_change_reported_direction_tests(self):
        # Both decompositions use sd(b) in the denominator. Replacing b by g
        # rescales both of the remaining correlations by the same positive number.
        for w in self.rows:
            z,r = corr(w),w['risk']
            eps = r['sd_premium']/r['sd_basis']
            self.assertGreater(abs(z['now']),eps)
            self.assertGreater(abs(z['now']-z['future']),2*eps)
            q = r['sd_basis']/r['sd_expectation']
            x = dict(z,now=w['today']['expectation']*q,future=w['next']['expectation']*q)
            self.assertEqual(directions(z),directions(x))

    def test_fixed_forecast_lower_bound(self):
        # For d>0, d*sd(g+h) <= gap(g)*sd(g) + 2*sd(h) is necessary
        # to achieve gap(g+h)>=d. Combine with the reverse triangle inequality.
        market = read(pr.pc.OUT['m'])['market']
        expected = {('matched','short'):.19620012,('matched','extended'):.15294952,
                    ('second','short'):.21708300,('second','extended'):.17513613}
        for (tag,label),bound in expected.items():
            t = market[label]['common_last']
            d = t['now']-t['future']
            self.assertGreater(d,0.)
            self.assertAlmostEqual(d,t['gap'])
            floors = []
            for row in at(self.v,tag,label).values():
                s = row['risk']
                gap = (row['today']['expectation']-row['next']['expectation'])*(
                        s['sd_basis']/s['sd_expectation'])
                floors.append(max(0.,(d-gap)/(2.+d)))
                self.assertLess(s['sd_premium']/s['sd_expectation'],3.02e-5)
                self.assertGreater(floors[-1],.15)
            self.assertAlmostEqual(min(floors),bound,places=7)

    def test_symmetric_transformation_and_signed_error(self):
        rng = np.random.default_rng(20261223119)
        P,Q,S = np.exp(rng.normal(size=(3,3,69))*.03)
        F = P*np.exp(rng.normal(size=(3,69))*.02)
        G = F*np.exp(rng.normal(size=(3,69))*.00003)
        M = .98+.01*rng.random((3,69))
        # A log gross basis, an opposite-signed risk term, and nonzero residuals.
        obs = dict(spot=P,q=Q,physical=S,forward=F,forecast=G)
        e22 = M*(G-F)*np.where(np.arange(69)%2==0,1.2,-.2)
        terms = {k:{j:np.zeros_like(P) for j in js} for k,js in pr.COLS.items()}
        terms['production'].update(processing=1.4*P,procurement=-.4*P)
        terms['stock'].update(free=.75*S,own=.125*S,client=.125*S)
        disc = (1.-M)*P/M
        terms['basis'].update(discount=disc,inventory=F-P-disc)
        for window in WINDOWS.values():
            ref = pr.account(obs,terms,e22,window)
            other = remeasure(obs,terms,M,e22,window)
            self.assertLess(table_distance(other,ref),1.e-10)
            lo,hi = window
            self.assertEqual(other['risk']['unresolved'],3*sum(j%2==0 for j in range(lo,hi)))
            other['today']['premium'] *= -1.
            with self.assertRaises(ValueError):
                table_distance(other,ref)


if __name__=='__main__':
    params = argparse.ArgumentParser(add_help=False)
    params.add_argument('--local',type=Path)
    args,left = params.parse_known_args()
    if args.local:
        private(args.local)
    else:
        unittest.main(argv=[sys.argv[0],*left])
