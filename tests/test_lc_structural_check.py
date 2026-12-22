"""Independent timing and activity checks without reopening private archives."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import structural_check as sc


def tracked(m,tape,plants):
    """Use the model's transitions, varying all three plants independently."""
    n,T = tape.shape
    x = np.tile(m.center,(n,1))
    x[:,:4] += m.eps[tape[:,0]]*m.p.shock_scales
    rows = []
    for t in range(T):
        y = np.tile(m.positive_anchor,(n,1))
        if plants:
            y[:,19:22] *= 1.+.001*np.sin(np.arange(n)[:,None]+3*t+np.arange(3))
        z = m.recover(x,y,np.zeros((n,3)))
        for i in range(n):
            row = dict(path=i,t=t,state=json.dumps(x[i].tolist()))
            if plants:
                for j,k in enumerate(('sc','mica','salt')):
                    row['a_'+k] = y[i,19+j]
            rows.append(row)
        if t+1<T:
            x = m.successors(x,z)[np.arange(n),tape[:,t+1]]
    return list(reversed(rows))


def corrupt(items,path,t,j):
    damaged = []
    for item in items:
        row = item.copy()
        if (row['path'],row['t'])==(path,t):
            x = json.loads(row['state'])
            x[j] += 1.e-6
            row['state'] = json.dumps(x)
        damaged.append(row)
    return damaged


class StructuralChecks(unittest.TestCase):
    def test_recorded_plant_lags_and_known_news(self):
        rng = np.random.default_rng(4021)
        tape = rng.integers(16,size=(4,12))
        models = dict(p=sc.pa.pd.Plants('214_buffer'),
                      q=sc.qa.qp.Queued(sc.qa.qp.CASES['214_buffer_back_4']),
                      r=sc.qr.isolated().Queued(sc.qr.CASES['same_all_front_all_energy']))
        for group,m in models.items():
            with self.subTest(group=group):
                data = tracked(m,tape,group=='p')
                self.assertLess(sc.verify_states(m,data,tape,group),1.e-14)
                # A shifted demand draw corrupts the stored realization.
                other = tape.copy()
                other[1,5] ^= 8
                with self.assertRaises(ValueError):
                    sc.verify_states(m,data,other,group)
                for t in (0,5,11):
                    for j in ([0,20,21,22] if group=='p' else [0,21]):
                        bad = corrupt(data,2,t,j)
                        with self.assertRaises(ValueError,msg=(group,t,j)):
                            sc.verify_states(m,bad,tape,group)
                if group=='p':
                    for k in ['a_sc','a_mica','a_salt']:
                        prev = [dict(row) for row in data]
                        next(row for row in prev if row['t']==10)[k] *= 1.001
                        with self.assertRaises(ValueError,msg=k):
                            sc.verify_states(m,prev,tape,group)
                else:
                    self.assertAlmostEqual(m.now/m.later,1/3 if group=='q' else 3.)
                    if group=='r':
                        self.assertAlmostEqual(m.now**2+m.later**2,1.)
                        self.assertGreater(m.now+m.later,1.)

    def test_production_decomposition_27_changes(self):
        m = sc.pa.pd.Plants('214_buffer')
        rng = np.random.default_rng(1107)
        n = 3
        # Independent route production, hours, spot and capacity histories.
        v = np.exp(.2*rng.normal(size=(n,69,8)))
        output,hours = v[:,:,:3],v[:,:,3:6]
        total = output.sum(2)
        activity = hours@m.shares
        data = []
        for i,t in np.ndindex(n,69):
            item = dict(path=i,t=t,spot=v[i,t,6],capacity=v[i,t,7],
                        q=total[i,t],active=activity[i,t])
            for j,k in enumerate(['sc','mica','salt']):
                item['q_'+k] = output[i,t,j]
                item['a_'+k] = hours[i,t,j]
            data.append(item)
        rng.shuffle(data)
        result = sc.compare_tech(m,data,n)

        # Level observations Jan 2023 through Apr 2025. First difference is Feb.
        def changes(x):
            g = np.log(x[:,37:64]/x[:,36:63])
            return (g-g.mean(1,keepdims=True)).ravel()
        p,q = changes(v[:,:,6]),changes(total)
        rel = changes(output[:,:,1])-changes(output[:,:,0])
        h = changes(hours[:,:,1])-changes(hours[:,:,0])
        speed = output/hours
        run = changes(speed[:,:,1])-changes(speed[:,:,0])
        for key,a in [('relative_sd',rel),('hours_sd',h),('run_sd',run)]:
            self.assertAlmostEqual(result[key],np.sqrt(a@a/(26*n)),places=13)
        for key,terms,a in [('rise','terms_p',p),('output','terms_q',q)]:
            self.assertAlmostEqual(result[key],np.corrcoef(a,rel)[0,1],places=13)
            den = np.sqrt((a@a)*(rel@rel))
            np.testing.assert_allclose(result[terms],[a@h/den,a@run/den],atol=1.e-13,rtol=0)
        self.assertAlmostEqual(result['total_hours'],np.mean(activity[:,36:64]/v[:,36:64,7]))
        for r in data:
            if r['t'] in [35,64]:
                r['spot'] *= 10.
                r['active'] *= 2.
        self.assertEqual(sc.compare_tech(m,data,n),result)
        for date in [36,63]:
            i = next(j for j,r in enumerate(data) if r['t']==date)
            bad = data.copy()
            bad[i] = dict(data[i],active=data[i]['active']+.001)
            with self.assertRaises(ValueError):
                sc.compare_tech(m,bad,n)

    def test_matched_and_independent_samples(self):
        t = {k:dict(mod.driver().tapes()) for k,mod in sc.MODULE.items()}
        common = np.random.default_rng(202612205301).integers(16,size=(32,69))
        for group,v in t.items():
            np.testing.assert_array_equal(v['impact'],np.arange(16)[:,None])
            np.testing.assert_array_equal(v['matched'],common)
            seed = 202612230103 if group=='p' else 202612230301
            expected = np.random.default_rng(seed).integers(16,size=(8,69))
            np.testing.assert_array_equal(v['second'],expected)
        self.assertFalse(np.array_equal(t['p']['second'],t['q']['second']))
        np.testing.assert_array_equal(t['q']['second'],t['r']['second'])
