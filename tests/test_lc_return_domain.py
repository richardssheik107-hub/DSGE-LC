"""Cross-check return-domain counts, off-support centres and optional private replay."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import return_domain as rd
from scripts.lc_evidence.record import digest, read, require
from tests.test_lc_high_read import euler, near
from tests.test_lc_joint_read import STOCK, polynomial


DATES = [3,4,6,9,12,16,20,24]
REST = [20,24]
TAPES = np.random.default_rng(202612232011).integers(16,size=(4,32))


class ReturnDomain(unittest.TestCase):
    def test_score(self):
        row = dict(raw={'innovation':.01,'stock_interior':1.e-8,'E22.I':0.,'E35.F':0.},
                   peak=.01,floor=1.e-3,settlement=1.e-12,opening=.55,
                   current_extra=[0.]*3,future_extra=[[0.]*3]*16,current_gap=.1,future_gap=[.1]*16)
        c = rd.summarize([row],True)
        self.assertEqual((c['equations'],c['passed'],c['failed']),(1,0,[0]))
        with self.assertRaises(ValueError):
            rd.score(row)
        row['raw']['innovation'],row['peak'] = 0.,1.e-8
        self.assertTrue(rd.score(row)['ok'])
        self.assertFalse(rd.score({**row,'floor':0.})['ok'])
        self.assertFalse(rd.score({**row,'settlement':1.01e-12})['ok'])
        row['raw']['stock_interior'] = row['peak'] = 1.01e-8
        self.assertFalse(rd.score(row)['ok'])

    def test_archive(self):
        a = rd.validate(read(rd.OUT))
        self.assertEqual(a['tapes'],TAPES.tolist())
        self.assertEqual(a['plan']['dates'],DATES)
        self.assertEqual(a['plan']['starts'],REST)
        self.assertEqual(a['plan']['stocks'],list(STOCK))
        self.assertEqual(a['plan']['limits'],[1.e-8,1.e-12])
        self.assertEqual(a['plan']['steps'],8)
        parent = read(rd.rr.OUT)['jobs']
        policies = read(rd.ot.c.mc.OUT)['summary']['cases']
        probes,passed,full,links = np.zeros((4,8),int),np.zeros(2,int),np.zeros(2,int),np.zeros(2,int)
        for key,job in a['jobs'].items():
            ref = policies[rd.PLAN['roles'][parent[key]['role']]]
            for k in ('policy','correction'):
                self.assertEqual(job['G6' if k=='policy' else k],ref[k])
            for j,row in enumerate(job['stocks'].values()):
                self.assertEqual(sum(v['passed'] for v in row['centres'].values()),0)
                for tag in ('baseline','joint3'):
                    case = row[tag]
                    self.assertLess(case['D_static'],1.e-8)
                    self.assertGreater(case['D_slack'],0.)
                    probes[j] += [case['probes'][str(t)]['passed'] for t in DATES]
                    for n,t in enumerate(REST):
                        edge = case['restarts'][str(t)]
                        links[n] += edge['link']['passed']
                        passed[n] += edge['run']['passed']
                        full[n] += edge['first'].count(None)
                        self.assertGreater(edge['run']['slack'],0.)
                        self.assertLess(edge['run']['cash'],1.e-12)
        np.testing.assert_array_equal(links,[0,0])
        np.testing.assert_array_equal(probes,[[32]*8,[0]*5+[16,16,16],
                                               [0]*5+[12,16,16],[0]*6+[16,16]])
        # These are regressions for these exact tapes, not eligibility criteria.
        np.testing.assert_array_equal(passed,[630,598])
        np.testing.assert_array_equal(full,[72,68])
        self.assertTrue((full<probes[:,-2:].sum(0)).all())


def state(rows):
    return np.array([r['x'] for r in rows])


def check_forward(m,f,data,tag,i,sign,case):
    """Rebuild every D state by independent dense polynomial and forward indexing."""
    x = np.tile(m.base,(4,1))
    x[:,:4] += m.eps[sign]*m.p.shock_scales
    x[:,18] += STOCK[i]*m.c0.q
    rank = np.zeros(4,dtype=int)
    bank = [data[f'curve{i}_main_'+k] for k in ('state','value','slope','square')]
    for t in range(24):
        if t in DATES:
            near(x,state(case['dated'][str(t)]),1.e-10)
        if t<3:
            u = data[f'i{i}_{tag}'][(8**t-1)//7+rank]
            z = rd.ot.operating(m,x,u,*((.15,.99) if tag=='joint3' else (0.,None)))
            rank = rank*8+TAPES[:,t]//2
        else:
            z = polynomial(m,x,[a[t-3] for a in bank])
        if t+1 in REST:
            rows = case['links'][str(t+1)]
            near(x,state(rows),1.e-10)
            for k in rows[0]['current']:
                near(z[k],[r['current'][k] for r in rows],1.e-10)
        x = m.successors(x,z)[np.arange(4),TAPES[:,t]]
    near(x,state(case['dated']['24']),1.e-10)
    for t in REST:
        days = [case['dated'][str(t)],*case['runs'][str(t)]]
        require(len(days)==8 and all(len(day)==4 for day in days),'All restarts')
        # Directly evaluate all realized states, even beyond the first failed date.
        rows = sum(days,[])
        x = state(rows)
        for lo in (0,16):
            s = slice(lo,lo+16)
            z = f(x[s])
            for k in rows[0]['current']:
                near(z[k],[r['current'][k] for r in rows[s]])
            y = m.successors(x[s],z)
            n = min(16,28-lo)
            draws = TAPES[:,t:t+7].T.ravel()[lo:lo+n]
            near(y[np.arange(n),draws],x[lo+4:lo+4+n])


def sample(m,f,case):
    """Unmerged 16-way check on tape 0 at t3,20,24. Recalculate intertemporal FOCs."""
    strict = 0
    for t in (3,20,24):
        r = case['dated'][str(t)][0]
        x = state([r])
        z = f(x)
        y = m.successors(x,z)[0]
        g = f(y)
        for k,v in euler(m,x,z,g).items():
            near(v[0],r['raw'][k])
        legacy = [rd.ca.fa.detail(m,x,z),rd.ca.fa.detail(m,y,g)]
        strict += int(min(np.min(b['floor']) for b in legacy)>0.)
        book = rd.ca.detail(m,y,g)
        near(book['floor'],r['branch_floor'])
        near(book['peak'],r['branch_ledger'])
        near(book['rush_gap'],r['future_gap'])
        near(book['temporary'],r['future_extra'])
    return strict


def cross_counts(out):
    """Failure mechanisms can overlap. Test actual rows, not maxima of a group."""
    counts = np.zeros((2,3),int)
    audit = rd.validate(read(rd.OUT))
    for key,job in audit['jobs'].items():
        for i,entry in job['stocks'].items():
            file = out/f'{key}_i{i}.json'
            require(digest(file)==entry['sha256'],'Private record')
            details = read(file)
            for tag in ('baseline','joint3'):
                case = details[tag]
                for j,t in enumerate(('20','24')):
                    for day in [case['dated'][t],*case['runs'][t]]:
                        for r in day:
                            require(len(r['branch_floor'])==len(r['branch_ledger'])==16,'Full ledger')
                            failures = [k for k,v in r['raw'].items() if abs(v)>1.e-8]
                            counts[j] += [int(bool(failures)),
                                          int(any(k.startswith('E35.') for k in failures)),
                                          int('stock_interior' in failures)]
    np.testing.assert_array_equal(counts,[[394,394,276],[426,426,343]])
    print('All, bond, storage failures on restart rows',counts.tolist())


def local(base,out):
    a = rd.collect(out)
    require(a==read(rd.OUT),'Public/private summaries')
    counts = [0,0]
    for role,policy in rd.PLAN['roles'].items():
        m,f = rd.ot.c.load(base/'夜间推进_20261223',policy)
        for sign in (0,14):
            key = f'{role}_{sign}'
            p = base/'高库存持续降载_20261223'/'高库存求解D'/key/'joint.npz'
            require(digest(p)==a['jobs'][key]['D'],'Frozen D')
            with np.load(p,allow_pickle=False) as data:
                for i in STOCK:
                    raw = read(out/f'{key}_i{i}.json')
                    near(state(raw['centres']),data[f'curve{i}_main_state'][np.array(DATES)-3])
                    for tag in ('baseline','joint3'):
                        check_forward(m,f,data,tag,i,sign,raw[tag])
                        counts[0] += sample(m,f,raw[tag])
                        counts[1] += 3
            print(key,'checked',flush=True)
    print('Positive legacy margins in unmerged sample',*counts)


if __name__=='__main__':
    if '--cross-counts' in sys.argv:
        cross_counts(Path(sys.argv[2]))
    elif '--local' in sys.argv:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
