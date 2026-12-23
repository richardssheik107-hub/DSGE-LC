"""Audit the derivative change, dated capacity exposure and off-tree errors separately."""
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import robust_read as rr
from scripts.lc_evidence.record import check_hashes, digest, read, require
from tests import test_lc_joint_read as jc_test
from tests.test_lc_high_read import euler, near, passed, paths

rc = rr.rc


class RobustRead(unittest.TestCase):
    def test_quartic_step(self):
        # A known quartic makes the derivative-difference correction twice
        # that of a second difference of levels. Include a mixed term too.
        m = SimpleNamespace(ns=27,nu=26,widths=np.linspace(.4,2.,27),successors=lambda x,z:x)
        axis = jc_test.KEEP
        def eq(m,x,v,child,scaled):
            a,b = (x[:,axis]/m.widths[axis])[:,[0,1]].T
            r = v.copy()
            r[:,0] -= .7*a+2.*a**2+3.*a*b-4.*b**2+1.e7*a**4
            return r
        with patch.object(rc.wp,'operating',lambda m,x,v:v), \
             patch.object(rc.cr,'dec',lambda m,x,b:x),patch.object(rc.st.c,'equations',eq):
            for h in (1.e-5,5.e-6):
                bank,_ = rc.fit(m,np.zeros(27),np.zeros(26),None,h)
                A = np.zeros((26,23))
                A[0,0] = .7
                C = np.zeros((26,276))
                C[0,0],C[0,1],C[0,23] = 2.+2.e7*h*h,3.,-4.
                near(bank[2],A)
                near(bank[3],C,4.e-11)

    def test_distances(self):
        a = np.zeros((73,26))
        b = a.copy()
        b[0,2],b[25,23],b[13,24] = -.1,.2,-.3
        self.assertEqual(rr.distances(a,b),dict(root=.1,other=.2,hedge=.3))

    def test_design_and_sensitivity(self):
        audit = rr.validate(read(rr.OUT))
        prev = rr.jr.validate(read(rr.jr.OUT))
        self.assertEqual((rc.PLAN['step'],rc.PLAN['imag'],rc.PLAN['stop']),(1.e-5,1.e-20,24))
        expected = {f'i{i}_{s}':(i,s,1.) for i in jc_test.STOCK for s in ('baseline','joint3')}
        expected['i3_half_step'] = (3,'baseline',.5)
        self.assertEqual({k:(i,s,t) for k,i,s,t in rc.jobs()},expected)
        for key,item in audit['jobs'].items():
            before = prev['jobs'][key]
            self.assertEqual(item['parent'],before['parent'])
            self.assertNotEqual(item['policy'],before['policy'])
            self.assertEqual(set(item['half']),{'root','hedge','other','curvature'})
            # A step diagnostic is not a further acceptance criterion.
            self.assertGreater(min(item['half'].values()),0.)
            a,b = [item['results'][k] for k in ('i3_baseline','i3_half_step')]
            if key in jc_test.EXTRA:
                ref,half = [before['results'][k] for k in ('i3_baseline','i3_half_step')]
                def shift(s,t):
                    return abs(s['terminal_probe']['peak']-t['terminal_probe']['peak'])
                self.assertLess(shift(a,b),shift(ref,half))

    def test_archived_regimes(self):
        for key,j in rr.validate(read(rr.OUT))['jobs'].items():
            for i in jc_test.STOCK:
                a = j['comparisons'][str(i)]
                self.assertEqual([v['n'] for v in a['exposed']],[1,16,256])
                # Exact equality only on baseline controls that never encounter
                # either operating restriction in any of their three layers.
                idle = all(v['either']==0 for v in a['exposed'])
                self.assertEqual(idle,max(a['response'].values())==0.)
                self.assertEqual(idle,key.startswith('alternative') and i in (3,4))
            for rec in j['results'].values():
                edge = rec['terminal_probe']
                self.assertEqual(sorted(edge['paths']),paths(3))
                self.assertTrue(rec['finite'] and all(passed(g) for g in rec['dated'].values()))
                self.assertFalse(rec['continuation'] or passed(edge))
                self.assertEqual(edge['failed'],list(range(8)))
                self.assertLessEqual(edge['components']['E22'],1.e-8)
                self.assertGreater(edge['components']['stock_interior'],1.e-8)
                self.assertGreater(edge['components']['E35'],1.e-8)


def derivative(m,bank,t,step):
    """Polarize in two directions separately, not by differencing diagonal coefficients."""
    ref,v,H,C = (a[t-3] for a in bank)
    E = np.eye(27)[jc_test.KEEP]*m.widths
    left,right = [[jc_test.KEEP.index(j) for j in items] for items in
                  ((12,18,25,12,18),(12,18,25,18,25))]
    def residual(x,u):
        z = rr.jr.wp.operating(m,x,u)
        y = m.successors(x,z).reshape(-1,27)
        f = rr.cr.rule(m,bank,t+1)[1](y,True)
        return rc.st.c.equations(m,x,z,f,True)
    def tangent(s):
        x = ref+s*E[left]+1.e-20j*E[right]
        u = v+s*H[:,left].T+1.e-20j*H[:,right].T
        return residual(x,u).imag/1.e-20
    # Independent partial at half the fitted step. Test in equation units.
    mixed = (tangent(step*.5)-tangent(-step*.5))/step
    Q = 2.*jc_test.dense(C)[:,left,right].T
    response = residual(np.tile(ref,(len(left),1)).astype(complex),v+1.e-20j*Q).imag/1.e-20
    near(tangent(0.),0.,1.e-9)
    near(mixed+response,0.,5.e-8)


def distances(a,b):
    d = np.abs(a-b)
    return dict(root=np.max(d[0]),hedge=np.max(d[:,24:]),other=np.max(d[:,:24]))


def initial(m,sign,i):
    x = m.base[None].copy()
    x[0,:4] += m.eps[sign]*m.p.shock_scales
    x[0,18] += jc_test.STOCK[i]*m.c0.q
    return x


def exposed(m,i,job,data):
    x = initial(m,job['sign'],i)
    rows = np.zeros(1,dtype=int)
    label = f'i{i}_baseline'
    audit = job['comparisons'][str(i)]
    require(audit['response']==distances(data[label],data[f'i{i}_joint3']),'Control differences')
    for t,r in enumerate(audit['exposed']):
        b = data[label][(8**t-1)//7+rows]
        z = rr.jr.wp.operating(m,x,b)
        capacity = m.shares[1]*z['a_mica']*np.broadcast_to(m.usable,(3,))[1]
        # Total line output includes client tonnes. The ore purchase ceiling
        # applies only to producer receipts; recover these from stock and use.
        own = (z['q_sc']-z['toll_sc'])/m.feed0[0]
        bought = z['raw_end'][:,0]-x[:,25]+own
        near(bought,z['raw_buy'][:,0])
        mica = z['q_mica']>.85*capacity
        ore = bought>.99
        near(r['max_buy'],max(bought))
        near(r['max_mica'],max(z['q_mica']/capacity))
        require((len(x),mica.sum(),ore.sum(),(mica|ore).sum())==
                tuple(r[k] for k in ('n','mica','ore','either')),'Joint exposure')
        rows = (8*rows[:,None]+np.arange(16)//2).ravel()
        x = m.successors(x,z).reshape(-1,27)


def check_archive(path,job):
    """Every row, including all branch failures. Do not just read family maxima."""
    terminal = {}
    with gzip.open(path,'rt',encoding='utf8') as stream:
        for tag,summary in job['results'].items():
            terminal[tag] = []
            for t in range(4):
                group = summary['dated'][str(t)] if t<3 else summary['terminal_probe']
                failed = []
                top = -1.
                for j,index in enumerate(range(16**t) if t<3 else group['paths']):
                    line = json.loads(next(stream))
                    row = line['result']
                    raw = row['raw']
                    require((line['tag'],line['t'],line['index'])==(tag,t,index),'History')
                    require(row['peak']==abs(raw[row['binding']])==max(map(abs,raw.values())),'Peak')
                    ok = row['peak']<=1.e-8 and row['floor']>0 and row['settlement']<=1.e-12
                    require(ok==('x' not in line),'Stored failures')
                    if not ok:
                        failed.append(j)
                    top = max(top,row['peak'])
                    if t==3:
                        terminal[tag].append(line)
                require(group['failed']==failed and group['peak']==top,'Archived group')
        require(next(stream,None) is None,'Extra histories')
    return terminal


def probes(m,tag,bank,terminal):
    records = terminal[tag]
    x = np.array([r['x'] for r in records])
    z = jc_test.polynomial(m,x,[v[0] for v in bank])
    nxt = m.successors(x,z).reshape(-1,27)
    f = jc_test.polynomial(m,nxt,[v[1] for v in bank])
    errors = euler(m,x,z,f)
    for k,value in errors.items():
        near(value,[r['result']['raw'][k] for r in records])
    return [int(np.sum(np.maximum.reduce([abs(v) for k,v in errors.items()
                                        if k.startswith(s)])>1.e-8))
            for s in ('E35','stock_interior','E22')]


def local(base):
    root = base/'高库存持续降载_20261223'
    audit = rr.validate(read(rr.OUT))
    count = np.zeros(3,dtype=int)
    for key,job in audit['jobs'].items():
        src,out = root/'高库存求解D'/key,root/'高库存复核D2'/key
        old = root/'高库存求解B'/key
        solved = read(src/'solve.json')
        check_hashes(solved,rc.FILES)
        require(job==read(out/'audit.json') and job['nodes']==digest(out/'nodes.jsonl.gz')
                and job['solve']==digest(src/'solve.json') and job['policy']==solved['policy']
                ==digest(src/'joint.npz') and solved['source']==digest(old/'solve.json')
                and job['parent']==solved['parent']==digest(old/'centred.npz'),'Signatures')
        terminal = check_archive(out/'nodes.jsonl.gz',job)
        m,_ = rr.ot.c.load(base/'夜间推进_20261223',rr.hs.PLAN['roles'][job['role']])
        with np.load(src/'joint.npz',allow_pickle=False) as saved:
            half = distances(saved['i3_half_step'],saved['i3_baseline'])
            half['curvature'] = np.max(abs(saved['curve3_main_square']-saved['curve3_half_square']))
            require(job['half']==half,'Step check')
            for i in jc_test.STOCK:
                exposed(m,i,job,saved)
            for tag,i,s,factor in rc.jobs():
                prefix = f'curve{i}_'+('main' if factor==1. else 'half')
                cols = [prefix+'_'+k for k in ('state','value','slope','square')]
                require(solved['cases'][tag]['curve']==cols,'Bank assignment')
                bank = [saved[k] for k in cols]
                if s=='baseline':
                    for t in (3,4,23):
                        derivative(m,bank,t,1.e-5*factor)
                jc_test.verify(m,job['sign'],i,s,3,saved[tag],bank,job['results'][tag])
                count += probes(m,tag,bank,terminal)
        print(key,'checked',flush=True)
    print('288 probe violations by family: E35, inventory, E22',count.tolist())
    require(count.tolist()==[288,288,0],'Terminal diagnostics')


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
