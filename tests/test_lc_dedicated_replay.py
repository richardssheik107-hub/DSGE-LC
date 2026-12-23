"""Separate-line capacity and branch tests, plus an optional hash-checked state recount."""
import argparse
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dedicated_replay as dr
from scripts.lc_evidence.record import read, require, rows


class Dedicated(unittest.TestCase):
    def test_same_line_capacity_can_hide_a_deficit(self):
        # The same 0.37 tonnes on line 1 fit its pooled 0.40 capacity,
        # yet one split exceeds own 0.32 and the other exceeds toll 0.08.
        s=np.array([.4,.35,.25])
        m=SimpleNamespace(p=SimpleNamespace(inventory_survival=1.),shares=s,mix=s,
                          c0=SimpleNamespace(q=1.,commitment=.4),
                          usable=1.,share=.25,e=.25,tau=.5)
        x=np.zeros((2,27))
        x[:,19]=.4
        x[:,18]=[.1,.3]
        z=dict(ds=np.array([.5,.5]))
        for j,k in enumerate(dr.fa.ROUTES):
            z['a_'+k]=np.ones(2)
            z['q_'+k]=np.full(2,.37 if not j else .2)
            z['toll_'+k]=np.array([.04,.10]) if not j else np.full(2,.04)
        a=dr.margins(m,x,z)
        np.testing.assert_allclose(a[:,0],[-.01,.05])
        np.testing.assert_allclose(a[:,3],[.04,-.02])
        np.testing.assert_allclose(a[:,6],[.1,-.1])
        self.assertTrue((a[:,:3]+a[:,3:6]>0.).all())

    def test_zero_or_hidden_negative(self):
        data=np.ones((4,10))
        data[:,8:]=0.
        clean=dr.summary(data)
        self.assertTrue(dr.status(True,{'child':clean,'leaf':clean}))
        self.assertFalse(dr.status(False,{'child':clean,'leaf':clean}))
        data[0,:2]=-1
        data[1,6]=0
        data[2,8]=2*dr.LIMIT
        data[3,9]=2*dr.CASH
        bad=dr.summary(data)
        self.assertEqual((bad['invalid'],bad['any_line']),(4,1))
        self.assertFalse(dr.status(True,{'child':clean,'leaf':bad}))

    def test_inventory_margins_and_priority_supply(self):
        for spec in dr.fa.fj.CASES.values():
            if not spec['storage']:
                continue
            m=dr.fa.fj.model(spec)
            x=m.center[None].copy()
            y=m.positive_anchor[None].copy()
            h=np.zeros((1,3))
            for slot in (0.,.01,1.):
                def flow(a,b):
                    return dr.sl.c.recover(m,a,b,h,[.05,.15,.03],slot)
                z=flow(x,y)
                b=dr.sl.ca.detail(m,x,z)
                self.assertAlmostEqual(b['priority_output'][0],(z['q']-z['toll']-z['earmarked'])[0],12)
                self.assertLessEqual(b['window_used'][0]+z['hurry'][0],b['priority_output'][0])
                eps=2.e-7
                dx,dy=np.zeros_like(x),np.zeros_like(y)
                dx[0,18]=dy[0,17]=eps
                prev=(flow(x+dx,y)['extra']-flow(x-dx,y)['extra'])/(2*eps)
                end=(flow(x,y+dy)['extra']-flow(x,y-dy)['extra'])/(2*eps)
                self.assertAlmostEqual(prev[0],-m.p.inventory_survival*(1.-m.share)*z['U'][0],9)
                self.assertAlmostEqual(end[0],-m.share*z['U'][0],9)

    def test_public(self):
        r=dr.validate(read(dr.OUT))
        for role in r['roles'].values():
            for name,series in role['data'].items():
                n=sum(b['n'] for b in series.values())
                self.assertEqual(n,120 if name=='event' else 60)
                self.assertEqual(sum(b['leaf']['n'] for b in series.values()),256*n)

    def test_cannot_revive_or_drop_failures(self):
        r=read(dr.OUT)
        r['roles']['reference']['data']['event']['hard25']['new_fail']=[]
        with self.assertRaises(ValueError):
            dr.validate(r)
        r=read(dr.OUT)
        r['roles']['alternative']['data']['ladder']['s0_f1']['leaf']['n']-=1
        with self.assertRaises(ValueError):
            dr.validate(r)


def key(row):
    return row['source'],row['tag'],int(row['index'])


def recount(folder):
    v=dr.collect(folder)
    require(v==read(dr.OUT),'Local archive mismatch')
    count=0
    for role,r in v['roles'].items():
        starts=rows(folder/role/'starts.csv',r['local_sha256']['starts.csv'])
        states=rows(folder/role/'states.csv',r['local_sha256']['states.csv'])
        require(len(starts)==180 and len(states)==180*272,'All branches')
        series={}
        for row,(coord,table) in zip(starts,groupby(states,key=key),strict=True):
            require(coord==key(row) and coord not in series,'Identity')
            source,tag,i=coord
            g=r['data'][source][tag]
            require(row['old']==str(i not in g['old_fail']) and float(row['link'])<=dr.PLAN['link'],
                    'Original status or link')
            series[coord]={}
            bad=False
            for (level,sz),(label,rr) in zip(dr.PLAN['levels'].items(),groupby(table,
                                                     key=lambda a:a['level']),strict=True):
                vals=list(rr)
                require(label==level and [int(h['branch']) for h in vals]==list(range(sz)),
                        'Every transition in order')
                x=np.array([[float(a[k]) for k in dr.KEYS+['floor','peak','cash']] for a in vals])
                series[coord][level]=x
                lost=(x[:,:8]<=0).any() or (x[:,8]>dr.LIMIT).any() or (x[:,9]>dr.CASH).any()
                require(lost==(i in g[level]['failed']),'Per level failure')
                bad=bad or lost
                count+=sz
            passes=(row['old']=='True' and not bad)
            require(row['now']==str(passes) and passes==(i not in g['new_fail']),'No failure deletion')
        for source,groups in r['data'].items():
            for tag,g in groups.items():
                for level in dr.PLAN['levels']:
                    t=g[level]
                    q=np.vstack([v[level] for c,v in series.items() if c[:2]==(source,tag)])
                    require(q.shape==(t['n'],10) and q.min(0)[:8].tolist()==[*t['minimum'],t['floor']]
                            and q.max(0)[8:].tolist()==[t['peak'],t['cash']]
                            and (q[:,:7]<=0).sum(0).tolist()==t['nonpositive']
                            and (q[:,:6].min(1)<=0).sum()==t['any_line']
                            and ((q[:,:8].min(1)<=0)|(q[:,8]>dr.LIMIT)|
                                 (q[:,9]>dr.CASH)).sum()==t['invalid'],'Recount disagreement')
    print('Verified continuation rows',count)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--local',type=Path,required=True)
    recount(cli.parse_args().local)
