"""Ordered movement screen — analytic cases and optional licensed proof replay."""
import argparse
import csv
import json
from pathlib import Path
import unittest
from tests.lc_live_highs import setUpModule  # Isolate SciPy's process-wide HiGHS scheduler.

import numpy as np

from scripts.lc_evidence import delivery_movement as m, delivery_movement_check as verify
from scripts.lc_evidence.record import mapped, rows, read, require, months


def problem(amount=50.,fixed=False):
    # A historical stock of zero with positive production of the first line
    # forces its current retention to zero. The other lines are unconstrained.
    q = np.full(3,100.)
    out = np.zeros((5,4))
    out[:,0] = 100.
    zero = np.zeros(3)
    tape = m.e.history.Sample(zero,zero,q,q,out,out,np.array([1,2,4]),2).validate()
    anchor = np.array([1.,0.,0.,0.])
    rates = np.zeros((2,4,2))
    rates[:,1,0] = 1.
    share = [1.-amount/100.,amount/100.,0.,0.]
    if fixed:
        p=m.e.Task(tape,(0.,0.),'joint','free',np.array([0.,amount]),q[:2],q[:2],anchor)
    else:
        p=m.e.Task(tape,(0.,0.),'joint','free',np.array([amount]),q[:1],q[:1])
    prior=dict(kind='possible',rates=rates.ravel().tolist(),
               weights=[anchor.tolist(),share] if fixed else [share])
    return p,prior,m.Controls(anchor,np.zeros(4),np.ones(4),1.,int(fixed))


class MovementTests(unittest.TestCase):
    def test_actual_known_minimum(self):
        for fixed in (False,True):
            p,prior,c=problem(40.,fixed)
            result=m.solve(p,c,prior)
            verify.check(p,c,result)
            self.assertAlmostEqual(result['lower'],.4,places=7)
            self.assertAlmostEqual(result['upper'],.4,places=7)
            self.assertEqual(result['state'],'possible')

    def test_below_required_survival(self):
        p,prior,c=problem(50.,True)
        restricted=m.Controls(c.anchor,c.lower,c.upper,.25,1)
        result=m.solve(p,restricted,prior)
        verify.check(p,restricted,result)
        self.assertEqual(result['state'],'excluded')
        result['lower']-=.02
        with self.assertRaises(ValueError):
            verify.check(p,restricted,result)

    def test_share_box_with_no_assignment(self):
        p,prior,c=problem(50.)
        fixed=m.Controls(c.anchor,c.anchor,c.anchor,.9,0)
        result=m.solve(p,fixed,prior)
        verify.check(p,fixed,result)
        self.assertEqual(result['state'],'excluded')
        self.assertIsNone(result['upper'])

    def test_flat_and_empty_suffix(self):
        p,prior,c=problem(0.)
        answer=m.solve(p,c,prior)
        verify.check(p,c,answer)
        self.assertEqual(answer['upper'],0.)
        one=m.Controls(c.anchor,c.lower,c.upper,1.,1)
        self.assertEqual(m.tv(np.array([c.anchor]),one),0.)

    def test_exit_masses_preserve_tv(self):
        rng=np.random.default_rng(485)
        for _ in range(12):
            w=rng.dirichlet(np.ones(4),size=2)
            law=rng.dirichlet(np.ones(3),size=4)
            mixed=w[:,:,None]*law
            self.assertAlmostEqual(np.maximum(0.,mixed[1]-mixed[0]).sum(),
                                   verify.total_variation(*w))

    def test_scalar_form(self):
        for proxy in (False,True):
            p,_,c=problem(10.,proxy)
            split=np.array([[.1]*8,[.9]*8])
            A,b,_=m.build(p,c,split)
            left,right=verify.rows_of(p,c,split)
            np.testing.assert_allclose(A,left,atol=1.e-13)
            np.testing.assert_allclose(b,right,atol=1.e-13)

    def test_public(self):
        r=m.validate(m.read(m.OUT))
        self.assertEqual(r['attempted'],2040)
        self.assertEqual(r['records'],15600)
        r['cases'][0]['outcomes'][0]+=1
        with self.assertRaises(ValueError):
            m.validate(r)



def independent_controls(study,version,dataset,regime,design):
    """Rebuild the reference ranges using the single later printing for all months."""
    loc=study/'真实校准_20261225'/('工艺延后'+version)/'th_editions.csv'
    history=mapped([r for r in rows(loc,read(m.e.LATE)['local_sha256']['th_editions.csv'])
                    if r['report']=='th0828'],'month')
    before=months('2024-07','2026-06')
    raw={t:np.array([int(history[t][r]) for r in m.e.ROUTES]) for t in [*before,'2026-07']}
    mix={t:x/x.sum() for t,x in raw.items()}
    proxy=int(design=='july_proxy')
    anchor=mix['2026-07' if proxy else '2026-06']
    require(np.array_equal(dataset.anchor,anchor),'Reference assignment')
    if regime=='unrestricted':
        require(dataset.skip==proxy and dataset.limit==1 and np.all(dataset.lower==0.)
                and np.all(dataset.upper==1.),'Unrestricted movements')
        return
    core=regime=='core'
    allowed=[t for t in before if not core or t>='2025-10']
    active=[(a,b) for a,b in zip(allowed,allowed[1:])
            if not core or (a[:4]==b[:4] and b!='2026-03')]
    norms=[1.-sum(min(u,v) for u,v in zip(mix[a],mix[b])) for a,b in active]
    values=np.array([anchor,*[mix[t] for t in allowed]])
    require(len(active)==(6 if core else 23) and abs(dataset.limit-max(norms))<1.e-12
            and np.array_equal(values.max(0),dataset.upper)
            and np.array_equal(values.min(0),dataset.lower) and dataset.skip==proxy,
            'Reference transitions and unchanged contemporary limits')


def audit(study=None,parents=(),folders=()):
    from scripts.lc_evidence.delivery_movement_check import check
    report = m.validate(read(m.OUT))
    if study is None:
        return dict(checked=report['attempted'],private=False)
    require(len({p.resolve() for p in folders})==2,'Separate archives')
    for v,base,path in zip('AB',parents,folders,strict=True):
        require(not path.resolve().is_relative_to(m.ROOT) and read(path/'audit.json')==report,
                'Verified archive location')
        prior,data,specs,labels,lookup = m.samples(study,v,base)
        for (design,regime),c in specs.items():
            independent_controls(study,v,c,regime,design)
        def table(k):
            return rows(path/k, report['local_sha256'][k])
        require(table('moves.csv')==[{k:str(a) for k,a in z.items()} for z in labels],
                'Observed history dates')
        previous={(m.e.key(r),r['design'],r['h']):r['status'] for r in prior}
        panels=table('panels.csv')
        require(m.summarize(panels)==report['cases'],'All public rows')
        prior_limit = csv.field_size_limit(32*1024**2)
        try:
            proofs={tuple(z[k] for k in m.KEY):z for z in table('proofs.csv')}
        finally:
            csv.field_size_limit(prior_limit)
        require(len(proofs)==report['attempted'],'All continuations')
        for z in panels:
            require(previous[m.e.key(z),z['design'],z['h']]==z['prior'],'No lost retrospective failures')
            if z['prior']!='possible':
                require(z['state']==z['prior'] and z['upper']==z['lower']=='','Excluded history')
                continue
            cert=proofs.pop(tuple(z[k] for k in m.KEY))
            result=json.loads(cert['proof'])
            p=m.problem(z,data,lookup)
            q,d=check(p,specs[z['design'],z['range']],result)
            require(q==float(cert['tonnes']) and d==float(cert['charge'])
                    and z['state']==result['state'] and int(z['nodes'])==result['nodes'] and
                    all(z[k]==('' if result[k] is None else str(result[k])) for k in ('lower','upper')),
                    'Every conditional movement certificate')
        require(not proofs,'No duplicate proof')
    return dict(checked=report['attempted'],private=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('study','parent_a','parent_b','a','b'):
        cli.add_argument('--'+k,type=Path,required=True)
    a=cli.parse_args()
    print(audit(a.study,(a.parent_a,a.parent_b),(a.a,a.b)))
