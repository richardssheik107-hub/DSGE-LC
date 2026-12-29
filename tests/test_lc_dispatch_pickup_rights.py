import unittest
import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_pickup_rights as p


def fixture():
    # A customer claim is distinct from seller stock and from new reservations.
    a=np.ones((64,2))
    w=.4*a
    free=.15*a
    reserved=.25*w/p.A
    stock=free+reserved+p.R*w
    batch=.75*w+reserved
    picked=w+(p.A-1.)*p.R*w
    flex=a-batch+(p.A-1.)*free
    x=dict(q=a,orders=w,picked=picked,flex=flex,prev_physical=stock,physical=stock,
           free=free,prev_free=free,batch=batch,toll=batch/2,unassigned=a-batch)
    s=stock[0,0]
    return x,p.accounts(x),np.array([1.,1.,s,s,1.,s])


class Rights(unittest.TestCase):
    def test_transfer(self):
        x,s,v=fixture()
        x['picked'][0,0]+=.0001
        with self.assertRaises(AssertionError):
            p.accounts(x)

    def test_paid_does_not_create_free_stock(self):
        x,s,v=fixture()
        shift=np.array([0.,.015,-.022])
        sold=x['picked'][0]+p.A*shift[:-1]-shift[1:]
        inventory=s[0,:,4]+shift
        np.testing.assert_allclose(inventory[1:],p.A*inventory[:-1]+1.-sold-x['flex'][0])
        np.testing.assert_allclose(inventory-s[0,:,3]-shift-s[0,:,1]-s[0,:,2],.15)
        np.testing.assert_allclose(np.diff(inventory),[.015,-.037])

    def test_direct_flow_inequalities(self):
        x,s,v=fixture()
        v[3]+=.01
        v[5]+=.02
        for anticipatory in (True,False):
            lhs,rhs=p.constraints(x,s,anticipatory)
            c,u,d,k,e=.03,(-.034 if anticipatory else .018),.013,.002,-.005
            viol=lhs@np.array([c,u,d,k,e])-rhs[0]@v
            orig=x['picked'][0]
            pickup=orig+np.array([-d,p.A*d-e])
            flex=x['flex'][0]+[c-u,min(u,p.A*u)-k]
            inv=[v[2]]
            for g in pickup+flex:
                inv.append(p.A*inv[-1]+1.-g)
            error=np.diff(inv)-np.diff(v[[2,3,5]])
            np.testing.assert_allclose(viol[[-11,-10,-6,-5]],np.column_stack((-error,error)).ravel()-.01)
            for j,slot in enumerate([-12,-7]):
                left=inv[j+1]-(s[0,j+1,4]-s[0,j+1,0])-[d,e][j]
                self.assertAlmostEqual(viol[slot],[max(0.,u),k][j]-left)

    def test_envelope(self):
        x,s,v=fixture()
        out=p.window(x,s,(v,)*3,False)
        self.assertEqual({out[k] for k in p.CHECKS},{64})
        v[3]+=.03
        v[5]-=.09
        row=p.window(x,s,(v,)*3,False)
        self.assertEqual(row['paid_only'],0)

    def test_bound(self):
        x,s,v=fixture()
        v[[1,4]]+=.2
        lower=p.missing(x,s,v,v)
        self.assertGreater(lower,0.)
        values=[]
        for adv in (False,True):
            lhs,rhs=p.constraints(x,s,adv)
            # Extra regular dispatch at the second date, end backlog removed.
            m=np.delete(lhs,2,axis=0)
            b=np.delete(rhs[0]@v,2)
            answer=linprog([0,0,0,-1,0],A_ub=m,b_ub=b,bounds=(None,None))
            if answer.success:
                values.append(answer.fun)
        self.assertTrue(values)
        self.assertAlmostEqual(min(values),lower)

    def test_siblings(self):
        # Individually feasible d1 intervals but disjoint across second shocks.
        mat=np.vstack([np.eye(3),-np.eye(3)])
        rhs=np.tile([1.,1.,.1,0.,0.,0.],(64,1))
        rhs[::2,2]=1.
        rhs[::2,5]=-.9
        self.assertEqual(p.base.common([p.common(rhs,mat)]),32)
