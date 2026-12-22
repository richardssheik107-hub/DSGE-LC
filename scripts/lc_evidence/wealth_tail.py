"""Re-express a signed dispatch T6 policy with prior consumption-ratio identities."""
import numpy as np
from . import dispatch_tail as tail
from .record import require

dp = tail.dr.dp
rat = dp.oi.op.au.rat
js = rat.js


def build(m):
    require(len(m.real)==6 and len(m.hedges)==5 and rat.INDEX==17, 'Signed T6')
    check = parity = 0.
    tables = []
    for k in rat.BLOCKS:
        rows = []
        for stack in (m.real,m.hedges):
            n = len(stack)-k
            if n<0:
                rows.extend(np.zeros((len(stack[0]),1)))
                continue
            D = rat.denominator(m,n,k)
            inv = D**(-1)
            for i in range(len(stack[0])):
                u = rat.coefficient(stack,i,n,k)
                b = u*D
                check = max(check,float(np.max(abs((b*inv-u).v))))
                rows.append(rat.pack(b,len(m.real)-k))
        tables.append(np.array(rows))
    for stack in (m.real,m.hedges):
        for d,a in enumerate(stack,1):
            mask = (js.indices(d)==rat.INDEX).sum(axis=1)%2==1
            parity = max(parity,float(np.max(abs(a[:,mask]))))
    require(check<1.e-13 and parity<1.e-13, 'Odd terms or coefficient mismatch')
    return tables,dict(coefficient_gap=check,odd_risk_max=parity)


class Rule(rat.Frozen):
    def __init__(self,m):
        super().__init__(m,False)
        self.tables,self.meta = build(m)
        self.price_only = self.tables[0][[4,*rat.OWNERS]]
        for a in [*self.tables,self.price_only]:
            a.setflags(write=False)

    def evaluate(self,z,only_price=False):
        obj = self.price_only if only_price else self.tables[0]
        det = rat.evaluate_table(z,obj,6)
        levels = 1+(det[:,1:] if only_price else det[:,rat.OWNERS])
        require(np.min(levels)>0., 'Nonpositive denominator consumption')
        den = levels.prod(axis=1,keepdims=True)
        idx = slice(4,5) if only_price else slice(None)
        output = det[:,:1].copy() if only_price else det
        for j,power in enumerate(rat.POWERS,1):
            mat = self.tables[j][idx]
            add = rat.evaluate_table(z,mat,6-2*j) if j<3 else mat.T
            output += add / den**power
        return output
