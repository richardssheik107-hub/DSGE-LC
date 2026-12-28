"""#670. The same local Newton update with fixed state, omitting unused state columns."""
from pathlib import Path
import numpy as np
from . import live_tree as tree, dispatch_warm_start as warm
from .record import require

FILES=list(dict.fromkeys([*warm.FILES,Path(tree.__file__).resolve(),Path(__file__).resolve()]))


class Local:
    def __init__(self,t):
        require(t.ns==27 and t.nu==32 and type(t).block is tree.Tree.block and 'block' not in vars(t),
                'Canonical 27/32 derivative')
        self.t=t
        self.residual=t.residual
        self.calls=0
        self.parity=0.
        self.verified=0

    def block(self,x,v,child):
        require(child is None and v.shape==(len(x),32),'Fixed-state leaf only')
        n=len(x)
        step=tree.P['step']
        u=(v[:,None,:]+1j*step*np.eye(33,32)).reshape(n*33,32)
        z=np.repeat(x.astype(complex),33,axis=0)
        r=self.residual(z,u).reshape(n,33,32)
        jac=r[:,:32].imag.transpose(0,2,1)/step
        g=np.linalg.solve(jac,-r[:,-1].real[:,:,None])[:,:,0]
        if self.calls%256==0 or n!=84:
            ids=np.unique(np.array([0,n//2,n-1]))
            reference,_=self.t.block(x[ids],v[ids],None)
            self.parity=max(self.parity,float(np.max(abs(g[ids]-reference))))
            require(self.parity<=1.e-10,'Original full derivative on prespecified controls')
            self.verified+=len(ids)
        self.calls+=1
        return g,None


def initialize(t,x,v):
    local=Local(t)
    w,report=warm.initialize(local,x,v)
    report.update(blocks=local.calls,parity=local.parity,verified=local.verified)
    return w,report
