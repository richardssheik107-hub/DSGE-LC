"""#705. Exogenous reference under exactly the same marginal receiving schedule."""
from pathlib import Path
import numpy as np
from . import dispatch_booking_problem as problem
from .record import require

FILES=[*problem.FILES, Path(__file__).resolve()]


class Fixed(problem.Booking):
    def __init__(self,t,x,v,j):
        super().__init__(t,x,v,j)
        require(self.m.c0.flexible>0.,'Fixed original positive flexible reference')
        self.seed[j-1][:,32]=self.m.c0.flexible/self.m.qref

    def equations(self,x,z,children,scaled):
        eq=self.inner.equations(x[:,:27],z,children,scaled)
        if 'booking' not in z:
            return eq
        constraint=self.m.u*(z['booking']-self.m.c0.flexible)
        return np.column_stack((eq,constraint/(self.m.pref if scaled else 1.)))
