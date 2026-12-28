"""#697. Evaluate a covariance upper certificate exactly on stored binary data."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import numpy as np
from .record import require

FILES=[Path(__file__).resolve()]
CORNERS=tuple(product((-1,1),repeat=2))


def exact(x):
    require(np.isfinite(float(x)),'Finite real witness')
    return Fraction.from_float(float(x))


def mean(x):
    return sum(x,Fraction(0))/len(x)


def cov(y):
    a,b=zip(*y,strict=True)
    return mean([g*h for g,h in y])-mean(a)*mean(b)


def upward(x):
    b=float(x)
    if exact(b)<x:
        b=float(np.nextafter(b,np.inf))
    require(exact(b)>=x,'Conservative float')
    return b


def projection(row):
    origin=tuple(map(exact,row['unchanged']))
    radius=tuple(map(exact,row['radii']))
    u=tuple(map(exact,row['response']['nearest']['unit_control']))
    require(len(origin)==len(u)==len(radius)==2 and min(radius)>0 and max(map(abs,u))<=1,
            'Two bounded unit coordinates')
    a=tuple(tuple(exact(x)*r for x,r in zip(line,radius,strict=True)) for line in row['slope'])
    def point(w):
        return tuple(c+p*w[0]+q*w[1] for c,(p,q) in zip(origin,a,strict=True))
    return tuple(point(w) for w in CORNERS),point(u)


def expand(vertices,budget):
    require(budget>=0,'Nonnegative symmetric error allowance')
    if budget==0:
        return vertices
    return tuple((x+a*budget,y+b*budget) for x,y in vertices for a,b in CORNERS)


def check(vertices,c,z):
    """The independent floating optimizer supplies only a feasible witness."""
    require(len(vertices)==len(z)>=2 and all(len(row) in (4,16) for row in vertices),
            'All original corners and all optional residual corners')
    c=exact(c)
    z=list(map(exact,z))
    offset=mean(z)
    z=[v-offset for v in z]
    require(not sum(z),'Exactly centered in rational arithmetic')
    return mean([max((g+b-c)**2-2*v*(g-b)+v*v for g,b in points)
                 for v,points in zip(z,vertices,strict=True)])/4
