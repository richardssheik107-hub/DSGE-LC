"""Integer support of finite rational ± innovation histories, from zero exogenous coordinates."""
from fractions import Fraction
from itertools import product
from math import gcd

from .pre_state_economy import PLAN
from .record import require

LAW = ((4,5),(3,4),(7,10),(4,5))


def numerator(a,b,tape):
    """Forward in calendar order. Denominator after n innovations is 100*b**(n-1)."""
    v = 0
    for j,e in enumerate(tape):
        require(abs(e)==1, 'Only signed unit draws')
        v = a*v + e*b**j
    return v


def decode(a,b,n,val):
    """Remove the oldest innovation first via the residue modulo b."""
    require(1<a<b and gcd(a,b)==1 and n>0,'Coprime AR')
    tape = []
    for j in reversed(range(n)):
        power = a**j
        sign = 1 if (val-power)%b==0 else -1
        require((val-sign*power)%b==0,'Impossible sign word')
        tape.append(sign)
        val = (val-sign*power)//b
    require(val==0,'Excess remainder')
    return tape


def nearest(a,b,depth):
    """Minimum absolute numerator, exploiting independent sign flips of two blocks."""
    require(gcd(a,b)==1 and 1<a<b and depth>=1,'Law')
    pool = {1:[1]}
    # All sum magnitudes are distinct modulo the global sign.
    for n in range(2,(depth+1)//2+1):
        v = b**(n-1)
        new = sorted(abs(v+sgn*a*z) for z in pool[n-1] for sgn in (-1,1))
        require(len(new)==1<<(n-1) and new[0]>0
                and all(y>x for x,y in zip(new,new[1:])), 'Magnitude support')
        pool[n] = new
    rows = []
    for n in range(1,depth+1):
        if n==1:
            best = 1
        else:
            h = n//2
            left,right = pool[h], pool[n-h]
            A,B = a**(n-h),b**h
            i = j = 0
            best = b**n
            # A forward recurrence from the first h dates gives A*left+B*right.
            # Opposite signs always yield a weakly smaller absolute value.
            while i < len(left) and j < len(right):
                z = A*left[i]-B*right[j]
                best = min(best,abs(z))
                if z<0:
                    i += 1
                else:
                    j += 1
        require(best>0 and gcd(best,b)==1 and gcd(best,a)==1,'Nonzero residue')
        tape = decode(a,b,n,best)
        require(numerator(a,b,tape)==best,'Witness')
        if n<=PLAN['brute_steps']:
            require(best==min(abs(numerator(a,b,t)) for t in product((-1,1),repeat=n)),
                    'Direct check')
        rows.append(dict(a=a,b=b,n=n,minimum=best,denominator=100*b**(n-1),
                         word=''.join('+' if k>0 else '-' for k in tape)))
    return rows


def exact():
    by_rate = {k:nearest(*k,PLAN['exact_steps']) for k in dict.fromkeys(LAW)}
    out = []
    for n in range(1,PLAN['exact_steps']+1):
        row = [by_rate[k][n-1] for k in LAW]
        distances = [Fraction(r['minimum'],r['denominator']) for r in row]
        d = max(distances)
        out.append(dict(n=n, joint=float(d), distance=list(map(float,distances)),
                        numerator=d.numerator, denominator=d.denominator))
    return out,[r for k in by_rate for r in by_rate[k]]


def verify(out):
    require([v['n'] for v in out]==list(range(1,PLAN['exact_steps']+1)), 'Integer grid')
    for r in out:
        v = Fraction(r['numerator'],r['denominator'])
        require(v>0 and float(v)==r['joint']==max(r['distance'])
                and r['distance'][0]==r['distance'][3], 'Rational support')
