"""#673. Ex ante forecasts, information changes and realised output by process."""
from pathlib import Path
import numpy as np
from . import dispatch_intent_states as state, dispatch_spot_split as split
from .record import require

FILES=list(dict.fromkeys([*state.FILES,*split.FILES,Path(__file__).resolve()]))
PARENT=dict(D='D',S='D',A='A',A0='A')
P=('basis','premium','rule','innovation')
Q=('plan','tilt','rule','innovation')


def mean(y):
    require(y.ndim==1 and len(y) in (8,64) and np.isfinite(y).all(),'Complete eight-way groups')
    return np.repeat(y.reshape(-1,8).mean(1),8)


def measure(before,after):
    return np.column_stack([*(np.log(after[k]/before[k]) for k in ('spot','q','plant_stock')),
                            np.log(after['forward']/after['spot'])])


def compute(p,rows):
    """Use D and A as the two parent information sets, even in surprise arms."""
    out={}
    require(set(rows)==set(PARENT),'Four linked scenarios')
    for arm,old in PARENT.items():
        a,b=rows[arm]
        anchor,f=rows[old]
        for k in a:
            np.testing.assert_array_equal(a[k],anchor[k])
            np.testing.assert_array_equal(a[k],np.repeat(a[k][::8],8))
        w=p.beta*(f['producer']/a['producer'])**(-p.gamma[1])
        h=a['planned']
        require(min(h.min(),w.min())>0.,'Positive next plan and producer discount')
        gap=mean(w*(h-f['q']))
        diff=h-mean(w*f['q'])/mean(w)
        worst=max(float(np.max(abs(x))) for x in (gap,diff))
        require(worst<=1.e-8,'Parent production Euler condition')
        price=dict(zip(P,(np.log(u/v) for u,v in (
            (a['forward'],a['spot']), (mean(f['spot']),a['forward']),
            (mean(b['spot']),mean(f['spot'])), (b['spot'],mean(b['spot'])))),strict=True))
        quantity=dict(zip(Q,(np.log(u/v) for u,v in (
            (h,a['q']), (mean(f['q']),h), (mean(b['q']),mean(f['q'])), (b['q'],mean(b['q'])))),strict=True))
        route=split._log_parts(a['q'],b['q'],{k:b[k]-a[k] for k in state.ROUTES},'Three processes')
        market=measure(a,b)
        for part,i in ((price,0),(quantity,1),(route,1)):
            np.testing.assert_allclose(sum(part.values()),market[:,i],rtol=0.,atol=1.e-10)
        out[arm]=dict(market=market,price=price,quantity=quantity,route=route,
                      active=(b['defer']>1.e-8).astype(float),worst=worst)
    return out
