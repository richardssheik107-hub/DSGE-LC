"""#661. Paired accumulation and net exit at the registered market clock."""
from pathlib import Path

import numpy as np

from . import dispatch_joint_screen as prior
from .record import require


FILES = list(dict.fromkeys([*prior.FILES, Path(__file__).resolve()]))
EPS, BAND = prior.EPS, prior.BAND
N, BUILDS = 22, 11
FIELDS = ('price', 'output', 'stock_log', 'basis')
NONSTOCK = [0, 1, 3]


def _array(a, shape, error):
    require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype.kind in 'fiu'
            and np.isfinite(a).all(), error)
    return a.astype(np.float64, copy=False)


def _sign(x):
    return (x>EPS).astype(np.int8)-(x< -EPS)


def _same_direction(a, b):
    return np.all((np.sign(a)==np.sign(b)) | ((np.abs(a)<=EPS)&(np.abs(b)<=EPS)))


def _survey(base, truth):
    """Reconcile the two #646 inputs on the unchanged 22-date steel roster."""
    m = prior.market
    days = m.DATES
    require(len(days) == N and tuple(sorted(set(days))) == tuple(days), 'Original 22-date roster')
    surveys = []
    for edition in ('A','B'):
        panel = m.old.score.seq.market.panel(Path(base).parent,edition)
        expected_truth = m.market.observed(panel,days,'steel')
        require(np.array_equal(expected_truth,truth), 'Same observed market outcomes in both editions')
        surveys.append(np.stack([m.old.physical.survey(panel[d],0.) for d in days]))
    require(np.array_equal(*surveys), 'Original physical survey agrees in A and B')
    observed = _array(surveys[0],(N,5),'Complete finite survey balances')
    require(np.all(observed[:,0]>0.) and np.allclose(observed[:,0],np.exp(truth[:,1]),atol=EPS,rtol=0.)
            and _same_direction(observed[:,1],truth[:,2])
            and np.allclose(observed[:,2],observed[:,0]-observed[:,1],atol=EPS,rtol=0.),
            'Same production denominator, inventory direction and net exit identity')
    return observed[:,1:3]


def _change(old, new):
    return dict(reference=old,candidate=new,gain=new & ~old,loss=old & ~new)


def _error(old, new, actual):
    gain = np.abs(old-actual)-np.abs(new-actual)
    direction = _sign(gain)
    return dict(improved=direction>0,tied=direction==0,worsened=direction<0)


def _date(old, new, actual, a, b, stock, net_exit):
    ratio = np.expm1(old[:,2]),np.expm1(new[:,2])
    require(_same_direction(a,ratio[0]) and _same_direction(b,ratio[1])
            and np.allclose(a*ratio[1],b*ratio[0],atol=EPS,rtol=1.e-8),
            'Common inherited stock and production scale at each matched branch')
    old_sign,new_sign = (_sign(x)==_sign(actual) for x in (old,new))
    old_close = old_sign & (np.abs(old-actual)<=BAND)
    new_close = new_sign & (np.abs(new-actual)<=BAND)
    below_old,below_new = a<stock-EPS,b<stock-EPS
    above_old,above_new = a>stock+EPS,b>stock+EPS
    cross_up,cross_down = below_old & above_new,above_old & below_new
    paired_price_output_basis = new_close[:,NONSTOCK].all(1)
    return dict(
        market={label:_error(old[:,j],new[:,j],actual[j]) for j,label in enumerate(FIELDS)},
        joint_sign=_change(old_sign.all(1),new_sign.all(1)),
        joint_close=_change(old_close.all(1),new_close.all(1)),
        stock=dict(error=_error(a,b,stock),mean_error=_error(a.mean(keepdims=True),b.mean(keepdims=True),stock),
                   reaches=_change(~below_old,~below_new),
                   exact=_change(~(below_old|above_old),~(below_new|above_new)),
                   cross_up=cross_up,cross_down=cross_down,
                   cross_up_joint_market=cross_up & paired_price_output_basis),
        net_exit=_error(np.exp(old[:,1])-a,np.exp(new[:,1])-b,net_exit),
    )


def _summary(rows):
    # Each date contributes once, even when it has eight times as many leaves.
    if isinstance(rows[0],dict):
        return {key:_summary([r[key] for r in rows]) for key in rows[0]}
    return dict(support=sum(int(r.any()) for r in rows),mass=sum(float(r.mean()) for r in rows))


def evaluate(base, reference, candidate, truth, old_stock, new_stock):
    """Compare matched 64 or 512 branches per date with common denominators.

    ``support`` counts dates with at least one eligible paired history.
    ``mass`` sums their equal-history fractions by date, in month units.
    Strict crossings exclude hits within EPS; ``reaches`` includes them.
    Net exit is current production less the stock change, which includes
    any storage loss and therefore does not measure actual shipments.
    """
    target = _array(truth,(N,4),'Finite four-variable observations for 22 targets')
    require(all(isinstance(series,(list,tuple)) and len(series)==N
                for series in (reference,candidate,old_stock,new_stock)), 'Complete paired 22-date window')
    pairs = []
    for old,new,a,b in zip(reference,candidate,old_stock,new_stock,strict=True):
        require(isinstance(old,np.ndarray) and old.ndim==2 and len(old) in (64,512),
                'Registered 64- or 512-history date')
        n = len(old)
        pairs.append((*[_array(x,(n,4),'Complete paired four-variable branch arrays') for x in (old,new)],
                      *[_array(x,(n,),'Aligned normalized physical stock change arrays') for x in (a,b)]))
    with np.errstate(over='raise',invalid='raise',under='ignore'):
        actual = _survey(base,target)
        builds = actual[:,0]>EPS
        require(int(builds.sum())==BUILDS, 'All eleven actual accumulation dates')
        rows = [_date(old,new,y,a,b,stock,net_exit)
                for (old,new,a,b),y,(stock,net_exit) in zip(pairs,target,actual,strict=True)]
    subsets = dict(all=rows,build=[r for r,keep in zip(rows,builds,strict=True) if keep])
    return {key:dict(n=len(series),**_summary(series)) for key,series in subsets.items()}
