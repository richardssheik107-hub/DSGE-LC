"""#815. Frozen five-window market scoring on complete paired #708 addresses."""
from pathlib import Path

import numpy as np

from . import dispatch_dependence_scores as two, dispatch_forecast_score as one
from . import dispatch_sequence_release as monthly
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_dispatch_arrival_trial_20261229.json'
FILES = list(dict.fromkeys([*monthly.FILES,*one.FILES,Path(two.__file__).resolve(),
                            ROOT/'references/lc_evidence_dispatch_dependence_20261229.json',
                            REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_arrival_metrics.py']))
DAYS = ('2025-02','2025-08','2025-12','2026-03','2026-04')
FIELDS = ('spot','output','stock','basis')
SIZES = (512,512,512,4096,512)
TIE = 1.e-10
MODES = ('direction','close')
FEATURES = ('per_month','both_months','joint_per_month','joint')
TRANSITIONS = ('retained','gained','lost')


def _array(value, shape):
    require(not np.ma.isMaskedArray(value),'Explicit observations at every registered address')
    a = np.asarray(value)
    require(a.shape==shape and a.dtype.kind in 'fiu' and np.isfinite(a).all(),
            'Finite real market levels in the registered branch layout')
    return a


def _months(a,y):
    """Apply #708 to original monthly changes, never to the cumulative panel."""
    by_month = monthly.matches(a,y)
    close = by_month & (abs(a-y)<=monthly.GAP)

    def features(z):
        joint = z.all(axis=2)
        return dict(per_month=z,both_months=z.all(axis=1),
                    joint_per_month=joint,joint=joint.all(axis=1))

    return dict(direction=features(by_month),close=features(close))


def _counts(masks):
    return {mode:{what:x.sum(axis=0).tolist()
                  for what,x in row.items()} for mode,row in masks.items()}


def _address_change(old,new):
    transitions = {}
    for kind in TRANSITIONS:
        subset = {}
        for mode in MODES:
            pairs = ((what,old[mode][what],new[mode][what]) for what in FEATURES)
            if kind=='retained':
                subset[mode] = {k:x&y for k,x,y in pairs}
            elif kind=='gained':
                subset[mode] = {k:~x&y for k,x,y in pairs}
            else:
                subset[mode] = {k:x&~y for k,x,y in pairs}
        transitions[kind] = _counts(subset)
    return transitions


def _first(a,y):
    # Every group of eight second-month children inherits one first draw.
    sample = a[::8,0]
    p = one.metrics(sample,y[0],np.zeros(4))
    v = sample.mean(axis=0)-y[0]
    return dict(addresses=len(sample),absolute_error=abs(v).tolist(),squared_error=(v*v).tolist(),
                direction=p['direction'].tolist(),joint_direction=bool(p['joint_sign']),
                joint_close=bool(p['joint_close']),branch_joint_close=float(p['probability']),
                energy=float(p['energy']),distance=float(p['distance']),half=float(p['half_spread']),
                mean_point_loss=float(p['point']),branch_absolute_error=abs(sample-y[0]).mean(0).tolist())


def _scores(a,y,masks):
    # #811 keeps first and second basis as two quote-day levels, with the
    # other three second-date observations measured from the original base.
    paths,actual = two.cumulative(a),two.cumulative(y)
    energy = {}
    for k,cols in two.BLOCKS.items():
        sub,ref = paths[...,list(cols)],actual[...,list(cols)]
        distance,half = two.energy(sub,ref)
        require(np.isfinite([distance,half]).all() and distance>=half-TIE,'Finite #811 energy score')
        energy[k] = dict(score=float(distance-half),distance=float(distance),half=float(half))
    return dict(two_month=energy,monthly=_counts(masks),first=_first(a,y))


def _stack(rows, key, mode, what):
    return np.asarray([r[key][mode][what] for r in rows])


def _pool(windows, arm):
    rows = [w[arm] for w in windows]
    sizes = np.asarray([w['addresses'] for w in windows])
    two_month = {k:{m:float(np.mean([r['two_month'][k][m] for r in rows]))
                    for m in ('score','distance','half')} for k in two.BLOCKS}
    monthly_out = {}
    for mode in MODES:
        row = {}
        for item in FEATURES:
            v = _stack(rows,'monthly',mode,item)
            denominator = sizes.reshape((-1,)+(1,)*(v.ndim-1))
            row[item] = dict(addresses=v.sum(axis=0).tolist(),
                             equal_window_share=one.fraction((v/denominator).mean(axis=0)),
                             windows=(v>0).sum(axis=0).tolist())
        monthly_out[mode] = row
    firsts = [r['first'] for r in rows]
    first = dict(mae=np.mean([p['absolute_error'] for p in firsts],axis=0).tolist(),
                 rmse=np.sqrt(np.mean([p['squared_error'] for p in firsts],axis=0)).tolist(),
                 direction=np.sum([p['direction'] for p in firsts],axis=0).tolist(),
                 joint_direction=sum(p['joint_direction'] for p in firsts),
                 joint_close=sum(p['joint_close'] for p in firsts),
                 branch_joint_close=float(np.mean([p['branch_joint_close'] for p in firsts])),
                 energy=float(np.mean([p['energy'] for p in firsts])),
                 mean_point_loss=float(np.mean([p['mean_point_loss'] for p in firsts])),
                 branch_mae=np.mean([p['branch_absolute_error'] for p in firsts],axis=0).tolist())
    return dict(two_month=two_month,monthly=monthly_out,first=first)


def _pooled_address_change(windows):
    sizes = np.asarray([q['addresses'] for q in windows])
    result = {}
    for kind in TRANSITIONS:
        rows = [q['address_change'][kind] for q in windows]
        result[kind] = {}
        for mode in MODES:
            result[kind][mode] = {}
            for what in FEATURES:
                v = np.asarray([q[mode][what] for q in rows])
                denominator = sizes.reshape((-1,)+(1,)*(v.ndim-1))
                result[kind][mode][what] = dict(addresses=v.sum(axis=0).tolist(),
                                                equal_window_share=one.fraction((v/denominator).mean(axis=0)))
    return result


def _gates(windows, change):
    def keeps(mode):
        return all(not w['old']['monthly'][mode]['joint'] or w['new']['monthly'][mode]['joint']>0
                   for w in windows)

    # Improvements at the pre-declared tolerance are ties, while losses
    # at that tolerance do not fail a no-worsening requirement.
    delta = change['two_month_energy']
    return dict(full_improved=delta['four'] < -TIE,
                stock_improved=delta['stock'] < -TIE,
                pq_no_worse=delta['pq'] <= TIE,
                basis_no_worse=delta['basis'] <= TIE,
                original_joint_direction_kept=keeps('direction'),
                original_joint_close_kept=keeps('close'),
                first_output_mae_no_worse=change['first_mae'][1] <= TIE)


def compare(dates,old,new,truth):
    """A JSON-ready score for all five complete matched two-month windows.

    Row j in each old/new window must identify the same history, validated
    by the caller. Input columns are monthly dlogP, dlogQ, dlogS and b.
    passed covers only the quantitative gates in this module.
    """
    spec = read(REG)
    require(spec['id']==815 and tuple(spec['dates'])==DAYS==dates
            and monthly.EPS==TIE and monthly.GAP==.01
            and tuple(monthly.rows.MARKET)==FIELDS,'Original #815 calendar, order and #708 thresholds')
    require(all(len(p)==len(DAYS) for p in (old,new,truth)),'Require all five market windows')
    windows = {}
    with np.errstate(over='raise',invalid='raise'):
        for day,n,a,b,y in zip(DAYS,SIZES,old,new,truth,strict=True):
            a,b = (_array(x,(n,2,4)) for x in (a,b))
            y = _array(y,(2,4)).astype(np.float64,copy=False)
            for x in (a,b):
                require(np.array_equal(x[:,0,:],np.repeat(x[::8,0,:],8,axis=0)),
                        'All eight descendants must share the same first-month realization')
            a,b = (x.astype(np.float64,copy=False) for x in (a,b))
            masks = (_months(a,y),_months(b,y))
            first,second = (_scores(x,y,m) for x,m in zip((a,b),masks,strict=True))
            energies = {k:second['two_month'][k]['score']-first['two_month'][k]['score'] for k in two.BLOCKS}
            first_err = [j-i for i,j in zip(first['first']['absolute_error'],
                                           second['first']['absolute_error'],strict=True)]
            windows[day] = dict(addresses=n,old=first,new=second,
                                change=dict(two_month_energy=energies,first_mae=first_err),
                                address_change=_address_change(*masks))
        points = list(windows.values())
        pooled = {arm:_pool(points,arm) for arm in ('old','new')}
        change = dict(two_month_energy={k:float(np.mean([v['change']['two_month_energy'][k] for v in points]))
                                        for k in two.BLOCKS},
                      first_mae=np.mean([v['change']['first_mae'] for v in points],axis=0).tolist())
        checks = _gates(points,change)
    return dict(dates=list(DAYS),fields=list(FIELDS),passed=all(checks.values()),gates=checks,
                windows=windows,equal_window=dict(**pooled,change=change),
                address_change=_pooled_address_change(points))

