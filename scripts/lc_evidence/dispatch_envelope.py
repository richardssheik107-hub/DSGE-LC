"""#616. Exact coverage bounds for the mean change in stock per unit of prior production."""
from itertools import product
from pathlib import Path
import numpy as np
from . import dispatch_split as split
from .record import ROOT, require

REG = ROOT/'references/lc_evidence_dispatch_envelope_20261227.json'
FILES = [*split.FILES,REG,Path(__file__).resolve()]
CORNERS = np.asarray(list(product((0.,1.),repeat=4)))


def envelope(included, optional):
    x,z = np.asarray(included,float),np.asarray(optional,float)
    require(x.ndim==1 and z.shape==(len(x),4) and np.isfinite(x).all() and np.isfinite(z).all(),
            'One common denominator per transition, four optional categories')
    lo = x + np.minimum(z,0.).sum(1)
    hi = x + np.maximum(z,0.).sum(1)
    vertices = x[:,None]+z@CORNERS.T
    np.testing.assert_allclose([lo,hi],[vertices.min(1),vertices.max(1)],atol=1.e-12,rtol=0.)
    return lo,hi


def summary(actual, fixed, optional):
    lo,hi = envelope(fixed,optional)
    sign = split.sign
    obs = sign(actual)
    up = obs>0
    neg = sign(hi)<0
    can_build = sign(hi)>0
    can_draw = sign(lo)<0
    return dict(targets=len(hi),observed_build=int(up.sum()),draw_every_weight=int(neg.sum()),
                can_build=int(can_build.sum()),can_draw=int(can_draw.sum()),
                observed_build_always_draw=int((up & neg).sum()),
                observed_build_can_build=int((up & can_build).sum()),
                observed_build_no_increase=int((up & ~can_build).sum()),
                volume_outside=int(((sign(actual-lo)<0)|(sign(actual-hi)>0)).sum()))


def classify(rows, survey, rho):
    require(rho in (0.,.25,.5) and len(rows)==len(survey)==22,'Fixed target count and guarantee')
    a = lambda key:np.array([v[key] for v in rows])
    prep = a('prepared')
    client = a('toll_change')
    # #605 installed: e=.25 and tau=.5. Both the floor and E use the same survival.
    np.testing.assert_allclose(client,.5*prep,atol=1.e-11,rtol=0.)
    floor = rho*.5*.75/.25*prep
    fixed = a('free')-floor
    optional = np.stack([floor,prep-client,client,a('held')],axis=1)
    np.testing.assert_allclose([fixed+optional.sum(1),fixed+optional[:,:2].sum(1)],
                               [a('physical'),a('entitled')],atol=1.e-10,rtol=0.)
    q,stock = np.asarray(survey)[:,:2].T
    return dict(solved=summary(stock,fixed,optional),
                output_only=summary(stock,fixed+q-a('output'),optional))


def results(records):
    row = next(iter(records.values()))
    take = lambda a:[a[d] for d in split.DAYS]
    y = take(row['survey'])
    out = {'identity':classify(take(row['source_fields']),y,0.)}
    for k,v in records.items():
        rho = split.src.seller.PLAN['arms'].get(k,('identity',0.))[1]
        out[k] = classify(take(v['fields']),y,rho) if v['summary']['months']==22 else None
    return out
