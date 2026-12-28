"""#707. Own-route monthly growth from the signed Tonghui primary production."""

from pathlib import Path

import numpy as np

from . import dispatch_process_clock as clock, dispatch_route_scale as scale
from .record import read, require


DAYS = tuple(clock.joint.DAYS)
ROUTES = clock.ROUTES
FILES = list(dict.fromkeys([*clock.FILES, *scale.FILES, Path(__file__).resolve()]))


def observed(base) -> np.ndarray:
    """Return 22 rows of retrospective Tonghui log growth for sc, mica, salt.

    Divide each target's physical production by that route's actual previous
    calendar month. Unscored months may supply a lag level. Reconcile the
    route sum to the separately signed market table. Measure own-route growth
    from edition B and check it against #681's result. Both editions describe
    the same source observations.
    """
    prior = tuple(clock._previous(day) for day in DAYS)
    require(len(DAYS) == len(set(DAYS)) == 22
            and DAYS == tuple(scale.prior.test.advance.DAYS) == tuple(clock.calendar.WINDOWS['all'])
            and prior == tuple(clock.calendar.PRIOR[day] for day in DAYS)
            and ROUTES == ('sc', 'mica', 'salt'), 'Original #675/#681 dates, natural parents and route order')
    base = Path(base)
    needed = set(DAYS) | set(prior)
    levels, main = clock._read(base.parent, 'B', read(clock.routes.OUT), read(clock.market.OUT), needed)
    clock._window(levels, main, DAYS)
    past = np.stack([levels[day] for day in prior])
    present = np.stack([levels[day] for day in DAYS])
    result = np.log(present / past)
    _, reference = scale.empirical(base)
    require(result.shape == (22, 3) and np.isfinite(result).all()
            and np.array_equal(result, reference), 'Edition B growth matches the signed #681 observations')
    return result
