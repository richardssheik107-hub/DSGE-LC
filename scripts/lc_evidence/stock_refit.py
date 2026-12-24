"""Isolated G6 re-solves for the previously specified stock adjustment contrasts.

Only the incremental cost of changing unpledged inventory moves. No policy
trained at another coefficient is used for initialization or evaluation.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path

from . import feed_jet as fj
from .record import close, require

REFERENCE = "same_all_peak_4_joint_buffer"
FACTORS = (4, 1, 0)
FILES = [*fj.FILES, Path(__file__).resolve()]


def key_of(s):
    require(s in FACTORS, "unplanned coefficient")
    return f"same_all_peak_{s}_joint_buffer"


@contextmanager
def design(s):
    """Expose a new calendar key to the existing factories in this worker only."""
    key = key_of(s)
    parent = fj.CASES[REFERENCE]["key"]
    name = key.removesuffix("_joint_buffer")
    pq = fj.pq
    case = dict(pq.CASES[parent], inventory=s)
    if name in pq.CASES:
        require(pq.CASES[name] == case, "other parameter changed")
    old_keys, old_cases, old_specs = pq.KEYS, pq.CASES, fj.CASES
    try:
        pq.KEYS = list(dict.fromkeys([*old_keys, name]))
        pq.CASES = {**old_cases, name: case}
        fj.CASES = {**old_specs, key: dict(key=name, storage=True)}
        m = fj.model(fj.CASES[key])
        check(m, s)
        yield key
    finally:
        pq.KEYS, pq.CASES, fj.CASES = old_keys, old_cases, old_specs


def check(m, s):
    require(m.ns == 27 and m.storage and m.interior and m.carry and not m.delayed
            and m.nu == 26 and m.npositive == 24 and m.l == 2, "G6 interior")
    close(m.factor, float(s), 1.e-13)
    close(m.kI, s*m.c0.spot/m.c0.q, 1.e-13)
    close(m.kR, m.c0.spot, 1.e-13)
    close(m.kB, m.c0.spot, 1.e-13)
    close(m.ded, m.tau*m.c0.commitment*(1-m.e+m.e/m.p.inventory_survival)/m.c0.q, 1.e-13)
    close(max(abs(m.feed0-(m.shares-m.ded*m.mix)[:2]*m.c0.q)), 0., 1.e-13)
    require(tuple(m.p.shock_scales) == (.0025, .01, .01, .01) and
            tuple(m.p.shock_names) == ('z_omega', 'z_m', 'z_pj', 'z_kappa') and
            (m.now, m.later, m.end) == (.25,.5,.25) and
            len(set(map(tuple, m.eps))) == 16 and m.eps.shape == (16,4) and
            (abs(m.eps) == 1).all() and (m.prob == 1/16).all(), "full kernel")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--factor', type=int, required=True, choices=(1, 0))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with design(args.factor) as key:
        engine = fj.engine(key)
        engine.FILES = FILES
        engine.solve(args.root/'series'/key, 6, args.resume)
