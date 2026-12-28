"""#684. Exact hit-count probabilities under two monthly reference laws."""

from math import fsum, isclose
from pathlib import Path

import numpy as np

from .record import require


FILES = [Path(__file__).resolve()]
LETTERS = 8


def _independent(events, hits):
    counts = np.array([1], dtype=object)
    total = 1
    for event, hit in zip(events, hits, strict=True):
        counts = np.convolve(counts, np.array([len(event) - hit, hit], dtype=object))
        total *= len(event)
    return counts, total


def _calendar(events, dates):
    # Two preceding letters are enough for either observation horizon.
    state = np.ones((LETTERS, LETTERS, 1), dtype=object)
    total = LETTERS**2
    previous = dates[0] - 1
    for event, day in zip(events, dates, strict=True):
        missing = day - previous - 1
        if missing == 1:
            # Forget the oldest letter. Introduce one unused month's draw.
            state = np.broadcast_to(state.sum(axis=0)[:, None, :], state.shape)
            total *= LETTERS
        elif missing >= 2:
            # Both retained letters are fresh. Earlier unobserved draws
            # integrate to one and need no state or denominator factors.
            state = np.broadcast_to(state.sum(axis=(0, 1)), state.shape)
            total *= LETTERS**2

        mask = np.broadcast_to(event.reshape((-1, LETTERS, LETTERS)), (LETTERS, LETTERS, LETTERS))
        next_state = np.zeros((LETTERS, LETTERS, state.shape[-1] + 1), dtype=object)
        for letter in range(LETTERS):
            selected = mask[:, :, letter, None]
            next_state[:, letter, :-1] += np.where(selected, 0, state).sum(axis=0)
            next_state[:, letter, 1:] += np.where(selected, state, 0).sum(axis=0)
        state = next_state
        total *= LETTERS
        previous = day
    return state.sum(axis=(0, 1)), total


def pmf(events, endings, shared):
    """Return count probabilities from zero hits to all months having a hit.

    Each event is one flat Boolean vector. For a month ``d``, 64 rows use
    letters at ``d-1,d`` and 512 rows use ``d-2,d-1,d``, with the last letter
    varying fastest. All rows have equal marginal probability. With
    ``shared=True``, overlapping windows use the same independent calendar
    letters, including unobserved months. Otherwise dates draw independently.
    """
    require(isinstance(shared, (bool, np.bool_)), 'Choose one of the two reference laws')
    require(len(endings) == len(events), 'One ending month for every event')
    require(all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in endings),
            'Integer calendar month identifiers')
    dates = tuple(int(d) for d in endings)
    require(all(a < b for a, b in zip(dates[:-1], dates[1:], strict=True)), 'Strictly increasing ending months')
    require(all(isinstance(v, np.ndarray) and v.dtype.kind == 'b' and v.shape in ((64,), (512,)) for v in events),
            'One complete 64- or 512-row Boolean event per month')
    if not dates:
        return np.array([1.])
    hits = [int(np.count_nonzero(v)) for v in events]
    counts, total = _calendar(events, dates) if shared else _independent(events, hits)
    first = sum(i * c for i, c in enumerate(counts))
    require(all(total % len(v) == 0 for v in events), 'Each uniform monthly grid divides the probability denominator')
    expected = sum(h * (total // len(v)) for v, h in zip(events, hits, strict=True))
    require(len(counts) == len(events) + 1 and all(c >= 0 for c in counts) and sum(counts) == total and first == expected,
            'Exact normalization and marginal hit mean')
    result = np.fromiter((c / total for c in counts), dtype=float, count=len(counts))
    require(isclose(fsum(result), 1., rel_tol=1.e-15, abs_tol=0.) and
            isclose(fsum(i * p for i, p in enumerate(result)), expected / total, rel_tol=1.e-15, abs_tol=0.),
            'Returned probabilities preserve mass and marginal hit mean')
    return result
