"""Strict entry point for checking each archived #714 lane, without a fresh A solve."""
import argparse
from pathlib import Path
import re

from . import dispatch_exposure_review as review
from .record import read, require, digest

solve = review.solve


def classify(record, payload):
    """Keep exception receipts disjoint from archived numerical candidates."""
    require(type(record.get('passed')) is bool, 'Explicit Boolean verdict')
    if 'error' in record:
        require(set(record) == {'error', 'detail', 'passed'} and not record['passed']
                and isinstance(record['error'], str) and isinstance(record['detail'], str)
                and not payload.is_file(), 'Separate failure record without solution')
        return False
    require(set(record) == {'passed', 'checks', 'sha', 'trace', 'stop'}
            and type(record['checks']['passed']) is bool and isinstance(record['stop'], str)
            and isinstance(record['sha'], str) and re.fullmatch('[0-9a-f]{64}', record['sha'])
            and payload.is_file() and digest(payload) == record['sha'], 'One intact solution record')
    return True


def preflight(root, lane):
    place = root/'runs714'/f'lane{lane}'
    require(lane in range(8) and place.resolve() == root.resolve()/'runs714'/f'lane{lane}',
            'One original lane')
    history = []
    exceptions = 0
    for date in solve.DAYS:
        folder = place/date
        require(folder.resolve() == place.resolve()/date, 'Signed opening')
        item = folder/'trial.json'
        exceptions += int(not classify(read(item), folder/'final.npz'))
        history.append(digest(item))
    require(len(history) == 22 and read(place/'index.json') ==
            dict(id=714, lane=lane, records=history, edition='A'), 'All 22 original attempts')
    return exceptions


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--lane', type=int, choices=range(8), required=True)
    args = cli.parse_args()
    failures = preflight(args.root, args.lane)
    review.verify(**vars(args))
    require(preflight(args.root, args.lane) == failures, 'Unchanged A classification')
    print('Archived exceptions', failures)
