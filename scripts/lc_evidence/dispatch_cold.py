"""Compare an authorized #625 cold replay with the published aggregate."""

import argparse
import math
from pathlib import Path

from . import dispatch_release as release


COLD_REUSE = {('guards', rule, 'both_half', 'reused') for rule in release.RULES}


def _field(path):
    name = ''
    for key in path:
        name += f'[{key}]' if type(key) is int else ('.' if name else '') + key
    return name or '$'


def differences(published, cold):
    """Return differing field paths from the public schema, with no input values."""
    mismatches = []

    def visit(a, b, path):
        if path in COLD_REUSE:
            if type(b) is not int or b != 0:
                mismatches.append(_field(path))
        elif type(a) is not type(b):
            mismatches.append(_field(path))
        elif type(a) is dict:
            for key in sorted(a):
                sub = (*path, key)
                if key not in b:
                    mismatches.append(_field(sub))
                else:
                    visit(a[key], b[key], sub)
            if b.keys() - a.keys():
                mismatches.append(_field((*path, '<unexpected-field>')))
        elif type(a) is list:
            for i, value in enumerate(a):
                sub = (*path, i)
                if i >= len(b):
                    mismatches.append(_field(sub))
                else:
                    visit(value, b[i], sub)
            if len(b) > len(a):
                mismatches.append(_field((*path, '<unexpected-item>')))
        elif type(a) is float:
            if not math.isfinite(b) or a.hex() != b.hex():
                mismatches.append(_field(path))
        elif a != b:
            mismatches.append(_field(path))

    visit(published, cold, ())
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private', type=Path, required=True, help='Authorized cold replay directory')
    args = parser.parse_args()
    try:
        root = args.private.resolve(strict=True)
        if not root.is_dir() or root.is_relative_to(release.ROOT):
            raise ValueError('Private archive required')
    except Exception:
        parser.exit(1, '#625 cold input rejected at --private.\n')
    try:
        published = release.read(release.PUBLIC)
        release.verify(published)
    except Exception:
        parser.exit(1, '#625 public aggregate validation failed.\n')
    try:
        cold = release.project(root)
    except Exception:
        parser.exit(1, '#625 cold archive projection failed.\n')
    mismatches = differences(published, cold)
    if mismatches:
        parser.exit(1, '#625 cold aggregate differs at:\n  ' + '\n  '.join(mismatches) + '\n')
    try:
        release.verify(cold)
    except Exception:
        parser.exit(1, '#625 cold aggregate validation failed.\n')
    print('#625 cold aggregate matches with zero both_half reuse.')


if __name__ == '__main__':
    main()
