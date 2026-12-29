"""Check the unmodified 25 Dec archive plus the three 27 Dec public registers.

Run as python -m scripts.archive_lc_catalog. Do not rewrite the v1 receipts:
they are inputs to the signed delivery and stochastic experiments.
"""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from . import archive_lc_data as archive

ADDITIONS = archive.PUBLIC/'20261227'/'source_registers.csv'
SHA = 'fb057baeb38cf4490d735dc7efd87925c430f0d28fb95475e586ab0c151a7cb3'


def split(files):
    """Every scanned path must match exactly one register and its LF digest."""
    archive.require(archive.file_sha(ADDITIONS, True) == SHA, 'Supplement digest')
    names = {v['path'] for v in archive.records(ADDITIONS)}
    base = [r for r in files if r['path'] not in names]
    extra = [r for r in files if r['path'] in names]
    archive.require(len(files) == len({v['path'] for v in files}) and
                    len(base) == 44 and len(extra) == len(names) == 3, 'Incomplete catalogue')
    archive.require(archive.encoded(extra) == ADDITIONS.read_bytes().replace(b'\r\n', b'\n'),
                    'Supplementary files changed')
    archive.require(archive.encoded(base) == (archive.PUBLIC/archive.ARCHIVE[0]).read_bytes()
                    .replace(b'\r\n', b'\n'), 'Original files changed')
    return base, extra


def original():
    # An isolated instance keeps the original verifier, survey, official and
    # private receipt checks intact. Its v1 enumeration always checks BOTH sets.
    spec = spec_from_file_location('lc_archive_v1', archive.__file__)
    instance = module_from_spec(spec)
    spec.loader.exec_module(instance)
    instance.inventory = lambda: split(archive.inventory())[0]
    return instance


def verify():
    original().verify_public()
    print('3 additional public source registers verified, 47 CSVs total')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--survey-archive', type=Path)
    cli.add_argument('--study', type=Path)
    cli.add_argument('--destination', type=Path)
    args = cli.parse_args()
    if args.study or args.destination:
        if args.survey_archive or not (args.study and args.destination):
            cli.error('Specify study and destination together without survey-archive')
        original().prepare(args.study, args.destination, False)
    else:
        verify()
        if args.survey_archive:
            archive.verify_surveys(args.survey_archive)
