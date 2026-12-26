"""Read-only replay of the nine 2026-12-26 release certificates.

Run from the repository root with Python 3.11, the evidence dependencies and Poppler.
No solver reruns, publication switches, or private values in the console output.
"""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import unittest


NAMES = ('vintage', 'clock', 'balance', 'calendar', 'firms', 'extension',
         'weekly', 'movement', 'refinement')


def validate():
    from .record import ROOT, check_hashes
    expected = {
        "scripts/lc_evidence/record.py": "e815c158950e05fbc0a6c243d75268f38cd7e8da562376b0cb218fece571b83d",
        "data/catalog/20261226/month_coverage.csv": "7d61d805fddecc28cf8e245a45f4befea945ceb13877dd049649331842f29def",
        "data/catalog/20261226/survey_coverage.csv": "6c2191d66fe482b4e81d8ca11faf7de5f3fc5356a33c6cc63daac851dd2aa2fa",
        "docs/validation/lc_evidence_delivery_balance_20261226.json": "d1a9d2dd85c64ee0e7cbba59f612f8e044a0f30c1da7f835e43201ab100cf576",
        "docs/validation/lc_evidence_delivery_calendar_20261226.json": "be50aa3c203c81ed5e6db60dd91220ffd7f81b4a8c25b15b3e55c5a08dc5e459",
        "docs/validation/lc_evidence_delivery_clock_20261226.json": "7e884fa3d4b097e792a43e7df70d64c031a3bcc85f107423353c4ae07112798d",
        "docs/validation/lc_evidence_delivery_extension_20261226.json": "5c39ca70e5618243c0bde560578cdb83f7d74a79419e5eaa89524e0b12c9d5b7",
        "docs/validation/lc_evidence_delivery_firms_20261226.json": "d41eec6f7b0364fd505a816176d82e9ce01576a9d23678a76551acf77b352259",
        "docs/validation/lc_evidence_delivery_movement_20261226.json": "ae0cd33c4d5b7f085ae4e10997d4a6da5141a68677c998b03bdf920e57b93caa",
        "docs/validation/lc_evidence_delivery_refinement_20261226.json": "8d8b094e3cd087002648a6795ebbb145b99d928f18ce7b227760646e209f537f",
        "docs/validation/lc_evidence_delivery_vintage_20261226.json": "3b3d91ab52d6240d457e7441f1d5c2cab38fc994fea7da4c5b427de4890bec40",
        "docs/validation/lc_evidence_delivery_weekly_20261226.json": "fb07ab55e82809a25a498fe9ba5d7cef9c709f691cf6cb9be0b19e13450808fb",
        "references/lc_evidence_delivery_balance_20261226.json": "86a93b7469cf3b109a13befdea5effdbf3edc8ba17d19c98af86b38b69d43752",
        "references/lc_evidence_delivery_calendar_20261226.json": "efa7fe0973b7c75aaadf60259ee4a6fe38d46679bdcc9f490e7ff1ebfe51bbc0",
        "references/lc_evidence_delivery_clock_20261226.json": "e235d83c8ea118656e6ac2f3bf15936f4e594a727b3648cdc658986672cecb06",
        "references/lc_evidence_delivery_extension_20261226.json": "6994cb3ed8647f9f6adec6b0f26db2500afa51a569b969f99b69446702c9d58a",
        "references/lc_evidence_delivery_firms_20261226.json": "cda2717e51741a2fb3b3f7b4964de1bbb474a7d3565f16c54afb97337395298f",
        "references/lc_evidence_delivery_movement_20261226.json": "94a5ec90cdaa3dc68c42949410bb6940b471c1608e570d35ec315f14428492fa",
        "references/lc_evidence_delivery_refinement_20261226.json": "83a6ced284e02159c1f71bf9294c17ca8a9d479c3a019056acef8f434e0b3855",
        "references/lc_evidence_delivery_vintage_20261226.json": "9a739097f0f19d095296143024f95a4fc537dc3a3a9a688f78a1fa486ba14a72",
        "references/lc_evidence_delivery_weekly_20261226.json": "eb996c7a10cf0979f87aac73ab1b567b6aa0d66fb53579bbe7c120597c704a97",
        "scripts/lc_evidence/delivery_balance.py": "6087bc4ec1d2da112ebe11cf5a830196ad24667dcb1086c006a9d4db82b75bad",
        "scripts/lc_evidence/delivery_balance_check.py": "81c3bc911e9ac7cdcae16cbe71d4e920ea3e391ebbb204f7073006f5c4260850",
        "scripts/lc_evidence/delivery_calendar.py": "95d9520fe4812d84d0520a5469ff26eecd6daf78283b5564c1f2b4a896349fba",
        "scripts/lc_evidence/delivery_clock.py": "8566382d0982e641a37285bc0bdca6afee8b7ceb29f7f4b16f81a2b8a1c36bb3",
        "scripts/lc_evidence/delivery_extension.py": "da28d3e06ae5db1915a5ff699bf983fc49f48ce4198cd1402de7f99c06f2dea2",
        "scripts/lc_evidence/delivery_extension_check.py": "797f56e4a27b7a040ceedd7a841c802b01ab029665d1ee8b80161f3f84ea9e85",
        "scripts/lc_evidence/delivery_firms.py": "1abfb049cf967762506fef3fde23a466027326e0db34e1f61240d33e328171b3",
        "scripts/lc_evidence/delivery_movement.py": "824a509a579c8cee9913fce77187f1726c22406923c49434b138139bb8da07b9",
        "scripts/lc_evidence/delivery_movement_check.py": "a16b48e3d0bdbfa270694f4ae5ea73f4cd618de913b1c1f9ba3b8096c6c5c805",
        "scripts/lc_evidence/delivery_refinement.py": "afa281513b72a153b00d4ba73553d5fd9de0cb2bc8c7fdb93da3a0b1d44d1766",
        "scripts/lc_evidence/delivery_refinement_check.py": "4f613f1b9305c93b0cce9cf4da70708adecc7219982fc491084b843ad4f556b0",
        "scripts/lc_evidence/delivery_vintage.py": "5be31037edca09afb37028f0004b957b9801c997f3fb109ae136859d6b939453",
        "scripts/lc_evidence/delivery_weekly.py": "27b513aa71cac3f7e131390ee1c2bba66e7286d93aeb4affb1ccad6bf6de950f",
        "tests/test_lc_delivery_balance.py": "ef1fb2a439b5da0e40acc5c206cce6bcaff3f3de2d7d9acff836579fef8ad7aa",
        "tests/test_lc_delivery_calendar.py": "80c3aa84123db52454c67d944a8972a7696ca2f802660fc34c764397892c64c3",
        "tests/test_lc_delivery_clock.py": "16ea9be9e7c1277f437d79cb2e7552e4c854d47eb6a9079f316f837648a195ab",
        "tests/test_lc_delivery_extension.py": "8e8e230d1c92ffdf9bb171f5b775ef947a44c76b74b3e62a19ceab1911ecef80",
        "tests/test_lc_delivery_firms.py": "4df1b11a75f43982afec56853a015bf4c8f8f93eb76b99e7a1bf8678756ae63f",
        "tests/test_lc_delivery_movement.py": "fe5f0481b316b7d77c3bf484321d38392b0dd7afd4e1c5e9db4ac1ba5473d296",
        "tests/test_lc_delivery_refinement.py": "e45b8881151fd205f9d66a1fd833abd0d42b83030dd227cbae356a1f9d3b21d1",
        "tests/test_lc_delivery_vintage.py": "9b6ca27265a0a2a224c5dca38232517dadb7f6f54abf19ba889492dbce16eb45",
        "tests/test_lc_delivery_weekly.py": "3b05d4c289f75b48e2a3461815ebc90bb0309d1a9f1bcb6d97cfa67b749eafff"
    }
    check_hashes({'sha256_lf': expected}, [ROOT/key for key in expected])
    return len(expected)


def read_only_sources(root):
    if not (root / 'AGENTS.md').is_file():
        raise ValueError('Run from the repository root.')
    sys.path.insert(0, str(root))
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'


def pair(root, directory):
    return tuple(root / (directory + version) for version in 'AB')


def check_balance_vectors(study, module, folders):
    import numpy as np
    from scripts.lc_evidence import delivery_balance_check as independent

    def prove(matrix, rhs, box, primal, dual, floor):
        module.require(primal.shape == box.shape and dual.shape == rhs.shape and
                       np.isfinite(primal).all() and np.isfinite(dual).all() and
                       primal.min() >= 0. and dual.max() <= 0. and
                       (primal-box).max() <= 1.e-8 and (matrix@primal-rhs).max() <= 1.e-9,
                       'Archived vector feasibility')
        charge = dual @ matrix
        charge[-1] -= 1.
        lower = max(0., float(dual@rhs-np.maximum(charge, 0.)@box)-module.P['dual_buffer'])
        module.require(abs(lower-floor) <= 1.e-10 and
                       -1.e-9 <= primal[-1]-lower < module.EPS,
                       'Archived vector lower bound')

    report = module.read(module.OUT)
    for version, folder in zip('AB', folders, strict=True):
        cases = {key:(sample, bands, old) for key, sample, bands, _, old in module.cases(study, version)}
        records, checks = [module.rows(folder/key, report['local_sha256'][key])
                           for key in ('balances.csv', 'lifetime.csv')]
        legacy_count = 0
        for row, source in zip(records, checks, strict=True):
            key = tuple(row[k] for k in module.LABELS[:-2])
            line, direction = key[-2:]
            case, bands, old = cases[key]
            domain, test = row['domain'], row['test']
            support = bands[domain]
            direct = module.system(case, line, direction, support, test)
            primal, dual = [np.asarray(json.loads(row[k]), dtype=float) for k in ('primal', 'dual')]
            prove(*direct, primal, dual, float(row['lower']))
            alternate = independent.eliminate(case, line, direction, support, test, module.route.ROUTES)
            atoms = np.r_[json.loads(source['atoms']), float(source['optimum'])]
            multipliers = np.asarray(json.loads(source['dual']), dtype=float)
            prove(*alternate[:3], atoms, multipliers, float(source['floor']))
            if domain == 'legacy' and test == 'free':
                statuses = dict(possible='zero', excluded='positive', open='open')
                module.require(statuses[old['status']] == row['status'] and
                               abs(float(old['upper'])-float(row['upper'])) < module.EPS,
                               'Agrees with the original historical comparison')
                legacy_count += 1
        module.require(legacy_count == 104, 'Earlier comparisons retained')
        print('Archived balance proofs and legacy controls', version, len(records), legacy_count, flush=True)


def check_calendar_controls(study, version, folder, module):
    expected = module.reference(study, version)
    sign = module.read(module.OUT)['local_sha256']['bounds.csv']
    for row in module.rows(folder / 'bounds.csv', sign):
        key = tuple(row[field] for field in module.HEAD)
        if key in expected:
            converted = dict(row, **{k: float(row[k]) for k in ('upper', 'lower')})
            module.compare(converted, expected.pop(key))
    module.require(not expected, 'Earlier calendar controls retained')
    print('Archived calendar controls', version, 288, flush=True)


def check_refinement_controls(module, folders):
    report = module.read(module.OUT)
    statuses = ('possible', 'excluded', 'open', 'failed_history', 'open_history')
    for folder in folders:
        rows = module.rows(folder/'audit_rows.csv', report['local_sha256']['audit_rows.csv'])
        groups = {k: [sum(row[k] == code for row in rows) for code in statuses]
                  for k in ('point', 'inventory')}
        module.require(groups == report['control'], 'Public peer control counts')


def authorized(study, name, module, tests):
    data = study / '数据归档_20261226'
    delivery = study / '交付与存量_20261226'
    if name == 'vintage':
        for archive in pair(data, '归档'):
            module.verify(archive)
    elif name == 'clock':
        tests.local(study)
        for version, archive in zip('AB', pair(data, '归档'), strict=True):
            replay = module.extract(study, archive)
            expected = module.inputs(study, version)
            values = {item['source']:{k: str(v) for k, v in item.items()} for item in replay}
            module.require(values == expected, 'Signed original HTML and clock identities')
    elif name == 'balance':
        folders = pair(delivery, '可调库存')
        module.audit(study, *folders)
        check_balance_vectors(study, module, folders)
    elif name == 'calendar':
        for version, folder in zip('AB', pair(delivery, '日历分界'), strict=True):
            tests.audit(study, version, folder)
            check_calendar_controls(study, version, folder, module)
    elif name == 'firms':
        tests.local(delivery)
        files = module.read(module.OUT)['files']
        records = module.sources(delivery/'企业交付原档')
        private = module.rows(delivery/'企业交付A'/'reports.csv', files['reports.csv'])
        module.require([{k:str(v) for k,v in row.items()} for row in records] == private,
                       'Signed query receipts and Poppler extraction')
    elif name == 'extension':
        module.audit(study, pair(delivery, '批次延长'))
    elif name == 'weekly':
        for version, folder in zip('AB', pair(delivery, '环节周库'), strict=True):
            tests.audit(study, version, folder)
    elif name == 'movement':
        tests.audit(study, pair(delivery, '批次延长'), pair(delivery, '份额变动'))
    elif name == 'refinement':
        results = pair(delivery, '份额细化')
        module.audit(study, pair(delivery, '批次延长'), pair(delivery, '份额变动'),
                     results)
        check_refinement_controls(module, results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study', type=Path)
    cli.add_argument('--only', nargs='+', choices=NAMES, default=NAMES)
    args = cli.parse_args()
    root = Path.cwd().resolve()
    read_only_sources(root)
    if args.study:
        args.study = args.study.resolve(strict=True)
        if args.study.is_relative_to(root):
            cli.error('The authorized study directory must be outside the repository.')
    print("Approved LF fingerprints", validate(), flush=True)
    candidates = {}
    suite = unittest.TestSuite()
    for name in NAMES:
        if name not in args.only:
            continue
        module = importlib.import_module('scripts.lc_evidence.delivery_' + name)
        tests = importlib.import_module('tests.test_lc_delivery_' + name)
        if hasattr(module, 'verify'):
            module.verify()
        else:
            module.validate(module.read(module.OUT))
        candidates[name] = (module, tests)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(tests))
    print('Portable certificates', ', '.join(candidates), flush=True)
    if not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.study is None:
        print('Authorized replay skipped.')
        return
    for name, (module, tests) in candidates.items():
        print('Checking authorized', name, flush=True)
        try:
            authorized(args.study, name, module, tests)
        except Exception as exc:
            raise SystemExit(f'{name} authorized replay failed ({type(exc).__name__}). '
                             'Inspect the established archive check locally.') from None
        print('Authorized PASS', name, flush=True)


if __name__ == '__main__':
    main()
