"""Independent derivative check plus an explicit portable vs local validation boundary."""
import argparse
import json
from pathlib import Path

import numpy as np
from higher_order import DESIGN, ROOT, Frozen, Expansion, source_hashes, fingerprint, require

EVIDENCE = ROOT/'docs/validation/lc_phase1_expansion_20261216.json'


def alternate(file):
    a = Expansion(radius=1.37, points=16)
    a.policy = Frozen.load(file)
    directions = np.random.default_rng(2026121619).uniform(-.8,.8,(31,a.policy.dim))
    directions[:,-1] = 1.
    values = dict(radius=a.radius,points=a.points,directions=len(directions),seed=2026121619)
    for name, degrees, rows in [('reduced',range(1,5),a.keep), ('portfolio',range(2,6),[11,12])]:
        for d in degrees:
            worst = float(np.max(abs(a.coefficient(directions,d,rows))))
            require(worst < 1e-10,'nonvanishing coefficient')
            values[name+'_'+str(d)] = worst
    return values


def read_folder(root):
    build = json.loads((root/'policies/build.json').read_text(encoding='utf8'))
    require(build['sha256_lf'] == source_hashes(), 'source files differ')
    checks = {}
    for scale in DESIGN['innovation_scales']:
        key = str(scale)
        data = build['files'][key]
        policy = root/'policies'/data['name']
        directory = root/'validation'/key
        result = json.loads((directory/'report.json').read_text(encoding='utf8'))
        require(fingerprint(policy) == data['sha256'] == result['policy_sha256'], 'policy')
        for name, digest in result['output_sha256'].items():
            require(fingerprint(directory/name) == digest, name)
        with (directory/'failures.jsonl').open(encoding='utf8') as stream:
            require(sum(1 for line in stream)==result['failed'], 'unrecorded failures')
        values = result.pop('equation_max')
        require(max(values.values()) == result['peak'] and len(values)==result['conditions'], 'residuals')
        result['largest_conditions'] = dict(sorted(values.items(),key=lambda r:-r[1])[:20])
        checks[key] = result
    path = root/'policies'/build['files'][str(DESIGN['primary_scale'])]['name']
    return dict(build=build,checks=checks,alternate=alternate(path))


def compare(data):
    saved = json.loads(EVIDENCE.read_text(encoding='utf8'))
    for key, r in data['checks'].items():
        certified = saved['checks'][key]
        for field in ('n','failed','domain','sampled_gate','conditions'):
            require(r[field] == certified[field], (key,field))
        for field in ('peak','spectral_radius'):
            require(abs(r[field]-certified[field])<1e-9, (key,field))
        print(key, 'sampled_gate',r['sampled_gate'],'failed',r['failed'],
              'byte_identical',r['policy_sha256']==certified['policy_sha256'] and
              r['output_sha256']==certified['output_sha256'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    compare(read_folder(p.parse_args().folder))
