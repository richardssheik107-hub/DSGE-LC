"""Seal completed quote audits after a parent-process indexing error; no model calls."""
import argparse
import hashlib
from pathlib import Path

from . import edge_quote_check as edge, prior_quote_check as high
from .record import ROOT, check_hashes, digest, fingerprints, read, require, write_json

FILES = [Path(__file__).resolve()]
OLD = "solves=sha,policy=metadata['policy']"
NEW = "solves=sha,policy=read(solves/files[0][0])['policy']"


def original_sources(check):
    """Reconstruct exactly the one affected expression in each pre-fix checker."""
    sig = fingerprints(check.FILES)
    for module in ([high,edge] if check is edge else [high]):
        path = Path(module.__file__).resolve()
        code = path.read_text(encoding='utf8')
        require(code.count(NEW)==1 and OLD not in code,'Index-only patch expected')
        sig[path.relative_to(ROOT).as_posix()] = hashlib.sha256(code.replace(NEW,OLD).encode()).hexdigest()
    return sig


def validate(log,check):
    if 'indexer' not in log:
        check_hashes(log,check.FILES)
    else:
        require(log['indexer']==fingerprints(FILES) and log['sha256_lf']==original_sources(check),
                'Original decision sources or indexer changed')


def seal(folder,check):
    solves,out = folder/'联立',folder/'原式'
    current = original_sources(check)
    require(read(out/'design.json')==current and not (out/'index.json').exists(),'Whole prior audit only')
    trial = check.trial
    sha = digest(solves/'index.json')
    idx = read(solves/'index.json')
    check_hashes(idx,trial.FILES)
    names = {trial.label(k) for k in range(27)}
    require(set(idx['files'])==names=={p.name for p in out.glob('node_*.json')},'Original grid')
    hashes = {}
    policies = set()
    for k in range(27):
        key = trial.label(k)
        src,raw = solves/key,out/key
        before = digest(raw)
        row,rec = read(src),read(raw)
        check_hashes(row,trial.FILES)
        policies.add(row['policy'])
        require(rec['index']==row['index']==k and row['triple']==list(trial.TRIPLES[k]) and
                idx['files'][key]==digest(src)==rec['solution'] and isinstance(rec['passed'],bool) and
                digest(raw)==before,'Trace or solve mismatch')
        if rec['passed']:
            require(row['target'] and set(rec['roots'])=={'-2','0','2'} and
                    [len(layer) for layer in rec['nodes']]==[1,16,256,4096] and
                    all(v['passed'] for layer in rec['nodes'] for v in layer.values()),'Short tree')
        hashes[key] = before
    require(len(policies)==1 and current==original_sources(check) and sha==digest(solves/'index.json')
            and all(digest(out/k)==v for k,v in hashes.items()),'Final seal')
    log = dict(sha256_lf=current,indexer=fingerprints(FILES),design=digest(out/'design.json'),
               files=hashes,solves=sha,policy=policies.pop())
    validate(log,check)
    write_json(out/'index.json',log)
    print(len(hashes),digest(out/'index.json'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lab',type=Path,required=True)
    p.add_argument('--near',action='store_true')
    args = p.parse_args()
    seal(args.lab/('临界报价' if args.near else '前期报价'),edge if args.near else high)
