"""Verify the frozen numerical receipts, then export disclosure-limited records.

The numerical graph and publication graph are separate. Reconstruct, never
substitute, the original numerical edges when checking local archives.
"""
import argparse
from pathlib import Path

from .live_paired_public import redact
from .record import ROOT, VERIFY, digest, read, write_json, require

FROZEN = 'da799a9b6e892783e6de4fced4fe9906c9bade2e'
FILTER = ('plant_scale','expansion_net','contract_effect','scale_decision','plan_clock','dated_signals',
          'arrival_market','running_lines')
EDITED = [f'scripts/lc_evidence/live_{k}.py' for k in (*FILTER[:-1],'running_lines_report')]
ORDER = ('plant_scale','scale_path','expansion_net','contract_effect','scale_decision','joint_news',
         'comovement','factor_mix','plan_clock','notice_foc','running_lines','dated_signals',
         'innovation_pair','parent_support','anchor_compare','arrival_market','joint_clock',
         'stock_channels','observed_sets')
OUT = VERIFY/'lc_evidence_live_paired_public_20261225.json'


def key(k):
    return f'docs/validation/lc_evidence_live_{k}_20261225.json'


def export(source,dest):
    """Rebuild only the public copies from a read-only version of the earlier study."""
    require(not any(folder.resolve().is_relative_to(ROOT) for folder in [source,dest]),'Private archives')
    require(not dest.exists(),'New export directory required')
    original,public = {},{}
    for f in EDITED:
        original[f] = digest(source/f,True)
        public[f] = digest(ROOT/f,True)
    # Verify every edge of every archived receipt before touching a fresh output.
    untouched = {}
    rows = {}
    for name in ORDER:
        file = key(name)
        raw = read(source/file)
        for f,value in raw['sha256_lf'].items():
            if f not in original and f not in untouched:
                require((ROOT/f).resolve().is_relative_to(ROOT),'Repository source only')
                untouched[f] = digest(ROOT/f,True)
            require(value==original.get(f,untouched.get(f)),'Numerical input changed: '+f)
        original[file] = digest(source/file,True)
        rows[name] = raw
    for name,raw in rows.items():
        file = key(name)
        result = redact(name,raw) if name in FILTER else raw
        # Update links to release scripts and public parent receipts only.
        result['sha256_lf'] = {f:public.get(f,value) for f,value in raw['sha256_lf'].items()}
        write_json(dest/file,result)
        public[file] = digest(dest/file,True)
    receipt = dict(source_revision=FROZEN,filtered=list(FILTER),unchanged_inputs=len(untouched),
                   numerical=original,publication=public,
                   guard=digest(Path(__file__).with_name('live_paired_public.py'),True))
    write_json(dest/OUT.relative_to(ROOT),receipt)
    return receipt


def audit():
    r = read(OUT)
    require(r['source_revision']==FROZEN and r['filtered']==list(FILTER) and
            r['guard']==digest(Path(__file__).with_name('live_paired_public.py'),True),'Release lineage')
    keys = EDITED+[key(k) for k in ORDER]
    require(list(r['numerical'])==list(r['publication'])==keys,'Versioned receipts')
    for f in keys:
        require(digest(ROOT/f,True)==r['publication'][f] and
                len(bytes.fromhex(r['numerical'][f]))==32,'Versioned fingerprint '+f)
    for k in FILTER:
        a = read(ROOT/key(k))
        require(a==redact(k,a),'Disclosure rule '+k)
    return r


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    p.add_argument('--dest',type=Path)
    a = p.parse_args()
    if a.source or a.dest:
        require(a.source and a.dest,'Need both paths')
        result = export(a.source,a.dest)
        if OUT.exists():
            require(result==audit(),'Private and public record disagreement')
    else:
        audit()
