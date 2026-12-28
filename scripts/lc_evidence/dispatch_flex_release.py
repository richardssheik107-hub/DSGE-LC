"""#686. Publish arithmetic from the public two-period operating record."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from . import dispatch_flex_usage as flex
from .record import ROOT, fingerprints, read, require, write_json

REG=ROOT/'references/lc_evidence_dispatch_usage_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_usage_20261228.json'
FILES=[*flex.FILES,REG,Path(__file__).resolve()]


def hash_object(x):
    return sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def compute():
    require(read(REG)['id']==686,'Registered switching calendar')
    return dict(source=hash_object(fingerprints(FILES)),**flex.compute())


def verify(body):
    require(body==compute(),'Two products and both operating calendars')
    return hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,compute())
    print('Arithmetic from public #131',verify(read(PUBLIC)))
