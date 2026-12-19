"""Compare newly computed path archives, even when their start and end times differ."""
import argparse
import hashlib
import json
from pathlib import Path

from . import region_comparison as compare
from .record import VERIFY, check_hashes, digest, fingerprints, read, require

OUT=VERIFY/'lc_evidence_region_repeat_20261219.json'
FILES=[*compare.FILES,compare.OUT,Path(__file__).resolve()]
e=compare.e


def signature(index):
    fixed={k:v for k,v in index.items() if k not in ('t0','t1','workers')}
    content=json.dumps(fixed,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(content.encode('utf8')).hexdigest()


def collect(root,original=False):
    result={}
    for key,stage,receipt,code in [('paired',e.rp.FB,e.OUT,e.rp.FILES),
                                   ('history',e.st.DEST,e.HOUT,e.st.FILES)]:
        folder=root/stage
        path=folder/'index.json'
        info=read(path)
        verified=e.validate(read(receipt),key=='history')
        if original:
            require(digest(path)==verified['index'],'Not the original timestamped run')
        check_hashes(info,code)
        require(info['weights']==verified['weights'],'Policy mismatch')
        require(set(info['parts'])=={p.parent.name for p in folder.glob('*/audit.json')},'Block coverage')
        visits=0
        for tag,part in info['parts'].items():
            loc=folder/tag
            require(part['spec']['tag']==tag and read(loc/'audit.json')==part and
                    digest(loc/'history.npz')==part['history'] and
                    digest(loc/'failures.json')==part['bad'],'Block integrity '+tag)
            visits+=part['stats']['n']
        require(visits==verified['totals']['n'],'Visit count')
        result[key]=dict(blocks=len(info['parts']),visits=visits,sha256=signature(info))
    return dict(sha256_lf=fingerprints(FILES),summary=result)


def validate(receipt):
    check_hashes(receipt,FILES)
    require(compare.validate(read(compare.OUT))['passed'],'Unaccepted archive')
    for key,blocks,n in [('paired',256,2260992),('history',80,430080)]:
        x=receipt['summary'][key]
        require((x['blocks'],x['visits'])==(blocks,n) and len(bytes.fromhex(x['sha256']))==32,
                'Reference coverage')
    return receipt['summary']


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path)
    x=cli.parse_args()
    expected=validate(read(OUT))
    if x.root:
        require(validate(collect(x.root))==expected,'Different output, keep for investigation')
    print(expected)
