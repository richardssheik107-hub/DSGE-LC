"""Generate a disclosure-limited cross-check of #509, #510, #514 and #516-518.

The caller must retain licensed material in a non-repository directory. The
export contains only dates-counted results, mechanism signs and model shares.
"""
import argparse
from pathlib import Path
import hashlib
import json
import math

from . import (delivery_components as inventories, delivery_dispatch_check as dispatch,
               delivery_public_capacity as capacity, delivery_public_signs as signs,
               delivery_quadrant as pq)
from .record import (ROOT, VERIFY, check_hashes, fingerprints, private_directory,
                     read, require, write_json)

cv = dispatch.cv
PUB = [Path(f.__file__).resolve() for f in (inventories,dispatch,capacity,signs,pq)]
PREFIX = 'lc_evidence_delivery_'


def files(family):
    require(family in (489,495),'Unsupported family')
    return list(dict.fromkeys([*dispatch.inputs(family),*inventories.FILES,*pq.inputs(family),
                              *signs.signs.inputs(family),*signs.sequences.inputs(family),*PUB,
                              Path(__file__).resolve()]))


def bind(a,b):
    require(a==b,'Source receipts and joint results must agree exactly')
    return a


def check_count(n,total):
    require(type(n) is int and 0<=n<=total,'Only whole in-range counts')
    return n


def seal(family,body,sign):
    """A separate approval binds both complete canonical objects, including nested fields."""
    def checksum(obj):
        payload = json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False,
                             ensure_ascii=False).encode('utf8')
        return hashlib.sha256(payload).hexdigest()
    return dict(family=family,mechanisms=checksum(body),signs=checksum(sign))


def reduce_precision(body):
    for fields in body['quadrants']['models'].values():
        fields.pop('branch_units_512_per_month')
    block = body['components']['full_22_equal_weight']
    if block and block['signed_net_decline_share_percent']:
        block['signed_net_decline_share_percent'] = {
            k:round(v,2) for k,v in block['signed_net_decline_share_percent'].items()}
    return body


def validate(body,family):
    require(body['family']==family and body['id']==519 and set(body)==
            {'id','family','sha256_lf','dispatch','capacity','components','quadrants'},
            'No other private fields')
    check_hashes(body,files(family))
    sign = read(VERIFY/f'{PREFIX}signs_{family}_20261226.json')
    approved = ROOT/'references'/f'{PREFIX}disclosure_{family}_20261226.json'
    bind(read(approved),seal(family,body,sign))
    names = [f'i{i}_{m}' for i,m in cv.r.keys()]
    require(set(sign['policies'])==set(names)==set(body['dispatch']['designs'])==
            set(body['components']['per_setting']) and sign['family']==family and
            all(body[name]['family']==family for name in ('dispatch','capacity','components')),
            'Four signed settings')
    for k in names:
        d = body['dispatch']['designs'][k]
        n = check_count(d['n'],10)
        require(n+check_count(d['failed'],10)==10,'Fixed ten-month calendar')
        if n>=6:
            for block in (*dispatch.LABELS,'wedge'):
                require(sum(check_count(v,n) for v in d[block].values())==n,'Each month counted once')
        amount = check_count(body['components']['per_setting'][k]['complete_months'],22)
        require(amount==sign['policies'][k]['510']['n'],'Dates shared by signed comparisons')
    full = body['components']['full_22_equal_weight']
    if full:
        require(full['months']==body['components']['complete_common_dates']==22,'No relabelled sample')
        shares = full['signed_net_decline_share_percent']
        require(shares is None or (set(shares)==set(inventories.PARTS) and
                all(math.isfinite(x) for x in shares.values()) and abs(sum(shares.values())-100.)<=.015001),
                'Signed inventory identity')
    return body


def ledger(dest,family):
    doc = read(dest/'audit.json')
    check_hashes(doc,inventories.FILES)
    require(doc['family']==family and doc['id']==517,'Signed components')
    z = inventories.arrival if family==489 else inventories.closure
    fresh,_,_ = inventories.summarize(z(dest.parent))
    fresh.pop('max_physical_identity_error')
    for name,value in fresh.items():
        bind(doc[name],value)
    return dict(id=517,family=family,**fresh)


def export(base,family,dest,parts,quadrants,check=False):
    require(all(p.resolve().is_relative_to(base.resolve()) for p in [parts,quadrants,dest]) and
            not base.resolve().is_relative_to(ROOT) and parts.parent.resolve()==base.resolve(),
            'Keep private evidence and reproducibility outputs in separate study folders')
    receipts = fingerprints(files(family))
    panels = [base/f'联合{k}组{family}a' for k in (509,510,514)]
    rules = signs.review(panels[1],panels[2],family)
    price = [read(quadrants/k/'audit.json') for k in 'AB']
    require([w.pop('version') for w in price]==['A','B'],'Rebuilt quadrants')
    check_hashes(price[0],pq.inputs(family))
    require(price[0]['family']==family,'Same price policy')
    body = dict(id=519,family=family,sha256_lf=receipts,
                dispatch=dispatch.compare(base/f'调配518组{family}a',panels[0],family),
                capacity=capacity.run(panels[0],family,base.parent,base),
                components=ledger(parts,family),quadrants=pq.publish(*price))
    reduce_precision(body)
    require(receipts==fingerprints(files(family)),'All sources stable during replay')
    label = f'{PREFIX}signs_{family}_20261226.json'
    other = f'{PREFIX}mechanisms_{family}_20261226.json'
    if check:
        bind(read(VERIFY/label),rules)
        bind(read(VERIFY/other),validate(body,family))
    else:
        q = private_directory(dest)
        write_json(q/label,rules)
        write_json(q/other,body)
    print('Verified aggregate disclosure for',family)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--family',type=int,required=True,choices=(489,495))
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--dest',type=Path,help='Fresh private output for an additional replay')
    args = cli.parse_args()
    k = args.family
    if not args.base:
        require(args.check,'Export requires a licensed archive')
        validate(read(VERIFY/f'{PREFIX}mechanisms_{k}_20261226.json'),k)
        print('Portable sources and count identities checked. No private root replay.')
    else:
        root = args.base
        export(root,k,args.dest or root/f'联合公开核对{k}',root/f'组成517组{k}',root/f'反证516组{k}',args.check)
