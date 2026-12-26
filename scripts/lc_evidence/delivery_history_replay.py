"""Rebuild a #532 tree from controls and sign the independent second-edition inspection."""
import argparse
from pathlib import Path
from . import delivery_history as src, delivery_history_recheck as check
from .record import ROOT, read, require, digest, fingerprints, check_hashes, write_json

FILES = list(dict.fromkeys([*src.FILES,*check.FILES,Path(__file__).resolve()]))


def match(row,expected,month):
    require(row['key']==expected and type(row['passed']) is bool and expected['month']==month,
            'Complete dated trial and unaltered seed')
    if row['passed']:
        require('failure' not in row and row['trace'] and row['scores']['limit']<=src.P['required']
                and all(row['trace'][-1][k]==v for k,v in row['scores'].items())
                and row['scan']['branches']==74896,'Accepted unchanged witness')


def recheck(t,row,where,item,denom):
    x,v = src.load(t,where,row)
    result = check.verify(t,x,v,item['amount'],denom)
    for field in ('raw','scaled','branches'):
        require(row['scan'][field]==result['scan'][field],'Reconstructed conditions')
    require(row['margins']==result['margins'] and row['scores']['root']==result['limit'],
            'Same decisions, collateral, credit and threshold')
    return result


def replay(study,base,archive,dest,ix,mode,denom,partial=False):
    folder = src.root_folder(archive,ix,mode,denom)
    rev = src.root_folder(dest,ix,mode,denom)
    require(folder.resolve()!=rev.resolve() and
            all(not d.resolve().is_relative_to(ROOT) and d.resolve().is_relative_to(base.resolve())
                for d in (folder,rev)),'Independent private review')
    t,info,stamp,_,_ = src.initialize(study,base,ix,mode,'B')
    source = fingerprints(FILES)
    previous = t.origin
    entries,tests = [],[]
    for m in sorted(info,key=lambda k:(info[k]['amount'],k)):
        item = info[m]
        where = folder/m
        if partial and not (where/'audit.json').is_file():
            return
        row = read(where/'audit.json')
        key = dict(**stamp,month=m,dates=item['dates'],amount=item['amount'],previous=previous,denom=denom)
        match(row,key,m)
        cert = rev/m/'audit.json'
        if 'artifact' in row:
            require(row['artifact']==digest(where/'solution.npz'),'Frozen binary')
        entries.append(dict(month=m,passed=row['passed'],receipt=digest(where/'audit.json')))
        tag = dict(first=entries[-1],sha256_lf=source,ix=ix,mode=mode,denom=denom,edition='B')
        if not cert.exists():
            result = recheck(t,row,where,item,denom) if row['passed'] else None
            write_json(cert,dict(tag=tag,review=result))
            print('review',ix,mode,denom,m,row['passed'],result and result['passed'],flush=True)
        receipt = read(cert)
        require(receipt['tag']==tag and (receipt['review'] is not None)==row['passed'],
                'Reused only matching independent audit')
        if row['passed']:
            previous = row['artifact']
        tests.append(dict(month=m,receipt=digest(cert),covered=row['passed'],
                          passed=bool(row['passed'] and receipt['review']['passed'])))
    if partial and not (folder/'index.json').is_file():
        return
    source_index = folder/'index.json'
    require(len(entries)==26 and read(source_index)==dict(**stamp,denom=denom,entries=entries),
            'Complete first-run index including failures')
    require(source==fingerprints(FILES),'Stable source during replay')
    seal = dict(id=533,first=digest(source_index),ix=ix,mode=mode,denom=denom,
                edition='B',tests=tests,sha256_lf=source)
    if not (rev/'index.json').exists():
        write_json(rev/'index.json',seal)
    require(seal==read(rev/'index.json'),'Signed inspection')
    print('checked',ix,mode,denom,sum(x['passed'] for x in tests),len(tests),flush=True)


def accepted(archive,dest,ix,mode,denom):
    folder = src.root_folder(archive,ix,mode,denom)
    rev = src.root_folder(dest,ix,mode,denom)
    seal = read(rev/'index.json')
    check_hashes(seal,FILES)
    first = read(folder/'index.json')
    check_hashes(first,src.FILES)
    require(seal['id']==533 and seal['edition']=='B' and
            all([z['ix'],z['mode'],z['denom']]==[ix,mode,denom] for z in (seal,first)) and
            seal['first']==digest(folder/'index.json') and len(seal['tests'])==26,'Matching sealed family')
    records = {}
    for initial,test in zip(first['entries'],seal['tests'],strict=True):
        m = initial['month']
        path,other = folder/m/'audit.json',rev/m/'audit.json'
        require(m not in records and test['month']==m and initial['receipt']==digest(path) and
                test['receipt']==digest(other),'Consistent chronology and receipts')
        r,w = read(path),read(other)
        require(w['tag']['first']==initial and w['tag']['sha256_lf']==seal['sha256_lf']
                and test['covered']==initial['passed']==r['passed']
                and test['passed']==bool(r['passed'] and w['review']['passed']),'No lost rejected cases')
        records[m] = test,r,w['review']
    return records


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('study','base','archive','dest'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--denom',choices=src.DENOMS,required=True)
    cli.add_argument('--partial',action='store_true',help='Inspect an already finished prefix; no incomplete seal.')
    replay(**vars(cli.parse_args()))
