"""Build private cross-checks for each verified #532 family, one tree at a time."""
import argparse
from pathlib import Path

from . import (delivery_history as src, delivery_history_replay as replay,
               delivery_history_measure as previous, delivery_history_market as results,
               delivery_history_stock as stock, delivery_history_resources as resources)
from .record import ROOT, check_hashes, digest, fingerprints, private_directory, read, require, write_json

REG = ROOT/'references/lc_evidence_delivery_history_report_20261226.json'
FILES = list(dict.fromkeys([*replay.FILES,*previous.FILES,*results.FILES,*stock.FILES,
                            *resources.FILES,REG,Path(__file__).resolve()]))


def snapshots(base):
    refs = {k:(base/f'联合510组{k}a',base/f'联合514组{k}a') for k in (489,495)}
    return results.signed(refs)


def analyze(t,x,v,m,item,observed,denom):
    qty = previous.assess(t,x,v,observed,denom)
    reported = stock.inspect(t,x,v,m,item,denom)
    prior = resources.inspect(t,x,v,item,denom)
    return dict(quantity=qty,stock=reported,resources=prior)


def build(study,base,archive,review,dest,ix,mode,denom,edition):
    path = src.root_folder(dest,ix,mode,denom)/edition
    require(edition in ('A','B') and read(REG)['id']==538 and
            not path.resolve().is_relative_to(ROOT) and path.resolve().is_relative_to(base.resolve()),
            'Authorized private reproduction')
    stamp = fingerprints(FILES)
    t,info,proof,_,_ = src.initialize(study,base,ix,mode,edition)
    signed = replay.accepted(archive,review,ix,mode,denom)
    survey = previous.observations(study,base,edition)
    dates = results.seq.market.panel(study,edition)
    forecasts = snapshots(base)
    require(set(signed)==set(info)==set(survey) and len(info)==26,'Complete same-date ledgers')
    folder = src.root_folder(archive,ix,mode,denom)
    reps = src.root_folder(review,ix,mode,denom)
    index = read(folder/'index.json')
    require(all(index[k]==v for k,v in proof.items()),'Observation and generator inputs')
    details,missing = {},{}
    for m,(test,note,check) in signed.items():
        require(note['key']['month']==m and note['key']['amount']==info[m]['amount']==survey[m]['cover']
                and note['key']['dates']==info[m]['dates'],'One declared input, no month shifts')
        if not test['passed']:
            missing[m] = 'original' if not test['covered'] else 'independent_recheck'
    def load(m):
        require(m not in details,'One read per measured end')
        if m in missing:
            return None
        x,v = src.load(t,folder/m,signed[m][1])
        details[m] = analyze(t,x,v,m,info[m],survey[m],denom)
        return x,v
    scored = results.build(t,load,info,dates,ix=ix,mode=mode,denom=denom,benchmarks=forecasts,
                            missing=missing)
    for m in info:
        if m not in details and m not in missing:
            load(m)
    require(set(info)==set(details)|set(missing) and not set(details)&set(missing),
            'Keep failed, delayed and extended months')
    require(stamp==fingerprints(FILES),'Fixed measurement definitions')
    note = dict(id=538,ix=ix,mode=mode,denom=denom,edition=edition,sha256_lf=stamp,
                source=digest(folder/'index.json'),verified=digest(reps/'index.json'),
                details=details,missing=missing,scored=scored)
    write_json(private_directory(path)/'audit.json',note)
    print('checked',edition,ix,mode,denom,len(details),len(missing),flush=True)


def compare(dest,ix,mode,denom):
    p = src.root_folder(dest,ix,mode,denom)
    a,b = [read(p/v/'audit.json') for v in 'AB']
    check_hashes(a,FILES)
    require(a.pop('edition')=='A' and b.pop('edition')=='B' and a==b and
            (a['id'],a['ix'],a['mode'],a['denom'])==(538,ix,mode,denom),'Two distinct editions')
    results.compare(a['scored'],b['scored'])
    return a


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('study','base','archive','review','dest'):
        cli.add_argument('--'+key,type=Path,required=(key=='dest'))
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--denom',choices=src.DENOMS,required=True)
    cli.add_argument('--edition',choices=('A','B'))
    args = cli.parse_args()
    if args.edition:
        require(args.study and args.archive and args.base and args.review,'Verified inputs')
        build(**vars(args))
    else:
        result = compare(args.dest,args.ix,args.mode,args.denom)
        print('matched #538',len(result['details']),len(result['missing']))
