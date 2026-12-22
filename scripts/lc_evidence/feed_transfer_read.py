"""Read the two additional projections and compare the same shock sequences, including the original miss."""
import argparse
from pathlib import Path
import json

from . import feed_transfer as tr, feed_outcomes as fo
from .record import (VERIFY,check_hashes,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_feed_transfer_read_20261223.json'
FILES = list(dict.fromkeys([*tr.FILES,*fo.FILES,Path(__file__).resolve()]))
PLAN = dict(run=tr.PLAN,compare=['constant','turn','fresh'],
            restriction='New leave-out batch at unchanged tolerance; do not replace the old T6 records.')


def compare(root,key):
    origin,updated = [root/f/key for f in ('原料延展/T6','投影扩展')]
    old,new = [read(p/'audit.json') for p in (origin,updated)]
    require(old['policy']==new['policy'] and old['local_sha256']['tapes.csv']==new['local_sha256']['tapes.csv'],
            'Same histories')
    def taps(f,g):
        return {(int(r['path']),int(r['t'])):r for r in rows(f/'rows.csv',g['local_sha256']['rows.csv'])
                if r['tag']=='fresh'}
    a,b = taps(origin,old),taps(updated,new)
    misses = []
    for k,r in a.items():
        if r['valid']=='True':
            continue
        item = b.get(k)
        out = dict(path=k[0],date=k[1],cause=r['error'] or r['binding'],before=float(r['peak']) if not r['error'] else None,
                   after=float(item['peak']) if item and not item['error'] else None,
                   valid=bool(item and item['valid']=='True'),same_shock=bool(item and item['sign']==r['sign']))
        if not r['error']:
            residual = json.loads(r['raw'])
            out['raw'] = {name:float(x) for name,x in residual.items() if abs(x)>1.e-8}
        misses.append(out)
    require(len(misses)==old['groups']['fresh']['failed_rows'],'All observed failures')
    return misses


def validate(v):
    check_hashes(v,FILES)
    ref = fo.fd.validate(read(fo.fd.OUT))
    require(v['plan']==PLAN and list(v['cases'])==tr.KEYS,'Scope')
    for k,t in v['cases'].items():
        a,b = t['primary'],t['updated']
        prior = ref['cases'][k]['T6']
        require(a['policy']==b['policy']==prior['policy'] and b['correction']==a['frozen'] and
                len(t['misses'])==prior['groups']['fresh']['batch']['failed_rows'],'Provenance')
        require(a['groups']['holdout']['batch']['requested']==tr.PLAN['count']*tr.PLAN['length'] and
                b['iid']==(a['complete'] and b['groups']['fresh']['passed']) and
                b['all_paths']==all(x['passed'] for x in b['groups'].values()) and
                list(b['economics'])==(fo.EVAL if b['iid'] else []),'Complete gates')
        for label,g in b['groups'].items():
            r = g['batch']
            require(r['passed']+r['failed_rows']+r['after']==r['requested'] and
                    g['passed']==(g['direct_ok'] and g['state_link']<=1.e-8 and r['peak']<=1.e-8 and
                          r['minimum_slack']>0. and r['settlement']<=1.e-12 and r['passed']==r['requested']),
                    'Pointwise gates')
            if label in PLAN['compare']:
                require(r['requested']==prior['groups'][label]['batch']['requested'],'Same horizons')
    return v


def run(root,out):
    private_directory(out)
    parent = read(fo.fr.OUT)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    report = []
    with tr.settings():
        old = fo.TAPES
        try:
            fo.TAPES = dict([*tr.pa.tapes(),*tr.pt.ft.tapes()])
            for key in tr.KEYS:
                src = parent['by_order']['6'][key]
                a = fo.fd.archive(root/'原料投影冻结'/key,'projection',key,src,root/'原料投影政策'/key)
                b = fo.one(root,key,a)
                misses = compare(root,key)
                v['cases'][key] = dict(primary=a,updated=b,misses=misses)
                print(key,b['iid'],b['all_paths'],misses,flush=True)
                for tag,g in b['groups'].items():
                    report.append(dict(key=key,tag=tag,accepted=g['passed'],**g['batch']))
        finally:
            fo.TAPES = old
    return finish(out,validate(v),{'additional.csv':report})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    q = cli.parse_args()
    v = run(q.root,q.out)
    if q.publish:
        write_json(OUT,v)
