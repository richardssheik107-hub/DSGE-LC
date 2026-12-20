"""Longer look-ahead on the *same* states from the four-period receding calculation."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import reserved_switch as sw
from .record import (VERIFY, check_hashes, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_reserved_lookahead_20261220.json'
FILES = [*sw.FILES,sw.OUT,Path(__file__).resolve()]
PLAN = dict(depths=[1,2,3,4,5,6],reference=4,
            selection='All scheduled four-period rechecks for 17 stress histories and 8 extra histories. '
                      'Keep exactly the same state for every horizon. Do not select by the sign of any error.')


def summarize(log,end):
    selected = [k for k in log if k['depth']==end]
    return dict(depth=end,n=len(selected),peak=max(k['in_tree'] for k in selected),
                renewed_failed=sum(k['rolling']>sw.PLAN['limit'] for k in selected),
                renewed_peak=max(k['rolling'] for k in selected),
                negative_tail=sum(k['min_child']<-1e-12 for k in selected),
                active=sum(k['active'] for k in selected),min_other=min(k['floor'] for k in selected),
                min_stock=min(k['inv'] for k in selected),
                max_control_change=max(k['delta'] for k in selected))


def validate(v):
    check_hashes(v,FILES)
    ref = sw.validate(read(sw.OUT))['results'][-1]
    require(v['plan']==PLAN and [t['depth'] for t in v['results']]==PLAN['depths'],'Design')
    for q in v['results']:
        require(q['n']==ref['stress']['renewed']+ref['new']['renewed'] and
                q['peak']<sw.PLAN['limit'] and q['min_stock']>=-sw.PLAN['limit'],'KKT errors')
        if q['depth']==PLAN['reference']:
            require(abs(q['renewed_peak']-max(ref[k]['renewed_peak'] for k in ['stress','new']))<1e-11,
                    'Failed to reproduce depth four')
    return v


def run(folder,out):
    saved = private_directory(out)
    sig = fingerprints(FILES)
    files = sw.validate(read(sw.OUT))['local_sha256']
    data = {(int(r['path']),int(r['t'])):np.array(json.loads(r['position']))
            for r in rows(folder/'trees.csv',files['trees.csv']) if int(r['depth'])==PLAN['reference']}
    keys = [(int(r['path']),int(r['t'])) for r in rows(folder/'renewed.csv',files['renewed.csv'])
            if int(r['depth'])==PLAN['reference']]
    require(len(keys)==len(set(keys)),'Repeated state id')
    tree = sw.Tree()
    log,stats = [],[]
    previous = {}
    for horizon in PLAN['depths']:
        for key in keys:
            x = data[key]
            r = tree.solve(x,horizon)
            y = r['y']
            error,row = tree.rolling(x,y,horizon)
            delta = float(np.max(abs(y-previous.get(key,y))))
            previous[key] = y
            log.append(dict(path=key[0],t=key[1],depth=horizon,in_tree=r['peak'],active=r['active'],
                            inv=tree.m.c0.inventory+tree.m.positive_anchor[17]*y[17],floor=r['slack'],
                            delta=delta,min_child=r['min_child'],rolling=error,worst=row))
        stats.append(summarize(log,horizon))
        print(stats[-1],flush=True)
    v = validate(dict(sha256_lf=sig,plan=PLAN,results=stats))
    return finish(saved,v,{'renewed.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    o = cli.parse_args()
    if o.out or o.folder:
        require(o.out and o.folder,'Need inputs and new output')
        v = run(o.folder,o.out)
        if o.publish:
            write_json(OUT,v)
    else:
        require(not o.publish,'Recompute first')
        validate(read(OUT))
