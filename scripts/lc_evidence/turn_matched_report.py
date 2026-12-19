"""Compare matched B and D responses in levels and in six complete windows."""
import argparse
from pathlib import Path

import numpy as np

from . import turn_matched as suite, turn_replay_report as review
from . import stress_verify as verify, carry_suffix_check as stock
from .record import VERIFY, check_hashes, digest, fingerprints, finish, private_directory, read, require, write_json

FILES = list(dict.fromkeys([*suite.FILES,*review.FILES,review.OUT,*stock.FILES,stock.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_turn_matched_20261220.json'
KEYS = tuple(suite.path.KEYS)
WINDOWS = stock.PLAN['windows']


def compare(b,d,arm):
    """Every path, including its initial decisions. Correlations use log first differences."""
    require(set(b)==set(d)==set(KEYS) and all(x.shape==(256,69) and np.isfinite(x).all()
            for v in (b,d) for x in v.values()),'Entire panel')
    require(min(v[k].min() for v in (b,d) for k in ('P','Q'))>0,'Log domain')
    levels = {k:float(np.max(abs(b[k]-d[k]))) for k in KEYS}
    inventory = int(np.count_nonzero((b['I']>0)!=(d['I']>0)))
    windows = []
    for lo,hi in WINDOWS:
        r,s = (stock.ra.corr(*stock.ra.changes(x,(lo,hi))) for x in (b,d))
        require(np.isfinite(r+s).all(),'Undefined correlation')
        windows.append(dict(arm=arm,lo=lo,hi=hi,B=float(np.median(r)),D=float(np.median(s)),
                            peak=float(abs(r-s).max()),mean=float((s-r).mean()),
                            changes=int(np.count_nonzero(np.sign(r)!=np.sign(s)))))
    return dict(arm=arm,levels=levels,inventory=inventory,windows=windows)


def panel(folder,idx,bfolder,bidx,design):
    series = [{k:np.full((7,256,69),np.nan) for k in KEYS} for _ in range(2)]
    for _,a,g,pair,seed,tape in suite.tasks():
        btag = f'strata{a:02d}_0_{g:04d}'
        dtag = f'paired{a:02d}_0_{g:04d}'
        for j,(table,root,tag,meta,prefix) in enumerate(zip(series,(bfolder,folder),(btag,dtag),
                (bidx,idx),(bidx,design),strict=True)):
            file = root/tag/'history.npz'
            r = meta['parts'][tag]
            require(r['history']==digest(file) and r['stats']['failed']==0 and
                    r['spec']['weights']==(bidx['policy'] if j==0 else design['weights']),'Archived levels')
            with np.load(file,allow_pickle=False) as h:
                require(np.array_equal(h['seq'][:1],tape) and len(h['seq'])==(6 if j==0 else 1)
                        and tuple(h['fields'])==stock.rp.FIELDS,'Paired innovations')
                x = stock.au.table(h['data'][:66])
            require(np.all(x['accepted']==1) and np.array_equal(x['h'],np.arange(66))
                    and np.all(x['index']==0),'Path order')
            start = prefix['cases'][f'{a}_{pair}']
            require(start['pair']==list(divmod(pair,16)) and seed==suite.SEED,'Initial shocks')
            for k in KEYS:
                view = table[k][a,pair]
                require(np.isnan(view).all(),'Duplicate cell')
                view[:3],view[3:] = start['levels'][k],x[k]
    return [compare(*[{k:v[i] for k,v in z.items()} for z in series],i) for i in range(7)]


def validate(rec):
    check_hashes(rec,FILES)
    b = stock.validate(read(stock.OUT))
    d = review.validate(read(review.OUT))
    require(rec['B']==b['policy'] and rec['D']==d['weights']==suite.PLAN['version'] and
            rec['seed']==suite.SEED and rec['source']==b['signature'] and
            rec['joint']==d['archive'] and len(rec['groups'])==7,'Policies and grid')
    for i,g in enumerate(rec['groups']):
        require(g['arm']==i and g['paths']==256 and g['n']==16896 and g['mode']=='paired'
                and max(g['lag'],g['accounting'])<1e-12 and
                (g['failed']>0 or (g['peak']<=1e-8 and g['settlement']<=1e-12 and
                 g['parity']<=1e-8 and g['min_slack']>0 and g['probe']['passed'])),'Group gate')
    require(rec['failed']==sum(x['failed'] for x in rec['groups']) and
            rec['n']==sum(x['n'] for x in rec['groups'])==118272 and
            rec['accepted']==(not rec['failed'] and all(v['random'] for v in b['main'])
                               and all(t['passed'] for t in d['bridges'])),'Original tolerance')
    require(len(rec['comparison'])==(7 if rec['accepted'] else 0),'No selected paths')
    for i,row in enumerate(rec['comparison']):
        require(i==row['arm'] and set(row['levels'])==set(KEYS) and
                all(np.isfinite(x) and x>=0 for x in row['levels'].values())
                and 0<=row['inventory']<=256*69 and len(row['windows'])==len(WINDOWS),'Level checks')
        for bounds,w in zip(WINDOWS,row['windows'],strict=True):
            require(w['arm']==i and [w['lo'],w['hi']]==bounds and abs(w['mean'])<=w['peak']+1e-14
                    and abs(w['B']-w['D'])<=w['peak']+1e-14 and 0<=w['changes']<=256,'Comparison')
    return rec


def run(base,lab,out):
    sig = fingerprints(FILES)
    folder = lab/'同路径比较'
    plan = read(folder/'design.json')
    check_hashes(plan,suite.FILES)
    parent = lab/'转向重解/验证'
    config = read(parent/'design.json')
    check_hashes(config,suite.replay.FILES)
    m,meta = suite.replay.new.trainer.load(base,lab)
    b,d = read(stock.OUT),read(review.OUT)
    bfolder = lab/'持货路径'
    idx = read(folder/'index.json')
    require(config['weights']==meta['weights']==d['weights'] and plan['plan']==suite.PLAN
            and plan['source']==d['design']==digest(parent/'design.json') and
            b['signature']==digest(bfolder/'index.json') and idx['design']==digest(folder/'design.json'),
            'Freeze and decisions')
    groups,rows = verify.blocks(m,folder,idx,config,suite=suite)
    accepted = not idx['failed'] and all(v['random'] for v in b['main']) and all(t['passed'] for t in d['bridges'])
    comp = panel(folder,idx,bfolder,read(bfolder/'index.json'),config) if accepted else []
    rec = validate(dict(sha256_lf=sig,B=b['policy'],D=d['weights'],archive=digest(folder/'index.json'),
                        source=b['signature'],joint=d['archive'],seed=suite.SEED,n=idx['n'],groups=groups,
                        failed=idx['failed'],accepted=accepted,comparison=comp))
    tables = {'blocks.csv':rows}
    if comp:
        tables['moments.csv'] = [w for x in comp for w in x['windows']]
        tables['levels.csv'] = [dict(arm=x['arm'],inventory_status_changes=x['inventory'],**x['levels']) for x in comp]
    return finish(private_directory(out),rec,tables)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('base','lab','out'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--publish',action='store_true')
    args = vars(p.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'Complete matched paths')
        rec = run(**args)
        if publish:
            write_json(OUT,rec)
    else:
        require(not publish,'Complete run required')
        rec = validate(read(OUT))
    print(rec['n'],rec['failed'],rec['accepted'])
