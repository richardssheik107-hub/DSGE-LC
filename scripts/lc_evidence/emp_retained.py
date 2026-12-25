"""Failure-inclusive runner for the frozen 325, 336 and 338 numerical designs.

The first case-comparison driver was written for all-clean archives. Its
digest is already used by independent calendar work. Keep that strict driver
unchanged. Reconcile the path counts with the saved flags in this runner.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import emp_paired as pair,emp_gap as gap,emp_spread_g6 as spread
from .record import digest,private_directory,read,require,write_json

ep = pair.ep
REVISION = 'retained_reader_sha256_lf'


def check_path(root,label):
    r,z,f = ep.unpack(root,label)
    ok = z['passed'].astype(bool)
    failed = set(zip(*np.nonzero(~ok),strict=True))
    recorded = {(v['path'],v['t']) for v in f}
    require(r['paths']==16 and ok.shape==(16,120) and r['points']==ok.size and
            int(ok.all(1).sum())==r['complete'] and
            len(f)==r['failures']==len(failed) and failed==recorded,'Failure accounting')
    np.testing.assert_array_equal(z['sign'],ep.driver().tape('paired'))
    if label!='control':
        require(r['policy']==digest(root/'series'/label/'order6.npz'),'New G6')
    for v in f:
        j,t = v['path'],v['t']
        require(v['peak']==z['peak'][j,t] and v['shock']==z['sign'][j,t],'Cell detail')
    return r,z,f


def validate(v):
    pair.check_hashes(v,pair.FILES)
    require(v[REVISION]==digest(__file__,lf=True) and v['design']==ep.PLAN and
            not v['structural_estimation'] and v['columns']==list(pair.scr.COLS) and
            v['index']==pair.INDEX and len(v['paired'])==6,'Frozen comparison')
    require([r['label'] for r in v['paths']]==list(ep.CASES) and
            len(set(r['policy'] for r in v['paths']))==3,'Solutions')
    require(v['numerical']==(not v['diagnostic']),'Retain numerical failure')
    for r in v['paths']:
        bad = [f for f in v['diagnostic'] if f['label']==r['label']]
        paths = {f['path'] for f in bad}
        require(r['points']==1920 and r['paths']==16 and r['complete']==16-len(paths)
                and r['failures']==len(bad) and r['floor']>0 and
                r['settlement']<=ep.TEST['settlement'],'Path accounting')
        require((not bad and r['peak']<=ep.TEST['raw']) or
                (bad and r['peak']==max(f['peak'] for f in bad)
                 and all(f['peak']>ep.TEST['raw'] for f in bad)),'Old tolerance')
    for k,n in pair.VIEWS.items():
        require(v['observations'][k]['shape']==[28 if n==22 else 20,n+1,11],'Market')
    require(len(v['comparison'])==18,'Inventory grid')
    for c in v['comparison']:
        bad = [f for f in v['diagnostic'] if f['label']==c['label']]
        windows = {(f['path'],j) for f in bad for j in ep.TEST['starts']
                   if j<=f['t']<j+pair.VIEWS[c['view']]}
        require(c['n']==64 and c['bad']==len(windows) and
                0<=c['convex']<=c['all_correlations']==len(c['lp'])<=64 and
                0<=c['all_eight']<=min(c['all_correlations'],c['all_scales'])<=64 and
                np.isfinite(c['median']).all() and np.all(np.array(c['minimum'])<=c['median'])
                and np.all(np.array(c['maximum'])>=c['median']),'Window support')
    return v


def run(a):
    changes = []
    def read_case(root,label):
        q,z,failed = check_path(root,label)
        changes.extend(failed)
        return q,z,failed
    with patch.object(pair,'check_path',read_case), patch.object(pair,'validate',validate):
        if a.mode=='paired':
            result,tab = pair.audit(a.root,a.folder)
            result['diagnostic'] = [{k:v[k] for k in ('label','path','t','binding','peak')}
                                    for v in changes]
            if changes:
                tab['failures.csv'] = changes
            obj = pair
            v = pair.finish(private_directory(a.out),result,tab)
        elif a.mode=='branches':
            info = gap.gr.audit(a.folder,a.label,a.prices)
            require(info==gap.gr.load(a.prices,a.label)[0],'Branches')
            return
        elif a.mode=='spread':
            obj = spread
            v = spread.run(a.folder,a.out)
        elif a.mode=='gaps':
            obj = gap
            v = gap.run(a.root,a.folder,a.prices,a.out)
    v[REVISION] = digest(__file__,lf=True)
    (validate if obj is pair else obj.validate)(v)
    if a.publish:
        write_json(obj.OUT,v)
    else:
        require(v==read(obj.OUT),'Retained replay')
    print(a.mode,len(changes),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','folder','out','prices'):
        p.add_argument('--'+k,type=Path,required=k=='folder')
    p.add_argument('--label',choices=ep.CASES)
    p.add_argument('--mode',required=True,choices=['paired','branches','spread','gaps'])
    p.add_argument('--publish',action='store_true')
    run(p.parse_args())
