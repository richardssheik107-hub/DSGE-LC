"""Necessary pickup delays conditional on the observed calendar and policy stocks."""
import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np

from . import stock_switch_count as sw, stock_ladder as ladder, extension_read as er
from .record import (VERIFY, check_hashes, close, digest, fingerprints, private_directory,
                     read, require, write_csv, write_json)

sb,pb = sw.sb,sw.sb.pb
OUT = VERIFY/'lc_evidence_custody_clock_20261223.json'
FILES = list(dict.fromkeys([*sw.FILES,sw.OUT,*ladder.FILES,ladder.OUT,ladder.old.OUT,*er.FILES,
                           er.OUT,Path(__file__).resolve()]))
PLAN = dict(windows=['all','late'],offsets=[-1,0,1],models=['unrestricted','reference','alternative','relaxed'],
            days=list(range(29)),eps=1.e-7,roles=sw.PLAN['roles'],relaxation=[.10,.20],
            scope='End of month to removal. All subsequent gross outflows, even losses, '
                  'are credited first to outstanding pickups. No lower limit on daily throughput. '
                  'Right-censor the last month. No claim on individual contract dates.')


def inputs(base,offset,window):
    span = sb.WINDOWS[window]
    z = sb.data(base,offset,*span)
    rows,stocks,volumes = pb.load(base)
    panel = [r for r in rows if span[0]<=r['month']<=span[1]]
    A,b,sel,nodes = pb.calendar(panel,{k+timedelta(days=offset):v for k,v in stocks.items()},
                              volumes,return_nodes=True)
    require(np.array_equal(A,z['B']) and np.array_equal(b,z['rhs']) and
            np.array_equal(sel,z['Y']),'Original inventory and output calendar')
    return z,nodes


def clearing(z,nodes,r,days):
    """Old B need not increase demand or create a second sale.

    Upper-bound removals through day d by including the full production interval
    containing d and crediting every disappearance through the next stock node.
    The last month contributes no restriction.
    """
    n = len(nodes)
    y = r['reported']
    gaps = []
    for j,stamp in enumerate(z['months'][:-1]):
        start = nodes.index(pb.end(stamp))
        first = pb.end(stamp)+timedelta(days=days)
        k = next(i for i,d in enumerate(nodes) if d>=first)
        require(nodes[k]<=pb.end(z['months'][j+1]) and y[j,n-1+start]==1.,'Clock')
        gap = r['custody'][j]-y[j]
        gap[n-1+k] += 1.
        gap[start:k] -= 1.
        gaps.append(gap)
    return np.vstack(gaps)


def exercise(z,nodes,role,band):
    if role in PLAN['roles']:
        p,r = sw.tighter(z,band)
    else:
        p,r = sw.fixed(z,'wide',None)
    cost,m,b,c,d = p
    keep = m[:,-1]==0.
    require(np.all(m[~keep,-1]==-1.) and not c[:,-1].any(),'Free peak column')
    m,b = m[keep],b[keep]
    if role=='relaxed':
        free,early = PLAN['relaxation']
        m = np.vstack([m,r['free']-free*r['output'],r['early']-early*r['output']])
        b = np.r_[b,np.zeros(2*len(z['months']))]
    residual,optimal,rows,gaps,peaks = [],[],[],[],[]
    for day in PLAN['days']:
        short = clearing(z,nodes,r,day)
        matrix,rhs = np.vstack([m,short-cost]),np.r_[b,np.zeros(len(short))]
        x,level,dual = sb.audit_lp(cost,matrix,rhs,c,d)
        close(level,max(0.,max(short@x)),1.e-8)
        require(dual<PLAN['eps'] and (not residual or level<=residual[-1]+PLAN['eps']),'Monotonicity')
        residual.append(level)
        optimal.append(x)
        gaps.append(dual)
        peaks.append(float((r['custody']@x).max()))
        rows.append(dict(day=day,gap=level,dual=dual,peak=peaks[-1]))
    first = next((i for i,z0 in enumerate(residual) if z0<=PLAN['eps']),None)
    require(first is not None,'Extend horizon to report a censored result')
    locate = {}
    for day in sorted(set([7,14,21,max(0,first-1)])):
        short = clearing(z,nodes,r,day)
        values = []
        for row in short:
            x,level,dual = sb.audit_lp(row,m,b,c,d)
            values.append(level)
            gaps.append(dual)
        require(max(values)<=residual[day]+PLAN['eps'],'Marginal minima')
        locate[str(day)] = [stamp for stamp,v in zip(z['months'][:-1],values,strict=True)
                            if v>PLAN['eps']]
    return dict(first=first,days=residual,dual=max(gaps),forced=locate),rows,np.stack(optimal)


def run(base,out):
    private_directory(out)
    prior = sw.validate(read(sw.OUT))
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),windows={})
    checks,solutions = [],{}
    for window in PLAN['windows']:
        group = v['windows'][window] = {}
        for shift in PLAN['offsets']:
            z,nodes = inputs(base,shift,window)
            by = group[str(shift)] = {}
            for role in PLAN['models']:
                band = prior['bands'].get(PLAN['roles'].get(role))
                tag = f'{window}_{shift}_{role}'
                report,rows,solutions[tag] = exercise(z,nodes,role,band)
                checks.extend(dict(job=tag,**item) for item in rows)
                by[role] = report
                print(tag,report['first'],report['days'][7],report['days'][14],flush=True)
    with (out/'balances.npz').open('xb') as stream:
        np.savez(stream,**solutions)
    write_csv(out/'scores.csv',checks)
    v['hashes'] = {f:digest(out/f) for f in ['balances.npz','scores.csv']}
    write_json(out/'audit.json',validate(v))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['windows'])==PLAN['windows'],'Samples')
    for window,group in v['windows'].items():
        from .record import months
        stamps = months(*sb.WINDOWS[window])[:-1]
        require(list(group)==list(map(str,PLAN['offsets'])),'Dates')
        for models in group.values():
            require(list(models)==PLAN['models'],'Inputs')
            for model,a in models.items():
                scores = np.array(a['days'])
                eps = PLAN['eps']
                require(len(scores)==len(PLAN['days']) and 0.<=a['dual']<eps and
                        np.all(scores>=-eps) and np.max(np.diff(scores))<=eps and
                        np.array_equal(scores>eps,np.arange(len(scores))<a['first']) and
                        a['first'] in PLAN['days'],'Calendar bound')
                before = stamps
                require(set(map(int,a['forced']))=={7,14,21,max(0,a['first']-1)},'Days')
                for day,ls in a['forced'].items():
                    require(ls==sorted(set(ls)) and set(ls)<=set(before) and
                            (not ls or scores[int(day)]>eps),'Individual months')
                    before = ls
                lo = 'unrestricted' if model=='relaxed' else 'relaxed'
                if model!='unrestricted':
                    require(np.all(scores+eps>=np.array(models[lo]['days'])),'Nested feasible regions')
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    arg = cli.parse_args()
    if arg.publish:
        rec = validate(read(arg.out/'audit.json'))
        require(all(digest(arg.out/name)==h for name,h in rec['hashes'].items()),'Archives')
        write_json(OUT,rec)
    else:
        run(arg.base,arg.out)
