"""Independent recomputation from the private monthly table by QR and primal LP."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .record import VERIFY, close, months, read, require, rows


def minimum_scale(v,l,h,limits):
    """Minimize a common nonnegative multiplier on both model growth bounds."""
    n = len(v)
    D = np.diff(np.eye(n+1),axis=0)
    c = np.zeros(2*n+2)
    c[-1] = 1.
    A = np.zeros((2*n,len(c)))
    A[:n,n+1:-1] = np.eye(n)
    A[:n,-1] = -limits[1]
    A[n:,n+1:-1] = -np.eye(n)
    A[n:,-1] = limits[0]
    eq = np.r_[v@D,-v,0.]/np.linalg.norm(v)
    bounds = [*zip(l,h,strict=True)]+[(None,None)]*n+[(0.,None)]
    ans = linprog(c,A,np.zeros(2*n),eq[None],np.zeros(1),bounds,method='highs',
                  options={'primal_feasibility_tolerance':1.e-9,
                           'dual_feasibility_tolerance':1.e-9})
    require(ans.success and np.max(A@ans.x)<1.e-7 and abs(eq@ans.x)<1.e-7,'Primal LP')
    return float(ans.fun)


def check(folder):
    audit = read(folder/'audit.json')
    require(audit==read(VERIFY/'lc_evidence_quote_scale_20261222.json'),'Public record')
    def table(name):
        return rows(folder/name,audit['local_sha256'][name])
    inputs,records = table('inputs.csv'),table('moments.csv')
    columns = ['window','quote','rule','controls','comparator','sample','omitted']
    lookup = {tuple(row[x] for x in columns):row for row in records}
    require(len(lookup)==len(records),'Duplicate omission')
    gap = 0.
    tests = 0
    width = audit['limits'][1]-audit['limits'][0]
    for w,group in audit['results'].items():
        for k,calendars in group.items():
            for rule,views in calendars.items():
                panel = [row for row in inputs if (row['window'],row['quote'],row['rule'])==(w,k,rule)]
                dates = [row['month'] for row in panel]
                require(dates==months(*audit['plan'][w]),'Calendar')
                def curve(name):
                    return np.array([float(row[name]) for row in panel])
                def growth(name):
                    return np.array([float(row[name]) for row in panel[1:]])
                p = np.diff(curve('battery_low'))
                for lens,targets in views.items():
                    C = {'intercept':[],'ore':['sc6','mica'],'prior_ore':['prev_sc6','prev_mica']}[lens]
                    design = np.column_stack([np.ones(len(p)),*(growth(tag) for tag in C)])
                    for tag,row in targets.items():
                        y = growth(tag)
                        sets = [('all',row,dates[1:])]
                        if 'unflagged' in row:
                            keep = [m for m in dates[1:] if m not in audit['plan']['skip']]
                            sets.append(('unflagged',row['unflagged'],keep))
                        for sample,summary,keep in sets:
                            require(len(keep)==summary['n'],'Sample size')
                            ratios = []
                            corr = []
                            for omit in ['all',*keep]:
                                line = lookup.pop((w,k,rule,lens,tag,sample,omit))
                                use = np.array([m in keep and m!=omit for m in dates[1:]])
                                Q,_ = np.linalg.qr(design[use])
                                M = np.eye(sum(use))-Q@Q.T
                                v = np.zeros(len(use))
                                v[use] = M@y[use]
                                a,b = M@p[use],v[use]
                                rho = np.corrcoef(a,b)[0,1]
                                close(rho,float(line['corr']))
                                corr.append(rho)
                                if omit=='all':
                                    close(summary['corr'],rho)
                                    close(summary['observed_sd'],np.std(p[use],ddof=1))
                                    close(summary['other_sd'],np.std(y[use],ddof=1))
                                    require(summary['same']==sum((p*y>0)&use),'Direction count')
                                    lo,hi = audit['limits']
                                    outside = ((p<lo)&(y<lo))|((p>hi)&(y>hi))
                                    require(summary['simultaneous']==sum(outside&use),'Threshold count')
                                    budget = width*sum(b[b>0])
                                    lower = max(abs(a@b)-budget,0.)
                                    denom = np.linalg.norm(a)+np.sqrt(sum(use))*width/2
                                    close(summary['alignment'],lower/denom/np.linalg.norm(b))
                                    close(summary['share'],lower/abs(a@b) if a@b else 0.)
                                vals = []
                                for label in ['battery','means','days']:
                                    scale = minimum_scale(v,curve(label+'_low'),curve(label+'_high'),audit['limits'])
                                    vals.append(scale)
                                    gap = max(gap,abs(scale-float(line[label+'_scale'])))
                                    tests += 1
                                ratios.append(vals)
                            ratios = np.array(ratios)
                            gap = max(gap,max(abs(summary['scale']-ratios[0])),
                                      max(abs(summary['drop']-ratios[1:].min(axis=0))))
                            same = (np.array(corr[1:])*corr[0])>0
                            signs = (ratios[1:][same]>1.).sum(axis=0)
                            require(np.array_equal(signs,summary['signs']),'Omission counts')
    require(not lookup and gap<1.e-7,'Independent support check')
    return dict(records=len(records),programs=tests,maximum_gap=float(gap))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--folder',required=True,type=Path)
    print(check(cli.parse_args().folder))
