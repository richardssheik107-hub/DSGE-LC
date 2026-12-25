"""#473–475b: verify the public record or replay saved LP certificates without optimizing."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import live_survey_comparator as paired
from .live_market_release import check_private
from .record import ROOT, read, require, rows, mapped

steel,full,prior,src = paired.steel,paired.full,paired.prior,paired.src
MODULES = [(prior,'批次库存'),(full,'前序产量'),(steel,'同源周转'),(paired,'同窗周转')]


def certificate(row,A,b,limits,n):
    """Primal objective and feasible lower bound on the original unscaled LP."""
    x = np.asarray(json.loads(row['primal']),dtype=float)
    y = np.asarray(json.loads(row['dual']),dtype=float)
    require(x.shape==limits.shape==(A.shape[1],) and y.shape==b.shape==(A.shape[0],)
            and min(x)>=0 and max(y)<=0,'Signed LP vectors')
    residual = A@x-b
    require(max(residual)<prior.T,'Primal infeasibility')
    c = np.zeros_like(x)
    c[-1] = 1.
    penalty = np.maximum(0.,y@A-c)@limits
    lower = max(0.,float(y@b-penalty)-1.e-10)
    without_extra = A[n:2*n,:-1]@x[:-1]-b[n:2*n]
    status = ('excluded' if lower>prior.EPS else
              'possible' if max(without_extra)<=prior.T else 'open')
    require(status==row['status'] and abs(x[-1]-float(row['upper']))<1.e-11
            and abs(lower-float(row['lower']))<1.e-9 and -1.e-9<=x[-1]-lower<1.e-7,
            'Wrong stored bound or decision')


def replay(study,v):
    directory = study/'实据校核_20261225'
    pins = read(src.OUT)['local_sha256']
    levels = rows(directory/('库存月数'+v)/'levels.csv',pins['levels.csv'])
    support = rows(directory/('库存月数'+v)/'support.csv',pins['support.csv'])
    routes = mapped(rows(study/'真实校准_20261225'/('工艺'+v)/'routes.csv',
                         read(src.PIN['emp_routes'])['local_sha256']['routes.csv']),'month')
    actual = mapped(rows(directory/('排产'+v)/'issues.csv',
                         read(src.PIN['live_plan'])['local_sha256']['issues.csv']),'target')
    totals = Counter()
    comparisons = {}
    for module,folder in MODULES:
        public = read(module.OUT)
        cache = {}
        ledger = rows(directory/(folder+v)/'bounds.csv',public['local_sha256']['bounds.csv'])
        require(len(ledger)==public['checks'],'Ledger size')
        for r in ledger:
            g,s,m = r['group'],r['scope'],r['mode']
            w,survey = r.get('window','long'),r.get('survey','steel')
            h,d = int(r['h']),r['dropped']
            key = g,s,m,w,survey
            if key not in cache:
                items = [a for a in levels if a['survey']==survey and
                         (w=='long' or a['month'] in src.PAIRED)]
                cap = max(float(z['upper']) for z in support if g=='all' or int(z['dynamic']))
                if module is steel:
                    data = steel.inputs(items,routes,actual,s,m)
                else:
                    data = prior.inputs(items,routes,s)
                    if module is full:
                        data = full.extend(data,routes,s)
                    elif module is paired:
                        # Construct the 24 raw monthly flows directly, without slicing a 42-month table.
                        dates = paired.months('2024-07','2026-06')
                        x = np.array([[float(routes[t][k+'_t']) for k in prior.previous.ROUTES] for t in dates])
                        radius = .5 if s=='band' else 0.
                        data = (*data[:3],x-radius,x+radius,np.array([dates.index(a['month']) for a in items]))
                cache[key] = data,cap,[a['month'] for a in items]
            data,cap,dates = cache[key]
            params = prior.omit(data,dates.index(d)) if d else data
            if module is prior:
                design = prior.design(params,cap,h,m,r['opening']=='True')
            else:
                unknown = (r['unknown']=='True') if module is full else h>2
                design = full.design(params,cap,h,m,unknown)[:3]
            certificate(r,*design,len(params[0]))
            totals[r['status']] += 1
            if module is steel:
                comparisons[key,h,d] = r
            if module is paired:
                other = comparisons.pop((key,h,d))
                require(r['steel']==other['status'] and
                        paired.compare(dict(lower=float(r['lower']),upper=float(r['upper'])),other)
                        ==r['change'],'Matched source comparison')
    require(not comparisons,'Unmatched controls')
    return dict(totals)


def validate(study=None):
    report = paired.validate(read(paired.OUT))
    require(report['checks']==760,'Matched controls')
    records = [read(module.OUT) for module,_ in MODULES]
    result = dict(checks=sum(r['checks'] for r in records),private='not requested')
    require(result['checks']==3056,'Total LP checks')
    if study is not None:
        require(not study.resolve().is_relative_to(ROOT),'Keep private branches outside the repository')
        for (module,folder),r in zip(MODULES,records,strict=True):
            check_private(study/'实据校核_20261225',folder,read(module.DOC)['id'],r)
        a,b = [replay(study,v) for v in ('A','B')]
        require(a==b and sum(a.values())==result['checks'],'A/B replay')
        result.update(private='A and B verified',per_copy=a)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path)
    print(validate(parser.parse_args().study))
