"""Post-check of announcement availability and reported growth denominators for section 259."""
import argparse
from pathlib import Path

import numpy as np

from . import execution as ex
from .record import (VERIFY,check_hashes,close,fingerprints,finish,mapped,private_directory,
                     read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_plan_levels_20261225.json'
FILES = [*ex.FILES,ex.OUT,Path(__file__).resolve()]
PLAN = dict(windows=[ex.EARLY,ex.NEW],day=10,quotes=ex.QUOTES,
            control='Prior month nominal log change and log basis. Same day CPI is not timely.',
            log_terms=['plan_to_plan','remove_last_miss','current_miss'],
            scope='Follow-up after the unadjusted reversal was seen. All outcomes retained.')


def load(base,night,src):
    source = ex.validate(read(ex.OUT))
    panel = rows(src/'history.csv',source['local_sha256']['history.csv'])
    require([r['month'] for r in panel]==ex.EARLY+ex.NEW,'Source dates')
    cpi = mapped([a for a in rows(ex.qc.q.lo.NBS) if a['series']=='CPI' and a['measure']=='mom'],'month')
    old = mapped(ex.pe.pv.co.archived(base/'生产决策_20261220/Mysteel'),'month')
    new = mapped(rows(night/'排产延续A/核验/monthly.csv',
                      read(ex.fe.OUT)['local_sha256']['monthly.csv']),'month')
    prod = {**old,**new}
    quotes = rows(night/'报价时点E/links.csv',read(ex.qc.OUT)['local_sha256']['links.csv'])
    prices = mapped([r for r in quotes if r['kind']=='rank' and r['key']=='10' and
                     r['quote']=='close'],'month')
    items = []
    for r in panel:
        t = r['month']
        u = ex.pe.lag(t)
        z = prices[u]
        p = float(z['spot'])-float(z['old_spot'])
        close(p-float(r['price']),np.log1p(float(cpi[u]['rate_pct'])/100.),1.e-12)
        require(z['current']==r['close_date']==r['settlement_date']<r['plan_release'][:10],'Quote clock')
        day = cpi[u]['release_date']
        release = r['plan_release'][:10]
        f,q,prev,prev_q = [float(prod[k][col]) for k in (t,u) for col in ('planned_t','actual_t')]
        close(f/prev_q-1.,float(r['f']))
        close(q/prev_q-1.,float(r['y']))
        values = {k:float(r[k]) for k in ['x','y','f','miss','close_basis','settlement_basis']}
        items.append(dict(**values,month=t,cpi=day,order='prior' if day<release else
                          ('same' if day==release else 'later'),nominal=p,
                          plan_to_plan=float(np.log(f/prev)),remove_last_miss=float(np.log(prev/prev_q)),
                          current_miss=float(np.log(q/f))))
    return items


def contributions(items,controls):
    def vec(k):
        return ex.vector(items,k)
    y = np.column_stack([vec('x'),np.log1p(vec('y')),*map(vec,PLAN['log_terms'])])
    np.testing.assert_allclose(y[:,2:].sum(1),y[:,1],rtol=0.,atol=1.e-13)
    A = np.column_stack([np.ones(len(items)),*map(vec,controls)])
    require(np.linalg.matrix_rank(A)==A.shape[1],'Full rank')
    x,g,*terms = (y-A@np.linalg.lstsq(A,y,rcond=None)[0]).T
    den = np.linalg.norm(x)*np.linalg.norm(g)
    require(den>1.e-14,'Variance')
    a,b,c = [float(x@v/den) for v in terms]
    close(a+b+c,float(x@g/den),1.e-12)
    return dict(plan_change=a,base_effect=b,execution=c,forecast=a+b,total=a+b+c)


def analyze(items):
    record = {}
    for tag,dates in zip(('early','primary'),PLAN['windows'],strict=True):
        data = [r for r in items if r['month'] in dates]
        require([r['month'] for r in data]==dates,'Calendar')
        d = dict(cpi={k:sum(v['order']==k for v in data) for k in ('prior','same','later')})
        for name in ['raw',*ex.QUOTES]:
            x = [] if name=='raw' else ['nominal',name+'_basis']
            cuts = [contributions(data[:j]+data[j+1:],x) for j in range(len(data))]
            d[name] = dict(original=ex.score(data,x),log=contributions(data,x),
                           omit={k:[min(r[k] for r in cuts),max(r[k] for r in cuts)] for k in cuts[0]})
        record[tag] = d
    return record


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['results'])==['early','primary'],'Specification')
    baseline = ex.validate(read(ex.OUT))
    for k,a in v['results'].items():
        require(sum(a['cpi'].values())==baseline['panels'][k]['raw']['n'],'CPI dates')
        for param,x in a['raw']['original'].items():
            close(x,baseline['panels'][k]['raw'][param],1.e-12)
        for name in ['raw',*ex.QUOTES]:
            b = a[name]['log']
            close(b['plan_change']+b['base_effect'],b['forecast'],1.e-12)
            close(b['forecast']+b['execution'],b['total'],1.e-12)
    return v


def run(base,night,src,out):
    private_directory(out)
    items = load(base,night,src)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),results=analyze(items)))
    return finish(out,v,{'terms.csv':items})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('base','night','src','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.src,a.out)
    for k,u in v['results'].items():
        print(k,u['cpi'])
        for j in ('raw',*ex.QUOTES):
            print(j,u[j]['original']['miss'],u[j]['log'],u[j]['omit']['plan_change'])
    if a.publish:
        write_json(OUT,v)
