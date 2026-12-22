"""Re-time only the stock observation. Retain exactly the production, price, and position constraints."""
import argparse
from calendar import monthrange
from datetime import date
from pathlib import Path

import numpy as np

from . import feed_common as fc
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,require,
                     write_json)

br = fc.st.qa.bridge
OUT = VERIFY/'lc_evidence_feed_clock_20261223.json'
FILES = [*fc.FILES,fc.OUT,Path(__file__).resolve()]
PLAN = dict(methods=['last','nearest','linear','geometric','first_after'],
            exact='If a label coincides with month end both endpoints are that label. Ties go to earlier.',
            quote=10,dates=fc.PLAN['dates'],terms=fc.PLAN['terms'],
            caution='Only last uses no next-month label. Other clocks are retrospective stress tests. '
                    'Linear = linear in tonnes; geometric = linear in log tonnes. '
                    'No interpolation enters the original observations.')


def brackets(weekly):
    days = sorted(weekly)
    before,after,low,high = [],[],[],[]
    for stamp in PLAN['dates']:
        year,month = map(int,stamp.split('-'))
        end = date(year,month,monthrange(year,month)[1])
        left = max(t for t in days if t<=end)
        right = min(t for t in days if t>=end)
        require(left.year==year and left.month==month and min(weekly[left],weekly[right])>0,'Month')
        before.append((end-left).days)
        after.append((right-end).days)
        low.append(weekly[left])
        high.append(weekly[right])
    return [np.array(x) for x in (before,after,low,high)]


def alternatives(before,after,low,high):
    u = before/np.maximum(1,before+after)
    yield 'last',low,np.zeros_like(u)
    yield 'nearest',np.where(before<=after,low,high),(before>after).astype(float)
    yield 'linear',low+u*(high-low),u
    yield 'geometric',np.exp(np.log(low)+u*np.log(high/low)),u
    yield 'first_after',high,(after>0.).astype(float)


def test_clock(f,targets,level):
    out = {}
    for key,z in f['results'].items():
        screen = z['screen']
        cap = min(z['room']/level,1.)
        a = screen['upper_else']
        hi = a+cap*max(0.,screen['upper_free']-a)
        wk = targets[1]-hi
        follows = screen['monthly_gap'] < -1.e-8 and wk>1.e-8
        out[key] = dict(weekly_margin=wk,opposite=bool(follows),
                        excluded=bool(follows and targets[0]<-1.e-8 and screen['first']))
    return out


def validate(v):
    check_hashes(v,FILES)
    f = read(fc.OUT)
    check_hashes(f,fc.FILES)
    require(v['plan']==PLAN and list(v['results'])==PLAN['methods'],'Choices')
    for n,r in v['results'].items():
        require(test_clock(f,r['stats'],r['level'])==r['bounds'] and 0<=r['later']<=len(PLAN['dates']),
                'Calendar replay')
        if n=='last':
            close(r['level'],f['sizes']['common_last']['mean'],1.e-10)
            close(max(abs(r['stats'][i]-f['goal'][i][0]) for i in (0,1)),0.,1.e-10)
            require(r['later']==0,'Timing')
    return v


def run(base,out):
    private_directory(out)
    f = read(fc.OUT)
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    src = br.intake(home,'lc_inventory.csv')
    weekly = {date.fromisoformat(r['date']):float(r['smelter_t']) for r in src}
    require(len(weekly)==len(src),'Unique labels')
    raw = base/'排产时点_20261220/库存口径/正式'
    price,_,physical = br.load(base,raw,br.tp.validate(read(br.tp.OUT)))
    pack = [(dates[-17:-1],np.asarray(q)[-17:-1]) for k,dates,q,_,_ in fc.st.qa.bridge.tp.tc.cm.panels(base,raw)
            if k=='weekly_last']
    require(len(pack)==1 and list(pack[0][0])==PLAN['dates'],'Calendar scale')
    qty = pack[0][1]
    before,after,low,high = brackets(weekly)
    close(abs(np.diff(np.log(low))-physical[2]).max(),0.,1.e-11)
    p,q = np.diff(price[5:21,9]),physical[0]
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),count=len(before),
             coinciding=int((before==0).sum()),before=int(before.max()),after=int(after.max()),results={})
    log = []
    for k,level,share in alternatives(before,after,low,high):
        change = np.diff(np.log(level))
        ratio = float(np.mean(level/qty))
        c = np.cov([p,q,change])
        ps,qs = c[:2,2]/c[0,0]
        stats = [float(qs+b*ps) for b in PLAN['terms']]
        bounds = test_clock(f,stats,ratio)
        v['results'][k] = dict(later=int((share>0).sum()),level=ratio,ps=float(ps),qs=float(qs),
                               stats=stats,bounds=bounds)
        for d,report in bounds.items():
            log.append(dict(name=k,tolerance=d,ratio=ratio,ps=float(ps),qs=float(qs),**report))
        print(k,int((share>0).sum()),ratio,stats,[b['excluded'] for b in bounds.values()],flush=True)
    return finish(out,validate(v),{'calendar.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    q = cli.parse_args()
    report = run(q.base,q.out)
    if q.publish:
        write_json(OUT,report)
