"""End effects, a dated supply interruption, and sign-robust versus realized support."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, eye, kron

from . import price_wedge as pw
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_expiry_tail_20261222.json'
FILES = [*pw.FILES,pw.OUT,Path(__file__).resolve()]
REPORT = dict(url='https://www.cnfin.com/gs-lb/detail/20250812/4284226_1.html',
              title='供应端扰动未平息 碳酸锂期货全线涨停',published='2025-08-12',
              retrieved='2026-12-22',source='中国金融信息网',type='report of issuer response',
              sha256='36752c1487c5fc0f4a1a39d85b39c29900e55ae642298f6fd544f05e0149021c')
PLAN = dict(contracts=['LC2508','LC2509'],anchor='2025-08-08',resumption_of_trading='2025-08-11',
            count=20,after=[0,1,3,6,12,24,49],columns=['free','flexible','starts'],
            note='Post hoc. Retain all dates. No new innovations in the tail. Compare a single '
                 'path to the requirement that all independent sign reversals stay feasible. '
                 'Do not attribute the entire price change to the interruption.')


def solve(L,h,y,tail,robust=True,skip=None):
    # Three free initial loadings per date. A common level wedge is unrestricted.
    n,dim = len(y),len(h)
    horizon = n+tail
    require(L.shape[1]>=horizon and L.shape[2]==dim,'Load dimensions')
    j,t = np.tril_indices(horizon,m=n)
    # Number of independent signed responses per constraint and date.
    count = len(j)
    cols = (dim*t[:,None]+np.arange(dim)).ravel()
    rr = np.repeat(np.arange(count),dim)
    contrib = vstack([csr_matrix((m[j-t].ravel(),(rr,cols)),shape=(count,dim*n)) for m in L])
    total = kron(eye(len(L)),csr_matrix((np.ones(count),(j,np.arange(count))),
                                         shape=(horizon,count)))
    size = len(L)*horizon
    if robust:
        k = len(L)*count
        end = csr_matrix(np.column_stack([np.zeros(size),-np.ones(size)]))
        A = vstack([hstack([contrib,-eye(k),csr_matrix((k,2))]),
                    hstack([-contrib,-eye(k),csr_matrix((k,2))]),
                    hstack([csr_matrix((size,n*dim)),total,end])],format='csr')
    else:
        k = 0
        A = hstack([-total@contrib,np.zeros((size,1)),-np.ones((size,1))],format='csr')
    keep = np.ones(n,dtype=bool)
    if skip is not None:
        keep[skip] = False
    E = hstack([csr_matrix(np.kron(np.eye(n),h)),csr_matrix((n,k)),np.ones((n,1)),
                np.zeros((n,1))],format='csr')[keep]
    obj = np.zeros(A.shape[1])
    obj[-1] = 1.
    bounds = [(None,None)]*(len(obj)-1)+[(0,None)]
    opt = linprog(obj,A,np.zeros(A.shape[0]),E,y[keep],bounds=bounds,method='highs',
                  options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    require(opt.success,opt.message)
    path = opt.x[:dim*n].reshape(n,dim)
    seq = []
    for end in range(horizon):
        lag = end-np.arange(min(end+1,n))
        effects = np.einsum('ijk,jk->ij',L[:,lag],path[:len(lag)])
        seq.append((abs(effects) if robust else -effects).sum(1))
    levels = np.array(seq)
    diff = y-opt.x[-2]-path@h
    quality = max(abs(opt.fun-max(0.,levels.max())),abs(diff[keep]).max(),
                  abs(opt.fun-y[keep]@opt.eqlin.marginals),
                  abs(A.T@opt.ineqlin.marginals+E.T@opt.eqlin.marginals+
                      opt.lower.marginals-obj).max())
    require(quality<1e-7,'Certificate')
    return dict(required=float(opt.fun),residual=float(quality),
                reach=float(abs(path).max()),minimum_by_variable=(1-levels.max(0)).tolist())


def event(base,book,news):
    ec = pw.ic.lag.cr.ec
    main,spot,bars,sessions,cpi,_ = ec.source(base,book)
    main = main[1:]
    require(len(main)==20 and [t['contract'] for t in main[-2:]]==PLAN['contracts'],'Calendar')
    require(digest(news)==REPORT['sha256'],'News archive')
    html = news.read_text(encoding='utf8')
    require(all(term in html for term in [REPORT['title'],REPORT['published'],'8月11日',
                 '宜春项目的采矿许可证8月9日到期后已暂停开采作业']),'Event description')
    days = sorted(spot)
    observations = []
    for r in main:
        code = r['contract']
        start,end = r['day'],r['end']
        window = days[days.index(start):days.index(end)+1]
        cut = window[-5]
        real = np.log(cpi[start[:7]][0]/cpi[end[:7]][0])
        initial = np.log(r['spot']/r['close'])
        pre = np.log(spot[cut]/r['spot'])
        post = np.log(spot[end]/spot[cut])
        total = np.log(spot[end]/r['close'])+real
        close(initial+real+pre+post,total,1e-12)
        observations.append(dict(contract=code,start=start,cut=cut,end=end,initial=initial,
                                 pre=pre,post=post,deflator=real,total=total))
    a = observations[-2]
    require(a['cut']==PLAN['anchor'] and days[days.index(a['cut'])+1]==PLAN['resumption_of_trading'],
            'Four actual price changes')
    vol = [abs(r['post']) for r in observations]
    data = dict(original_rank=1+int(sum(x>abs(a['post']) for x in vol)),count=len(vol),
                pre=float(a['pre']),post=float(a['post']),whole=float(a['pre']+a['post']),
                share=float(a['post']/(a['pre']+a['post'])),
                next=float(observations[-1]['pre']+observations[-1]['post']),
                origin=a['start'],cut=a['cut'],end=a['end'])
    return observations,data


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['source']==REPORT and len(v['cases'])==21,'Scope')
    close(v['event']['pre']+v['event']['post'],v['event']['whole'])
    for case,prior in zip(v['cases'],read(pw.OUT)['cases'],strict=True):
        require(case['id']==prior['id'],'Design')
        for label,values in case['series'].items():
            require(len(values)==len(PLAN['after']) and
                    min(np.diff([r['required'] for r in values]))>=-1e-7,'Horizon')
            require(all(r['residual']<1e-7 for r in values),'Verification')
        require((case['series']['all'][0]['required']<=1)==
                (prior['results']['real_close']['triple']['gap']<1e-7),'Different programs')
        require(all(x['required']<=y['required']+1e-7 for x,y in zip(
            case['series']['single'],case['series']['all'],strict=True)),'Path inclusion')
        if prior['leave']:
            for k,tag in [(-2,'skip_aug'),(-1,'skip_sep')]:
                require((prior['leave'][k]<1e-7)==(case['series'][tag][0]['required']<=1),
                        'Single omission')
    return v


def run(base,book,source,news,out):
    private_directory(out)
    obs,report = event(base,book,news)
    y = np.array([x['total'] for x in obs])
    close(float(np.ptp(y)),read(pw.ic.lag.cr.OUT)['market']['real_close']['range'],1e-11)
    v = dict(plan=PLAN,source=REPORT,sha256_lf=fingerprints(FILES),event=report,cases=[])
    for r in pw.ic.lag.validate(read(pw.ic.lag.OUT))['results']:
        path = source/f"{r['rule']}_{r['adjust']}.npy"
        require(digest(path)==r['sha'],'Source')
        Z,h = pw.ic.constraints(r,np.load(path,allow_pickle=False))
        L = Z[[0,4,8]]
        series = {}
        choices = [('all',True,None),('single',False,None)]
        if r['adjust']==4.:
            choices += [('skip_aug',True,18),('skip_sep',True,19)]
        for label,robust,skip in choices:
            series[label] = [solve(L,h,y,t,robust,skip) for t in PLAN['after']]
        v['cases'].append(dict(id=[r['rule'],r['adjust']],series=series))
        print(r['rule'],r['adjust'],round(series['all'][-1]['required'],3),flush=True)
    return finish(out,validate(v),{'windows.csv':obs})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','book','source','news','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    result = run(a.base,a.book,a.source,a.news,a.out)
    if a.publish:
        write_json(OUT,result)
