"""#630 independent LP check in units of each month's prior observed production."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from . import dispatch_transfer as source
from .record import ROOT, read, digest, require, write_json, fingerprints

FILES=[*source.FILES,Path(__file__).resolve()]
delay=source.prior


def solve(ratio,gap,stock,sales,margin,free):
    """Use one variable for every extra remaining lot plus a uniform sales bound."""
    n=len(gap)
    require(n>1 and len(ratio)==len(stock)==len(sales)==n,'Contiguous multi-month support')
    A=np.eye(n)-np.diag(1./np.array(ratio[:-1]),-1)
    mat=np.column_stack((np.vstack((A,-A)),-np.tile(sales,2)))
    b=np.r_[gap,-np.array(gap)]+margin
    if free:
        idx=np.arange(2*n)%n!=0
        mat,b=mat[idx],b[idx]
    result=linprog(np.r_[np.zeros(n),1.],A_ub=mat,b_ub=b,
                   bounds=[(-x,x) for x in stock]+[(0.,None)],method='highs',
                   options={'primal_feasibility_tolerance':1.e-10,
                            'dual_feasibility_tolerance':1.e-10})
    require(result.success and np.max(mat@result.x-b)<1.e-8,'Independent LP witness')
    return float(result.fun)


def run(root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Private receipt')
    stamp=fingerprints(FILES)
    raw=read(root/'transfer630.json')
    require(raw['sha256_lf']==fingerprints(source.FILES) and
            raw['source']==digest(root/'delay629.json'),'Unchanged exact check')
    dates=delay.pool.DATES
    days=np.array(dates,dtype='datetime64[M]').astype(int)
    ranges=np.split(np.arange(len(days)),np.nonzero(np.diff(days)!=1)[0]+1)
    require(list(map(len,ranges))==[8,14],'Two separate runs of consecutive observations')
    gaps=[]
    for rule in delay.pool.RULES:
        binding=read(root/'hull617'/(rule+'.json'))['seals']
        for arm in source.P['arms']:
            path=root/'score608'/arm/(rule+'.json')
            require(digest(path)==binding[arm],'Same signed fields')
            item=read(path)
            for group,ix in enumerate(ranges):
                key=rule+'_'+arm
                q,h=np.array([item['survey'][dates[i]][:2] for i in ix]).T
                x=lambda k:np.array([item['fields'][dates[i]][k] for i in ix])
                # Independent inversion from the original delivery and holding identity.
                prior_lot=(x('due')-x('picked')-x('held'))/.01
                held=prior_lot+x('held')
                np.testing.assert_allclose(held,.09375*x('due')+.25*x('held'),atol=1.e-11,rtol=0.)
                for case,y in [('model',x('output')),('replace_q',q)]:
                    gap=h-y+x('gate')+x('loss')
                    for flag in ('fixed','free'):
                        a=solve(q,gap,held,x('flexible'),delay.eps,flag=='free')
                        b=raw['certificates'][key][case][flag][group]
                        gaps.append(abs(a-b['num']/b['den']))
    require(len(gaps)==64 and max(gaps)<1.e-8 and fingerprints(FILES)==stamp,
            'All 64 capacity values agree')
    r=dict(source=digest(root/'transfer630.json'),sha256_lf=stamp,comparisons=len(gaps),
           max_difference=max(gaps))
    if not out.exists():
        write_json(out,r)
    require(read(out)==r,'Repeatable verification')
    print(len(gaps),max(gaps))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('root','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    run(**vars(cli.parse_args()))
