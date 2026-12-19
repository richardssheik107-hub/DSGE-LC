"""Can one common history account for all printed survey numbers at their precision?"""
import argparse
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog,OptimizeWarning

from . import early_output as e
from .record import HERE,VERIFY,read,close,require,fingerprints,check_hashes,finish,private_directory

pv=e.pv
FILES=[*e.FILES,e.OUT,HERE/'early_output_vintage_scope.json',Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_early_output_vintage_20261220.json'
SCENARIOS={'original':(False,False),'vary_2020':(False,True),'vary_2019':(True,False),
           'vary_both':(True,True)}
MODES=['all','no_dec_typo','no_annual_growth']


def pairs(heads,mode):
    v=np.eye(24)
    for r in heads:
        k=r['j']-1
        for field,(center,delta) in r['values'].items():
            if ((mode=='no_dec_typo' and field=='mom' and r['typo']) or
                (mode=='no_annual_growth' and field in ['yoy','yoy_ytd'])):
                continue
            # Physical amounts and growth rounded in the units on the preview.
            top=v[12:13+k].sum(axis=0) if 'ytd' in field else v[12+k]
            lo,hi=center-delta,center+delta
            key=f'{k+1}/{field}'
            if field in ('total','ytd'):
                yield key,top,hi
                yield key,-top,-lo
            else:
                base={'mom':v[11+k],'yoy':v[k],'yoy_ytd':v[:k+1].sum(axis=0)}[field]
                require(lo>-100,'Positive gross growth')
                yield key,top-(1+hi/100)*base,0.
                yield key,(1+lo/100)*base-top,0.


def fit(heads,mode,variable,witness):
    rows=list(pairs(heads,mode))
    key,A,h=map(np.array,zip(*rows))
    fixed=np.array(witness,float)
    require(fixed.shape==(24,) and min(fixed)>1,'Two full years')
    # Any better solution must satisfy the printed monthly upper amount
    # within this witness loss. Lower growth limits cap the corresponding
    # earlier-year denominators too. No imposed upper limit is needed.
    loss=max(0.,float(np.max(A@fixed-h)))
    max_q=max(sum(r['values']['total']) for r in heads)+loss
    minimum=min(1+(x-y)/100 for r in heads for f,(x,y) in r['values'].items()
                if f in ('mom','yoy'))
    cap=max(max_q,(max_q+loss)/minimum)
    free=np.repeat(variable,12)&np.any(A!=0.,axis=0)
    fixed[free]=1.
    a=A[:,free]
    b=h-A@fixed
    obj=np.r_[np.zeros(a.shape[1]),1.]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected: .*threads.*',
                                category=OptimizeWarning)
        test=linprog(obj,A_ub=np.column_stack([a,-np.ones(len(a))]),b_ub=b,method='highs',
                options={'threads':1,'primal_feasibility_tolerance':1e-9,
                         'dual_feasibility_tolerance':1e-9})
    require(test.success,'Vintage LP '+test.message)
    d=np.maximum(0.,-test.ineqlin.marginals)
    d/=max(1.,sum(d))
    z=fixed.copy()
    z[free]+=np.maximum(test.x[:-1],0.)
    gap=A@z-h
    upper=max(0.,float(max(gap)))
    lower=max(0.,float(-d@b+(cap-1)*np.minimum(0.,a.T@d).sum()))
    close(upper,float(test.fun),1.e-6)
    require(lower<=upper+1e-8 and upper-lower<1e-6 and upper<=loss+1e-6,'Duality')
    public=dict(fields=len(rows)//2,upper=upper,lower=min(upper,lower),fits=upper<1e-6,
                support=sorted(set(key[d>1e-8].tolist())) if lower>1e-6 else [])
    return public,dict(x=z.tolist(),weight=d.tolist(),bound=cap)


def direct(heads,history):
    old=history[:12]
    checks=[]
    for r in heads:
        j=r['j']
        for amount,year,x in [('total','yoy',old[j-1]),('ytd','yoy_ytd',sum(old[:j]))]:
            if amount not in r['values']:
                continue
            a,b=r['values'][amount]
            c,d=r['values'][year]
            left=max(a-b,(1+(c-d)/100)*x)
            right=min(a+b,(1+(c+d)/100)*x)
            if left>right+1e-6:
                checks.append(dict(j=j,field=year,disjoint_t=float(left-right)))
    return checks


def run(base,book,raw,out):
    sig=fingerprints(FILES)
    receipt=read(e.OUT)
    e.validate(receipt)
    x=pv.original(book,base)
    heads,d=pv.public(raw)
    require([r['sha256']for r in d]==[r['sha256']for r in receipt['source']['raw']],
            'Use the same snapshot as the primary check')
    prior=np.array([x[k][-1]for k in pv.months('2019-01','2020-12')])
    results=[]
    private=[]
    for length in (3,4,12):
        for mode in MODES:
            if mode=='no_dec_typo' and length!=12:
                continue
            for name,variable in SCENARIOS.items():
                public,detail=fit(heads[:length],mode,variable,prior)
                idx=dict(end=length,mode=mode,name=name)
                results.append(dict(**idx,**public))
                private.append(dict(**idx,**detail))
    checks=direct(heads,prior)
    r=dict(sha256_lf=sig,summary=dict(rows=results,conflicts=checks,
        max_width=max(x['upper']-x['lower'] for x in results)))
    validate(r)
    return finish(private_directory(out),r,{'proof.csv':private,'checks.csv':results})


def validate(r):
    check_hashes(r,FILES)
    z=r['summary']
    table=z['rows']
    keys={(q['end'],q['mode'],q['name']):q for q in table}
    require(len(keys)==len(table)==28 and z['max_width']<1e-6,'Cases')
    for x in table:
        require(0<=x['lower']<=x['upper']<=x['lower']+1e-6 and
                x['fits']==(x['upper']<1e-6) and (x['fits'] or x['lower']>1e-6),'Bounds')
        require(x['fields']=={'all':5*x['end']-2,'no_dec_typo':57,
                               'no_annual_growth':3*x['end']-1}[x['mode']],'Preview count')
        if x['mode']=='no_annual_growth':
            require(x['fits'],'Mismatch despite growth fields removed')
        fixed=keys[x['end'],x['mode'],'original']
        open_pair=keys[x['end'],x['mode'],'vary_both']
        require(open_pair['lower']<=x['upper']+1.e-8 and x['lower']<=fixed['upper']+1.e-8,
                'Nested vintage sets')
    return z


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('base','book','raw','out'):
        cli.add_argument('--'+name,type=Path)
    args=cli.parse_args()
    vals=[args.base,args.book,args.raw,args.out]
    require(not any(vals) or all(vals),'Supply all four arguments to replay')
    record=run(*vals) if args.base else read(OUT)
    summary=validate(record)
    if args.base and OUT.exists() and summary!=read(OUT)['summary']:
        print('Exact summary differs. Inspect the retained certificate before use.')
    print('Full-year unreconciled tonnes',
          [(x['name'],x['upper'])for x in summary['rows'] if x['end']==12 and x['mode']=='all'])
