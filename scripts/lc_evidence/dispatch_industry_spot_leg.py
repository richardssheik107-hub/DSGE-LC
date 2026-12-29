"""Paired constant-contract repricing, real spot and physical outcomes on D."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_industry_curve_move as c, dispatch_forecast_release as forecast
from . import dispatch_industry_displace as move
from .record import ROOT, VERIFY, read, require, fingerprints, digest

REG = ROOT/'references/lc_evidence_dispatch_industry_spot_leg_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*c.FILES,c.PUBLIC,*forecast.FILES,forecast.PUBLIC,*move.FILES,
                            REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_spot_leg.py']))
LABELS = ('p','a','C','Q','I','B')
MARKS = ('close','settle')


def signature():
    require(read(REG)['id']==873 and move.BAND==c.BAND==.01,'Original comparison')
    return c.issue.basis.canonical(fingerprints(FILES))


def columns(x):
    p,q,i,b,l1,l2 = np.asarray(x).T
    y = (l1+l2)/2
    return np.array([p,y-p,y,q,i,b]).T


def combine(o,p,h,j,f,g,change,branches,legs):
    """Cross-check data in levels. change is log CPI change for nominal series only."""
    o,p,h,j,f,g = [np.asarray(a,float).reshape(-1) for a in (o,p,h,j,f,g)]
    require(all((v>0.).all() for v in (o,p,h,j,f,g)),'Positive marks')
    x = np.column_stack((branches,legs))
    c._same(x[:,0],np.log(p/o)-change,'Real spot change, common address')
    c._same(x[:,3],np.log(f/p),'Contemporaneous monthly premium')
    c._same(x[:,4:],np.column_stack((np.log(f/h),np.log(g/j)))-change,'Same leg moves')
    delta = .5*(np.log(f/p)+np.log(g/p)-np.log(h/o)-np.log(j/o))
    c._same(columns(x)[:,1],delta,'Independent average relative premium')
    return x


def inputs(lab,edition):
    study = lab.parent.parent
    panel = forecast.src.load(study,edition)
    old = read(lab/'forecast733'/f'{edition}.json')
    require(old['seals']==panel['sha256'] and old['summary']==read(forecast.PUBLIC)
            and tuple(panel['dates'])==c.DATES,'Original observation and address table')
    core = c.clock.clock._market_rows(study,edition)[0]
    package = c.clock.actual_forward_quotes(lab,edition)
    levels = package['levels']['10']
    receipt = read(c.PUBLIC)
    c.verify(receipt)
    r = lab/'夜间_20261229'/'曲线共变'/f'私人{edition}.json'
    require(digest(r)==receipt['private'],'Matched original market quotes #860')
    market = read(r)['markets']
    moves = c._model(lab,edition,read(c.book.PUBLIC),read(c.issue.PUBLIC))
    with np.load(c.book.ref.private(lab)/'calendar'/f'{edition}.npz',allow_pickle=False) as reader:
        book = reader['book']
    with np.load(c.issue.basis.folder(lab)/f'third{edition}.npz',allow_pickle=False) as reader:
        third = reader['J']
    result = {}
    for i,d in enumerate(c.DATES):
        sel = slice(i*8,(i+1)*8)
        before,after = (slice(1,9),slice(9,73)) if d=='2026-03' else (slice(0,1),slice(1,9))
        def val(field,prior):
            idx = before if prior else after
            x = third[sel,:,idx] if field=='J' else book[sel,:,idx,c.book.rows.BOOK.index(field)]
            c._same(x[:,0],x[:,1],'Two collateral signs')
            return np.repeat(x[:,0].ravel(),8 if prior else 1)
        m = combine(val('P',True),val('P',False),val('H',True),val('J',True),
                    val('F',False),val('H',False),0.,panel['branches'][i],moves[d].reshape(-1,2))
        prior = c.clock.strip.src.src.shift(d,-1)
        for k in (prior,d):
            x,z = levels[k],core[k]
            require(x['day']==z['day'] and x['legs'][0]['code']==z['contract'],'D10 dates and first code')
            c._same(float(x['legs'][0]['close']),float(z['close']),'First contract close')
        require([z['code'] for z in levels[prior]['legs'][1:]]==[z['code'] for z in levels[d]['legs'][:2]],
                'Two matched codes')
        a = {}
        for mark in MARKS:
            def quote(day,index):
                x,why = c.clock.select_quote(levels[day],index,mark)
                require(why is None,'Complete quotes')
                return x
            truth = panel['actual'][i:i+1].copy()
            if mark=='settle':
                truth[0,3] = np.log(quote(d,0)/float(core[d]['spot']))
            a[mark] = combine(float(core[prior]['spot']),float(core[d]['spot']),
                              quote(prior,1),quote(prior,2),quote(d,0),quote(d,1),
                              np.log(package['cpi'][d]/package['cpi'][prior]),truth,
                              np.array(market[mark][d]['real'])[None,:])[0]
        result[d] = m,a
    return result


def sign(x):
    return (x>move.EPS).astype(int)-(x<-move.EPS).astype(int)


def masks(a,m):
    items = move.bounds(a,m)
    free = m.copy()
    free[:,1:3] = a[1:3]
    for k,v in move.bounds(a,free).items():
        if not k.startswith('qi_'):
            items['unrestricted_physical_'+k] = v
    err = m-a
    delta = columns(err)
    for k,i in [('p',0),('a',1),('C',2)]:
        items[k] = np.abs(delta[:,i])<=c.BAND
    items['paC'] = items['p'] & items['a'] & items['C']
    items['both'] = np.abs(err[:,4:]).max(1)<=c.BAND
    items['first4'] = ((sign(m[:,:4])==sign(a[:4])).all(1) &
                       (np.abs(err[:,:4]).max(1)<=c.BAND))
    items['first4_paC'] = items['paC'] & items['first4']
    require(np.array_equal(items['raw_close'],items['both'] & items['first4']),
            'Same signed physical and curve address')
    for case in ('prices','legs'):
        for metric in ('direction','band','close'):
            x = items[case+'_'+metric]
            require((x<=items['qi_'+metric]).all() and (x>=items['raw_'+metric]).all() and
                    (x<=items['unrestricted_physical_'+case+'_'+metric]).all(),'Relaxation order')
    return items


def moments(v):
    c._same(v,v.T,'Symmetric covariance')
    c._same(v[0]+v[1],v[2],'C=p+a in all moments')
    require(np.linalg.eigvalsh(v).min()>=-1.e-10,'Nonnegative variance')
    return dict(sd=np.sqrt(np.maximum(np.diag(v),0.)).tolist(),covariance=v.tolist())


def linked(x,dates):
    n = x[0].shape[1]
    v = np.zeros((n,n))
    for i in range(n):
        for j in range(i+1):
            v[i,j] = v[j,i] = c.shared.exact([z[:,[i,j]] for z in x],dates)
    return v


def window(rows,label,mark):
    days = c.WINDOWS[label]
    dates = [c._calendar_date(d) for d in days]
    x = [columns(rows[d][0]) for d in days]
    y = columns(np.array([rows[d][1][mark] for d in days]))
    shifts = [np.column_stack((a[:,1]+b[0],a[:,0]+b[1])) for a,b in zip(x,y,strict=True)]
    v = linked(x,dates)
    actual = np.cov(y.T,ddof=0)
    prior = read(c.PUBLIC)
    c._same(v[2,2],prior['model'][label]['real']['one_draw_shared']['variance']['common'],'Match D #860')
    c._same(actual[2,2],prior['observed'][mark]['matched'][label]['real']['variance']['common'],'Match observed #860')
    tests = [masks(rows[d][1][mark],rows[d][0]) for d in days]
    counts = {}
    for k in tests[0]:
        report,_ = c.calendar_hits.summarize([z[k] for z in tests],dates)
        counts[k] = [report['months'],report['calendar']['maximum'],report['matching_rows']]
    return dict(model=moments(v),observed=moments(actual),n=len(days),counts=counts,
                substitution_sd=np.sqrt(np.diag(linked(shifts,dates))).tolist())


def compute(lab,edition):
    code = signature()
    rows = inputs(lab,edition)
    detail = {d:dict(model=m.tolist(),actual={k:v.tolist() for k,v in a.items()}) for d,(m,a) in rows.items()}
    p = lab/'夜间_20261229'/'同码现货'/f'rows{edition}.json'
    c.issue.basis.seal(p,detail)
    w = {k:{m:window(rows,k,m) for m in MARKS} for k in c.WINDOWS}
    require(signature()==code,'Frozen code')
    return dict(id=873,private=digest(p),code=code,columns=list(LABELS),windows=w)


def verify(r):
    require(r['id']==873 and r['code']==signature() and list(LABELS)==r['columns'] and
            len(bytes.fromhex(r['private']))==32 and set(r['windows'])==set(c.WINDOWS),'Signed data')
    for label,days in c.WINDOWS.items():
        w = r['windows'][label]
        require(w['close']['model']==w['settle']['model'],'One D for both marks')
        for key in MARKS:
            u = w[key]
            for name in ('model','observed'):
                z = u[name]
                require(moments(np.array(z['covariance']))==z,'All moments reconstructed')
            require(u['n']==len(days) and all(0<=b<=a<=len(days) and a<=n<=1856
                         for a,b,n in u['counts'].values()),'Calendar and original windows')
            require(len(u['substitution_sd'])==2 and min(u['substitution_sd'])>=0,'Separate substitutions')
    return {m:r['windows']['all_22'][m]['counts']['raw_close'] for m in MARKS}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    require(not args.publish or args.lab,'A and B required')
    if args.lab:
        a,b = (compute(args.lab,ed) for ed in 'AB')
        require(a==b,'Same physical, market and financial records')
    else:
        a = read(PUBLIC)
    print(verify(a))
    if args.publish:
        c.issue.basis.seal(PUBLIC,a)
