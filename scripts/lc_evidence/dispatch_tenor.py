"""#809. Freeze the quote date and re-measure only the maturity of the basis."""
from argparse import ArgumentParser
from datetime import date
from math import isfinite, log
from pathlib import Path

import numpy as np

from . import dispatch_delivery_terminal as delivery, dispatch_forecast_release as forecast
from . import live_curve_data as curve
from .record import ROOT, digest, fingerprints, mapped, read, require, rows, write_json

REG = ROOT/'references/lc_evidence_dispatch_tenor_20261229.json'
PUBLIC = ROOT/'docs/validation'/REG.name
FILES = list(dict.fromkeys([*delivery.FILES,delivery.PUBLIC,*forecast.FILES,forecast.PUBLIC,
                            *curve.FILES,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_tenor.py']))
DAYS = forecast.src.DAYS
QUOTES = ('close','settle')
GROUPS = ('true_bracket','spot_bridge','mixed')
TOL = 1.e-10
HORIZON = 30


def signature():
    reg = read(REG)
    require(reg['id']==809 and reg['basis']==[361,710,733,739,781,788,804] and reg['tolerance']==TOL
            and reg['clock']==dict(session=10,natural_days=HORIZON,near=1,far=2,primary_quote='close',
                                  secondary_quote='settle',two_active_legs=True)
            and len(DAYS)==22 and '2025-04' not in DAYS,'Registered schedule, classifications and quote priority')
    return delivery.canonical(fingerprints(FILES))


def tenor(spot, near, far, near_days, far_days):
    """One same-day log basis and endpoint envelope, without extrapolation."""
    require(all(isfinite(x) and x>0. for x in (spot,near,far))
            and 0<near_days<far_days and HORIZON<far_days,'Ordered prices and eligible short tenors')
    front,back = log(near/spot),log(far/spot)
    if near_days==HORIZON:
        return dict(group='true_bracket',exact=True,near=front,target=front,low=front,high=front)
    if near_days<HORIZON:
        left,right,lo,hi = front,back,near_days,far_days
        group = 'true_bracket'
    else:
        left,right,lo,hi = 0.,front,0,near_days
        group = 'spot_bridge'
    fraction = (HORIZON-lo)/(hi-lo)
    target = (1.-fraction)*left+fraction*right
    # Check the same interpolation as a slope from the left knot.
    np.testing.assert_allclose(target,left+(HORIZON-lo)*(right-left)/(hi-lo),rtol=0.,atol=TOL)
    return dict(group=group,exact=False,near=front,target=target,low=min(left,right),high=max(left,right))


def basis_losses(pred, observed, low, high):
    """Frozen squared-loss contrast D minus zero, with best/worst endpoint bounds."""
    p,y,l,u = map(np.asarray,(pred,observed,low,high))
    require(p.ndim==1 and p.shape==y.shape==l.shape==u.shape and len(p)>0
            and np.isfinite([p,y,l,u]).all() and (l<=y+TOL).all() and (y<=u+TOL).all(),
            'One common target and quote interval per nonempty group')
    base, zero = (p-y)**2,y*y
    paired = base-zero
    np.testing.assert_allclose(paired,p*(p-2.*y),rtol=0.,atol=TOL)
    lo,hi = [p*(p-2.*b) for b in (l,u)]
    best,worst = np.minimum(lo,hi),np.maximum(lo,hi)
    for b,bound in ((np.where(p>=0.,u,l),best),(np.where(p>=0.,l,u),worst)):
        np.testing.assert_allclose((p-b)**2-b*b,bound,rtol=0.,atol=TOL)
    result = dict(d_mse=float(base.mean()),zero_mse=float(zero.mean()),d_minus_zero=float(paired.mean()),
                  envelope=[float(best.mean()),float(worst.mean())])
    result.update(outside=bool(result['envelope'][0]>TOL),
                  wins=int((paired < -TOL).sum()),ties=int((abs(paired)<=TOL).sum()))
    return result


def _winner(scores):
    return dict(energy=float(np.mean([z['energy'] for z in scores])),
                point=float(np.mean([z['point'] for z in scores])),
                joint_sign=sum(bool(z['joint_sign']) for z in scores),
                joint_close=sum(bool(z['joint_close']) for z in scores),
                branch_close=float(np.mean([z['probability'] for z in scores])))


def _physical_scores(d, ix, basis):
    actual = d['actual'][ix].copy()
    actual[:,3] = basis
    rules = {'D':[d['branches'][i] for i in ix], 'simple':[d['w'][[i]] for i in ix]}
    require(np.array_equal(actual[:,:3],d['actual'][ix,:3]),
            'The three physical coordinates are unchanged')
    return {k:_winner([forecast.scores.metrics(a,y,np.zeros(4))
                       for a,y in zip(v,actual,strict=True)]) for k,v in rules.items()}


def calculate(d,table):
    """Compare original and alternative scores on identical dated subsets."""
    require(tuple(d['dates'])==DAYS and len(table)==len(DAYS),'Frozen #733 order')
    results = {}
    for quote in QUOTES:
        series = [r[quote] for r in table]
        results[quote] = {}
        for group in GROUPS:
            i = [j for j,r in enumerate(series) if r is not None and
                 (r['group']==group or group=='mixed')]
            require(i,'Use an available defined maturity group')
            x = np.array(i)
            p = d['mean'][x,3]
            original = d['actual'][x,3]
            alt, low, high = (np.array([series[j][k] for j in i]) for k in ('target','low','high'))
            near = np.array([series[j]['near'] for j in i])
            if quote=='close':
                np.testing.assert_allclose(near,original,rtol=0.,atol=TOL)
                near = original
            results[quote][group] = dict(
                n=len(i),exact=sum(series[j]['exact'] for j in i),
                original=basis_losses(p,original,original,original),
                same_quote_near=basis_losses(p,near,near,near),
                fixed30=basis_losses(p,alt,low,high),
                original_joint=_physical_scores(d,x,original),
                same_quote_near_joint=_physical_scores(d,x,near),
                fixed30_joint=_physical_scores(d,x,alt))
    return results


def inputs(study,lab,edition):
    """Read only established, signed market inputs and archived branch scores."""
    study,lab = Path(study).resolve(),Path(lab).resolve()
    require(edition in ('A','B') and all(p.is_dir() and not p.is_relative_to(ROOT) for p in (study,lab)),
            'Authorized local archives outside the repository')
    pub = read(delivery.PUBLIC)
    delivery.verify(pub)
    forecast.verify(read(forecast.PUBLIC))
    sha = pub['private_output_sha256']['crosswalk.csv']
    cross = mapped(rows(lab/'delivery739/repository_recheck'/edition/'crosswalk.csv',sha),'issue_month')
    require(len(cross)==24 and set(DAYS)<=cross.keys(),'Complete #739 issue-month bridge')
    d = forecast.src.load(study,edition)
    core,_,_,h = forecast.src._market_rows(study,edition)
    days,_,raw,_ = curve.src.market(study/'真实校准_20261225')
    cal = {m:[s for s in days if s[:7]==m] for m in {q[:7] for q in days}}
    table = []
    for i,m in enumerate(DAYS):
        row,source = cross[m],core[m]
        day = cal[m][9]
        month1,month2 = (curve.src.shift(m,k) for k in (1,2))
        expiries = [cal[z][9] for z in (month1,month2)]
        codes = [curve.name(m,k) for k in (1,2)]
        require(row['issue_day']==source['day']==day and source['source_p']=='book'
                and row['same_contract']==source['contract']==codes[0]
                and row['terminal_month']==month1 and row['expiry_session_10']==expiries[0]
                and row['next_month_quoted_contract']==codes[1],
                'Same archived trading day, spot series and scheduled expiry')
        if month1 in cross:
            require(cross[month1]['same_contract']==codes[1]
                    and cross[month1]['expiry_session_10']==expiries[1],'Second maturity follows same clock')
        terms = [(date.fromisoformat(e)-date.fromisoformat(day)).days for e in expiries]
        bars = [curve.quote(raw,day,c) for c in codes]
        active = all(z['vol'] and z['vol']>0 and z['interest']>0 for z in bars)
        range_ok = active and all(z['in_range']==1 for z in bars)
        spot = float(source['spot'])
        for k in QUOTES:
            bridge_key = 'F_close' if k=='close' else 'F_same_day_settle'
            delivery.close(bars[0][k],source[k])
            delivery.close(bars[0][k],row[bridge_key])
        delivery.close(spot,row['issue_spot'])
        delivery.close(log(bars[0]['close']/spot),d['actual'][i,3],TOL)
        q = {k:tenor(spot,*(z[k] for z in bars),*terms) if eligible else None
             for k,eligible in zip(QUOTES,(active,range_ok),strict=True)}
        table.append(dict(terms=terms,active=bool(active),settle_range=bool(range_ok),**q))
    return d,table,dict(bridge739=sha,forecast733=d['sha256'],supplemental=h)


def _coverage(table):
    terms = np.array([r['terms'] for r in table],dtype=int)
    return dict(months=len(table),two_active=sum(r['active'] for r in table),
                settle_both_in_range=sum(r['settle_range'] for r in table),
                dte=np.column_stack((terms.min(0),terms.max(0))).tolist())


def project(study,lab,edition):
    source = signature()
    d,table,anchors = inputs(study,lab,edition)
    body = dict(id=809,source=source,upstream=dict(forecast733=digest(forecast.PUBLIC,True),
                bridge739=digest(delivery.PUBLIC,True)), coverage=_coverage(table),result=calculate(d,table))
    verify(body)
    return dict(report=body,inputs=anchors,rows_signature=delivery.canonical(table))


def _check_losses(q,n):
    require(set(q)=={'d_mse','zero_mse','d_minus_zero','envelope','outside','wins','ties'}
            and all(isfinite(q[k]) and q[k]>=0. for k in ('d_mse','zero_mse'))
            and len(q['envelope'])==2 and all(isfinite(x) for x in q['envelope'])
            and q['envelope'][0]-TOL<=q['d_minus_zero']<=q['envelope'][1]+TOL
            and abs(q['d_mse']-q['zero_mse']-q['d_minus_zero'])<=TOL
            and type(q['outside']) is bool and q['outside']==(q['envelope'][0]>TOL)
            and 0<=q['wins']+q['ties']<=n and all(type(q[k]) is int and q[k]>=0 for k in ('wins','ties')),
            'Finite paired squared loss, sign and interval identities')


def verify(body):
    require(set(body)=={'id','source','upstream','coverage','result'} and body['id']==809
            and body['source']==signature() and body['upstream']==dict(
                forecast733=digest(forecast.PUBLIC,True),bridge739=digest(delivery.PUBLIC,True)),
            'Current source and published upstream receipts')
    c = body['coverage']
    require(set(c)=={'months','two_active','settle_both_in_range','dte'} and c['months']==len(DAYS)
            and 0<c['settle_both_in_range']<=c['two_active']<=len(DAYS)
            and len(c['dte'])==2 and 0<c['dte'][0][0]<=c['dte'][0][1]<c['dte'][1][0]<=c['dte'][1][1],
            'Ordered maturity coverage')
    require(set(body['result'])==set(QUOTES),'Original and alternative quote columns')
    for quote,expected in zip(QUOTES,(c['two_active'],c['settle_both_in_range']),strict=True):
        r = body['result'][quote]
        require(set(r)==set(GROUPS) and r['mixed']['n']==expected and
                r['true_bracket']['n']+r['spot_bridge']['n']==expected and
                r['mixed']['exact']==r['true_bracket']['exact'] and r['spot_bridge']['exact']==0,
                'Complete non-overlapping maturity cases')
        for a in r.values():
            n = a['n']
            require(type(n) is int and 0<n<=expected and type(a['exact']) is int and 0<=a['exact']<=n
                    and set(a)=={'n','exact','original','same_quote_near','fixed30',
                                'original_joint','same_quote_near_joint','fixed30_joint'},
                    'Valid scores for a single frozen sample')
            for name in ('original','same_quote_near','fixed30'):
                _check_losses(a[name],n)
                report = a[name+'_joint']
                require(set(report)=={'D','simple'},'Frozen empirical benchmarks')
                for row in report.values():
                    require(set(row)=={'energy','point','joint_sign','joint_close','branch_close'}
                            and all(isfinite(row[k]) and row[k]>=0. for k in ('energy','point'))
                            and 0<=row['branch_close']<=1.
                            and all(type(row[k]) is int and 0<=row[k]<=n for k in ('joint_sign','joint_close')),
                            'Finite four-coordinate scores and counts')
    require(all(a['original']==a['same_quote_near'] and a['original_joint']==a['same_quote_near_joint']
                for a in body['result']['close'].values()),
            'Original close results reproduced')
    return delivery.canonical(body)


def _same(path,body):
    if not path.exists():
        write_json(path,body)
    require(read(path)==body,'Immutable private verification receipt')


def main():
    p = ArgumentParser(description=__doc__)
    for k in ('study','lab'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(len({bool(a.study),bool(a.lab),bool(a.edition)})==1 and (not a.publish or a.edition=='B'),
            'Either portable verification or a complete private edition')
    if not a.study:
        print('Verified #809',verify(read(PUBLIC)))
        return
    receipt = project(a.study,a.lab,a.edition)
    folder = a.lab.resolve()/'tenor809'
    require(folder.resolve()==folder,'Dedicated private verification output')
    _same(folder/(a.edition+'.json'),receipt)
    if a.edition=='B':
        require(read(folder/'A.json')==receipt,'A and B independently verify identical rows and result')
    if a.publish:
        _same(PUBLIC,receipt['report'])
    print('Verified #809',a.edition,verify(receipt['report']))


if __name__=='__main__':
    main()

