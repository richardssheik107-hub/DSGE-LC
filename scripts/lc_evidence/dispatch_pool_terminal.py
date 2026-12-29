"""#804. Same-contract terminal sensitivities on the five fixed #803 dates."""
from datetime import date
from math import isfinite, log, sqrt
from pathlib import Path

from . import dispatch_delivery_terminal as bridge
from .record import ROOT, fingerprints, mapped, read, require, rows

REG = ROOT/'references/lc_evidence_dispatch_pool_price_20261229.json'
PILOT = ROOT/'references/lc_evidence_dispatch_pool_trial_20261229.json'
FILES = list(dict.fromkeys([*bridge.FILES,bridge.PUBLIC,REG,PILOT,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_pool_terminal.py']))
DAYS = tuple(read(PILOT)['dates'])
SOURCES = ('116_reconstructed','daily_range_only','incomplete_daily_range')


def _registration():
    spec, pilot = read(REG),read(PILOT)
    require(spec['id']==804 and spec['parents']==[733,739,774,788,803]
            and pilot['id']==803 and tuple(pilot['dates'])==DAYS and len(set(DAYS))==5
            and set(DAYS)<=set(bridge.forecast.DAYS) and spec['tolerance']['zero']==1.e-10,
            'Registered #804 dates and financial comparison')
    return spec['tolerance']['zero']


def signature():
    """Code, registration and published #739 receipt fingerprint."""
    _registration()
    return bridge.canonical(fingerprints(FILES))


def _price(row,key):
    y = bridge.num(row,key)
    require(y is None or (isfinite(y) and y>0.),'Finite positive same-contract price in '+key)
    return y


def endpoint(row,month):
    """Convert one signed #739 crosswalk row to a private endpoint descriptor.

    Exact means the #116 reconstructed once-delivery proxy. It has no official
    confirmation. Both endpoints use prices in the same month, so the nominal
    ratio is also their real log difference.
    """
    require(month in DAYS and row['terminal_month']==month,'Original #803 target month')
    prev = bridge.source.shift(month,-1)
    quoted = bridge.curve.name(prev,1)
    rolled = bridge.curve.name(month,1)
    quote_day = date.fromisoformat(row['issue_day'])
    expiry_day = date.fromisoformat(row['expiry_session_10'])
    require(row['issue_month']==prev and quote_day.isoformat()[:7]==prev
            and expiry_day.isoformat()[:7]==month and quote_day<expiry_day
            and row['same_contract']==quoted==bridge.curve.name(month,0) and quoted!=rolled
            and row['next_month_quoted_contract']==rolled
            and row['terminal_scored_607']=='True'
            and row['issue_scored_607']==row['linked_scored_607']==str(prev in bridge.forecast.DAYS),
            'Prior tenth-day quote and same-contract expiry, preserving the scoring gap')

    source = row['terminal_source']
    missing = int(row['number_missing_sessions'])
    complete = row['all_ten_volumes_verified']
    require(source in SOURCES and 0<=missing<=10 and complete in ('True','False')
            and row['signed_official_delivery']=='','Registered #739 settlement status')
    P = _price(row,'next_spot_same_source')
    exact = _price(row,'delivery_vwap_116')
    low, high = (_price(row,k) for k in ('conditional_vwap_low','conditional_vwap_high'))
    require(P is not None,'Signed target tenth-day same-source spot')
    out = dict(status='missing',delta=None,interval=None,trade_interval=None,source=source,
               issue_day=quote_day.isoformat(),expiry_day=expiry_day.isoformat(),contract=quoted,
               missing_sessions=missing,official=False)
    if source=='incomplete_daily_range':
        require(complete=='False' and exact is low is high is None,
                'Missing daily sessions cannot be filled by the expiry settle or a partial range')
        return out

    require(complete=='True' and missing==0 and low is not None and high is not None and low<=high,
            'Conditional VWAP envelope uses all ten archived sessions')
    envelope = (log(low/P),log(high/P))
    if source=='daily_range_only':
        require(exact is None,'Trade ranges do not give a reconstructed terminal price')
        out.update(status='range_only',interval=envelope,trade_interval=envelope)
    else:
        expiry = _price(row,'expiry_spot_116')
        require(exact is not None and low<=exact<=high and expiry is not None,
                'Reconstructed settlement and same-series spot signed by #116')
        bridge.close(expiry,P)
        delta = log(exact/P)
        out.update(status='reconstructed',delta=delta,interval=(delta,delta),trade_interval=envelope)
    return out


def load(lab,edition):
    """Read only the existing #739 private crosswalk. Return (ordered rows, SHA)."""
    lab = Path(lab).resolve()
    require(edition in ('A','B') and not lab.is_relative_to(ROOT),'Signed private #739 data')
    _registration()
    signed = read(bridge.PUBLIC)
    bridge.verify(signed)
    sha = signed['private_output_sha256']['crosswalk.csv']
    path = lab/'delivery739/repository_recheck'/edition/'crosswalk.csv'
    roster = mapped(rows(path,sha),'terminal_month')
    require(len(roster)==24 and set(DAYS)<=roster.keys(),'Complete signed #739 crosswalk')
    return {day:endpoint(roster[day],day) for day in DAYS},sha


def compare(end,u_D,u_pool):
    """Private paired comparison of realized errors, pooled minus original D."""
    a,b = float(u_D),float(u_pool)
    require(isfinite(a) and isfinite(b),'Finite signed spot forecast errors')

    def losses(delta):
        left,right = a+delta,b+delta
        return dict(D=left,pool=right,abs_change=abs(right)-abs(left),
                    square_change=(b-a)*(a+b+2.*delta))

    out = dict(signed_change=b-a,spot=losses(0.),delivery=None,bounds=None)
    delta, interval = end['delta'],end['interval']
    if interval is None:
        require(delta is None and end['status']=='missing','Missing endpoint has no bound or point')
        return out
    low,high = interval
    require(isfinite(low) and isfinite(high) and low<=high,'Finite original terminal bounds')
    if delta is not None:
        require(end['status']=='reconstructed' and low==delta==high,'Unique reconstructed endpoint')
        out['delivery'] = losses(delta)
    else:
        require(end['status']=='range_only','Interval comparison without a point estimate')
    candidates = [low,high]+[root for root in (-a,-b) if low<root<high]
    bounds = [losses(q) for q in candidates]
    out['bounds'] = {k:[min(t[k] for t in bounds),max(t[k] for t in bounds)]
                     for k in ('abs_change','square_change')}
    return out


def summary(endpoints,u_D,u_pool):
    """Equal-date loss comparison. Never combine ranges with reconstructed points."""
    require(tuple(endpoints)==DAYS and set(u_D)==set(u_pool)==set(DAYS),'Fixed five-date comparison')
    tol = _registration()
    cases = {d:compare(endpoints[d],u_D[d],u_pool[d]) for d in DAYS}
    exact = [q for q in cases.values() if q['delivery'] is not None]
    ranges = [q for q in cases.values() if q['delivery'] is None and q['bounds'] is not None]

    def aggregate(group,which):
        n = len(group)
        if not n:
            return None
        return dict(
            count=n,
            rmse_change=sqrt(sum(row[which]['pool']**2 for row in group)/n)
                        -sqrt(sum(row[which]['D']**2 for row in group)/n),
            mae_change=sum(row[which]['abs_change'] for row in group)/n,
            mse_change=sum(row[which]['square_change'] for row in group)/n,
            absolute_loss_counts=[sum(row[which]['abs_change'] < -tol for row in group),
                                  sum(abs(row[which]['abs_change']) <= tol for row in group),
                                  sum(row[which]['abs_change'] > tol for row in group)])
    n = len(ranges)
    range_summary = None if not n else {
        k:[sum(q['bounds'][k][i] for q in ranges)/n for i in range(2)]
        for k in ('abs_change','square_change')}
    return dict(coverage=dict(spot=len(DAYS),reconstructed=len(exact),range_only=n,
                              missing=len(DAYS)-len(exact)-n,official=0),
                spot_all=aggregate(list(cases.values()),'spot'),
                spot_same_reconstructed=aggregate(exact,'spot'),
                reconstructed=aggregate(exact,'delivery'),range_only_bound=range_summary)

