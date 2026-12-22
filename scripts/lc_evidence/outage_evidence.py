"""External timing checks for plant-availability scenarios, independent of formal estimation."""
import argparse
import csv
from datetime import date
from itertools import product
from pathlib import Path
import re

import numpy as np

from . import outage_sources as src, outage_support as sup
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, measurement,
                     private_directory, read, require, write_json)

st, oc, on = sup.study, sup.oc, sup.on
FILES = list(dict.fromkeys([*sup.FILES, sup.OUT, Path(src.__file__), Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_outage_evidence_20261223.json'
DATES = [f'2024-{i:02d}' for i in range(4, 10)]
POOLS = ['may', 'april_brine', 'carry', 'april_all', 'selected_dates']
TESTS = ['quantities', 'average', 'last']
PLAN = dict(dates=DATES, pools=POOLS, units=sup.PLAN['units'], tests=TESTS,
            order=sup.OUTPUTS, single='One signed rectangular event per technology, all timing sets pooled',
            flexibility='Positive span or separating witnesses for entire dated response matrices', methods='Reuse the 336 responses. Add two preceding changes. '
            'Restrict observed windows rather than generating effectively unbounded supply histories.',
            observations='Daily and monthly route growth, ±5 t each month. Real prices enter via signs only.',
            mixed='Quantity changes share one scale. The price rows use strict signs without a fitted level. '
                  'Signed max-min slack, primal and dual. Bands <1e-8 unresolved. Auxiliary paths only.')


def text_pages(file, record):
    import pypdfium2 as pdf
    from bs4 import BeautifulSoup
    pages = {}
    if record['kind']=='pdf':
        with pdf.PdfDocument(file) as doc:
            for number in record['anchors']:
                page = doc[int(number)-1]
                layer = page.get_textpage()
                try:
                    pages[number] = layer.get_text_bounded()
                finally:
                    layer.close()
                    page.close()
    else:
        try:
            html = file.read_text(encoding='utf8')
        except UnicodeDecodeError:
            html = file.read_text(encoding='gb18030')
        pages['0'] = BeautifulSoup(html, 'html.parser').get_text()
    return {k: re.sub(r'\s+', '', s) for k, s in pages.items()}


def verify_files(base):
    directory = base/'夜间推进_20261223/停产预告外证/原件'
    detail = []
    for item in src.SOURCES:
        k = item['key']
        file = directory/(k+'.'+item['kind'])
        require(file.stat().st_size==item['size'] and digest(file)==item['sha256'], 'Source '+k)
        pages = text_pages(file, item)
        if item['kind']=='html':
            require(item['date'] in pages['0'], 'Page date '+k)
        else:
            require('/'+item['date']+'/' in item['url'], 'Filing date '+k)
        for i, terms in item['anchors'].items():
            require(all(w in pages[i] for w in terms), 'Passage '+k+'/'+i)
            detail.append(dict(key=k, file=file.name, page=i, hits=len(terms), sha256=digest(file)))
    return detail


def events():
    # Tianqi H1 report, pp.39 and 139. Match the printed investment percentage.
    cost, budget = 1107856313.53, 1477807100.
    require(round(100*cost/budget, 2)==74.97, 'Spending ratio')
    return dict(public_files=len(src.SOURCES), pdf_files=sum(r['kind']=='pdf' for r in src.SOURCES),
                blocks=sum(len(r['anchors']) for r in src.SOURCES), excluded=len(src.UNAVAILABLE),
                stages=dict(cumulative_spend=cost, budget=budget, ratio=cost/budget, anjufinish='2023-10-26', first_product='2023-12-21', transfer='2024-08',
                            days=(date(2023, 12, 21)-date(2023, 10, 26)).days),
                # Current output at respondent dates. No month totals or changes inferred.
                lower_daily_t={'2024-05-29/30':130, '2024-06-13':130, '2024-07-16/18':140})


def pool(name):
    """Dates describe the realized constraint. Pre-announcements may precede the window."""
    selected = []
    require(name in POOLS, 'Calendar')
    for t, (route, lead, length) in product(range(2, 10), st.SCENARIOS):
        april = t==4 and route=='salt' and length==1
        inherited = t in (2, 3) and route in ('sc', 'mica') and t+length in (4, 5)
        recent = (t>=7 or t==5 and route in ('sc', 'mica') and length<=2
                  or t==6 and route=='sc' and length==1)
        inside = {'may': t>=5, 'april_brine': t>=5 or april,
                  'carry': t>=5 or april or inherited, 'april_all': t>=4,
                  'selected_dates': recent or april or inherited}
        if inside[name]:
            selected.append((t, route, lead, length))
    return selected


def data(base):
    srcs = sup.summer.cost.panel(base)
    tab = [r for r in srcs if r['month'] in DATES]
    require([r['month'] for r in tab]==DATES, 'Observation period')
    daily = measurement(base/'第一阶段_产业依据与方程检验/研究复核', 'daily_local.csv', '计算结果')
    rate = np.diff(np.log(sup.summer.rc.calendar_days(DATES)))
    intervals = []
    for k in sup.TRAJECTORIES:
        values = [float(z[k+'_t']) for z in tab]
        intervals.extend(sup.summer.bounds(a, b, 5.) for a, b in zip(values[:-1], values[1:], strict=True))
    prices = []
    for t, row in zip(DATES, tab, strict=True):
        p = sorted((v['date'], float(v['P'])) for v in daily if v['date'][:7]==t and v['P'])
        close(float(row['monthly_spot']), float(np.mean([r[1] for r in p])), 1.e-6)
        prices.append([float(row['monthly_spot'])/float(row['cpi']), p[-1][1]/float(row['cpi'])])
    P = np.diff(np.log(prices), axis=0)
    require(np.min(abs(P))>1.e-8, 'Ambiguous price direction')
    raw = np.array(intervals)
    return dict(quantities=dict(monthly=raw.tolist(), daily=(raw-np.tile(rate, 3)[:, None]).tolist()),
                directions={k: np.sign(p).tolist() for k, p in zip(['average', 'last'], P.T, strict=True)})


def overlap(obs, previous):
    """121 used log declines. Here use log growth and require the same three common changes."""
    for key in PLAN['units']:
        b = np.array(obs['quantities'][key])
        require(b.shape==(15, 2) and np.all(b[:, 0]*b[:, 1]>0) and np.all(b[:, 1]>b[:, 0]), 'Bounds')
        same = b.reshape(3, 5, 2)[:, 2:].reshape(9, 2)
        require(np.max(abs(-same[:, ::-1]-previous['quantities'][key]))<1.e-11, 'Growth overlap')
    for k, v in obs['directions'].items():
        require(len(v)==5 and np.all(np.abs(v)==1) and
                np.max(abs(np.array(v[2:])+previous['directions'][k]))==0, 'Price overlap')
    rates = np.tile(np.diff(np.log(sup.summer.rc.calendar_days(DATES))), 3)
    require(np.max(abs(np.array(obs['quantities']['monthly'])-obs['quantities']['daily']
                       -rates[:, None]))<1.e-11, 'Calendar adjustment')


def paths(root, receipt):
    file = root/'linear.csv'
    require(digest(file)==receipt['local_sha256']['linear.csv'], 'Response fingerprint')
    with file.open(encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        for case in st.PLAN['cases']:
            curves = {}
            for key in st.SCENARIOS:
                g = []
                for h in range(st.WINDOW+1):
                    row = next(r)
                    require((row['case'], row['route'], int(row['lead']), int(row['duration']), int(row['h']))
                            ==(case, *key, h), 'Path ordering')
                    if h<=10:
                        g.append([float(row[k]) for k in sup.OUTPUTS])
                curves[key] = np.array(g)
            yield case, curves
        require(next(r, None) is None, 'Duplicate responses')


def movements(curves, name):
    items = pool(name)
    rates = []
    for start, route, lead, duration in items:
        notice = start-lead
        g = curves[route, lead, duration]
        levels = np.array([g[t-notice] if t>=notice else np.zeros(4) for t in range(4, 10)])
        rates.append(np.diff(levels, axis=0).T.ravel())
    return items, np.array(rates)


def objective(X, observed, unit, method):
    """Rows are inequalities, columns mixture weights and one positive observation scale."""
    intervals = np.array(observed['quantities'][unit])
    sign = np.sign(intervals[:, 0])
    lo, hi = np.sort(intervals*sign[:, None], axis=1).T
    q = X[:, :15]*sign
    a = np.column_stack((np.vstack((q.T, -q.T)), np.r_[-lo, hi]))
    if method=='quantities':
        return a
    p = X[:, 15:]*observed['directions'][method]
    return np.vstack((a, np.column_stack((p.T, np.zeros(5)))))


def check_one(curves, observed, expected=None):
    data, details = {}, []
    for name in POOLS:
        labels, matrix = movements(curves, name)
        may = matrix[:, 15]
        range_may = [float(may.min()), float(may.max())]
        rec = dict(n=len(labels), price_may=range_may, tests={})
        if expected is not None:
            require(expected[name]['n']==len(labels) and
                    np.max(abs(np.array(range_may)-expected[name]['price_may']))<1.e-10, 'First change')
        for unit, method in product(PLAN['units'], TESTS):
            a = objective(matrix, observed, unit, method)
            key = unit+'/'+method
            if expected is None:
                r = sup.solve_mixed(a)
                rec['tests'][key] = sup.stored(r)
                for i, value in enumerate(r['mixture']):
                    if value>0:
                        first, route, lead, duration = labels[i]
                        details.append(dict(pool=name, unit=unit, objective=method, start=first, route=route,
                                            lead=lead, length=duration, weight=value, decision=r['decision']))
            else:
                full = sup.unpack(expected[name]['tests'][key], len(labels), len(a))
                sup.certify_mixed(a, full)
        data[name] = rec
    return data, details


def projection(curves, obs):
    """One episode per process, including zero by free coefficients. Saturated dates union."""
    union = sorted(set().union(*(pool(k) for k in POOLS)))
    labels = [[item for item in union if item[1]==name] for name in sup.TRAJECTORIES]
    source = {}
    for name in ('april_all', 'carry'):
        index, g = movements(curves, name)
        source.update(zip(index, g[:, :15], strict=True))
    def factors(keys):
        X = np.stack([source[k] for k in keys])
        return X / np.linalg.norm(X, axis=1)[:, None]
    x, y, z = [factors(items) for items in labels]
    targets = np.stack([obs['quantities'][k] for k in PLAN['units']])
    center = targets.mean(axis=2).T
    radius = np.linalg.norm((targets[:, :, 1]-targets[:, :, 0])*.5, axis=1)
    best = np.full(2, np.inf)
    nearest = [[] for _ in range(2)]
    lower, discrepancy, error = 1., 0., 0.
    # Batching by route keeps memory under the size of one case's response table.
    slab = np.empty((len(y), len(z), 15, 3))
    slab[:, :, :, 1] = y[:, None, :]
    slab[:, :, :, 2] = z[None, :, :]
    for i, xi in enumerate(x):
        slab[:, :, :, 0] = xi
        A = slab.reshape(-1, 15, 3)
        q, r = np.linalg.qr(A)
        qt = q.transpose(0, 2, 1)
        diag = np.diagonal(r, axis1=1, axis2=2)
        lower = min(lower, float(np.min(abs(diag.prod(1)))*2/3))
        discrepancy = max(discrepancy, float(np.max(abs(A-q@r))))
        error = max(error, float(np.max(abs(qt@q-np.eye(3)))))
        dist = np.linalg.norm(center-q@(qt@center), axis=1)
        for k in range(2):
            j = int(dist[:, k].argmin())
            if dist[j, k]<best[k]:
                best[k] = dist[j, k]
                nearest[k] = [list(keys[h]) for keys, h in
                              zip(labels, (i, j//len(z), j%len(z)), strict=True)]
    return dict(triples=len(x)*len(y)*len(z), counts=list(map(len, labels)), lower=lower,
                error=error, reconstruction=discrepancy,
                cases={unit: dict(distance=float(best[k]), radius=float(radius[k]),
                                   nearest=nearest[k]) for k, unit in enumerate(PLAN['units'])})


def positive_span(X):
    """A positive null vector and full column rank imply every direction is feasible.

    Solve for the largest common positive weight floor. Certify robustness
    against the computed equality residual using a minimum-norm correction.
    For disjoint convex hulls use a strict separating coordinate instead.
    """
    m, n = X.shape
    B = np.vstack((X.T, np.ones(m)))
    singular = np.linalg.svd(B, compute_uv=False)
    target = np.r_[np.zeros(n), 1.]
    options = dict(method='highs', options={'primal_feasibility_tolerance':1.e-10,
                   'dual_feasibility_tolerance':1.e-10})
    ans = oc.program(np.r_[np.zeros(m), -1.], A_eq=np.column_stack((B, np.zeros(n+1))),
                     b_eq=target, A_ub=np.column_stack((-np.eye(m), np.full(m, 1./m))),
                     b_ub=np.zeros(m), **options)
    if ans.success:
        w = ans.x[:-1]
        size = minimum = float(w.min())
        sigma = float(singular[-1])
        require(sigma>1.e-8, 'No rank guarantee')
        residual = float(np.linalg.norm(B@w-target))
        size -= residual/sigma
        require(size>1.e-9, 'No numerical positive span margin')
        return dict(full=True, weights=w.tolist(), rows=m, dim=n, minimum=minimum, residual=residual,
                    sigma=sigma, margin=size)
    # A solver error alone does not establish separation.
    r = oc.program(np.r_[np.zeros(n), -1.], A_ub=np.column_stack((-X, np.ones(m))),
                   b_ub=np.zeros(m), bounds=[(-1., 1.)]*n+[(None, None)], **options)
    require(r.success and np.min(X@r.x[:-1])>1.e-9, 'No strict separator')
    return dict(full=False, weights=r.x[:-1].tolist(), rows=m, dim=n, margin=float(np.min(X@r.x[:-1])))


def span_audit(X, record):
    m, n = X.shape
    w = np.array(record['weights'])
    require((record['rows'], record['dim'])==(m, n) and record['margin']>1.e-9, 'Direction dimension')
    if record['full']:
        B = np.vstack((X.T, np.ones(m)))
        sigma = np.linalg.svd(B, compute_uv=False)[-1]
        err = np.linalg.norm(B@w - np.r_[np.zeros(n), 1.])
        require(len(w)==m and sigma>1.e-8 and float(w.min()-err/sigma)>1.e-9, 'No positive span')
        close(float(w.min()), record['minimum'], 1.e-10)
        close(float(sigma), record['sigma'], 1.e-10)
        close(float(err), record['residual'], 1.e-10)
        close(float(w.min()-err/sigma), record['margin'], 1.e-8)
    else:
        require(len(w)==n and np.min(X@w)>1.e-9, 'No separator')
        close(float((X@w).min()), record['margin'], 1.e-10)


def geometries(curves):
    for name in POOLS:
        yield name, movements(curves, name)[1]
    for name in sup.CALENDARS:
        yield 'june_'+name, -sup.window(curves, name)[0]

def geometry_record(curves):
    v = {k: positive_span(X) for k, X in geometries(curves)}
    for k, X in geometries(curves):
        span_audit(X, v[k])
    return v


def check_geometry(rec):
    require(list(rec)==POOLS+['june_'+k for k in sup.CALENDARS], 'Timing windows')
    for k, v in rec.items():
        n = 12 if k.startswith('june_') else 20
        m = (len(sup.CALENDARS[k[5:]])*12 if k.startswith('june_') else len(pool(k)))
        require((v['rows'], v['dim'])==(m, n) and v['margin']>1.e-9, 'Span receipt')
        w = np.array(v['weights'])
        require(np.isfinite(w).all(), 'Invalid certificate')
        if v['full']:
            require(len(w)==m and np.min(w)>0 and v['sigma']>1.e-8 and v['residual']>=0,
                    'Positive weights')
            close(float(np.sum(w)), 1., 1.e-9)
            close(float(np.min(w))-v['residual']/v['sigma'], v['margin'], 1.e-10)
        else:
            require(len(w)==n and np.max(abs(w))<=1+1.e-9, 'Separator dimension')


def check_projection(a, observed, other=None):
    require(a['counts']==[112, 112, 96] and a['triples']==112*112*96 and a['lower']>1.e-5 and
            max(a['error'], a['reconstruction'])<1.e-10, 'Episode sweep accuracy')
    allowed = sorted(set().union(*(pool(k) for k in POOLS)))
    for key in PLAN['units']:
        row = a['cases'][key]
        radius = np.linalg.norm(np.diff(np.array(observed['quantities'][key]), axis=1))*.5
        close(row['radius'], float(radius), 1.e-12)
        require(row['distance']>=0 and [e[1] for e in row['nearest']]==sup.TRAJECTORIES
                and all(tuple(e) in allowed for e in row['nearest']), 'Episode representation')
        if other is not None:
            close(row['distance'], other['cases'][key]['distance'], 1.e-9)


def validate(v, replay=False):
    check_hashes(v, FILES)
    require(v['plan']==PLAN and list(v['cases'])==on.pd.NAMES and v['events']==events(), 'Experiment')
    require(v['events']['public_files']==len({r['sha256'] for r in src.SOURCES})==23 and
            len(src.UNAVAILABLE)==5 and v['events']['blocks']==37, 'Source coverage')
    require(list(v['local_sha256'])==['source_audit.csv', 'timings.csv'] and
            all(len(h)==64 for h in v['local_sha256'].values()), 'Output inventory')
    overlap(v['sample'], sup.validate(read(sup.OUT))['sample'])
    for case, sections in v['cases'].items():
        require(list(sections)==POOLS, 'Missing calendar')
        for name, result in sections.items():
            require(result['n']==len(pool(name)) and len(result['tests'])==6, 'Missing support')
            for unit, method in product(PLAN['units'], TESTS):
                r = result['tests'][unit+'/'+method]
                sup.unpack(r, result['n'], 30 if method=='quantities' else 35)
                require(np.isfinite(r['gap']) and r['scale']>=0 and
                        r['decision']==oc.verdict(r['gap'], r['gap']), 'Support decision')
        check_geometry(v['geometry'][case])
        check_projection(v['single'][case], v['sample'])
        if replay:
            model = on.News(case)
            cols = [on.NAMES.index(k) for k in sup.OUTPUTS]
            curves = {key: model.linear(on.shock(*key, st.WINDOW))[1][:11, cols] for key in st.SCENARIOS}
            check_one(curves, v['sample'], expected=sections)
            for key, X in geometries(curves):
                span_audit(X, v['geometry'][case][key])
            check_projection(v['single'][case], v['sample'], projection(curves, v['sample']))
    return v


def run(base, root, out):
    private_directory(out)
    verified = verify_files(base)
    obs = data(base)
    overlap(obs, sup.validate(read(sup.OUT))['sample'])
    receipt = st.validate(read(st.OUT))
    v = dict(plan=PLAN, events=events(), sha256_lf=fingerprints(FILES), cases={}, geometry={}, single={}, sample=obs)
    rows = []
    for name, curves in paths(root, receipt):
        rec, details = check_one(curves, obs)
        check_one(curves, obs, expected=rec)
        v['cases'][name] = rec
        v['geometry'][name] = geometry_record(curves)
        v['single'][name] = projection(curves, obs)
        print(name, flush=True)
        rows.extend(dict(case=name, **row) for row in details)
    return finish(out, v, {'source_audit.csv': verified, 'timings.csv': rows})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'root', 'out'):
        p.add_argument('--'+k, type=Path)
    p.add_argument('--publish', action='store_true')
    p.add_argument('--replay', action='store_true')
    a = p.parse_args()
    if not a.base:
        require(not a.root and not a.out and not a.publish, 'Missing base')
        validate(read(OUT), replay=a.replay)
        print('Rechecked local RE and all certificates' if a.replay else 'Receipt only')
        return
    require(a.root and a.out and not a.replay, 'Local paths')
    v = validate(run(a.base, a.root, a.out))
    if a.publish:
        write_json(OUT, v)
    if OUT.exists():
        require(v==validate(read(OUT)), 'Replay differs')
    print('Confirmed sources and initial months')


if __name__=='__main__':
    main()
