"""#748. Frozen D expected log-spot change scored on two same-contract endpoints."""
import argparse
from datetime import date
from pathlib import Path

import numpy as np

from . import (
    dispatch_delivery_terminal as terminal,
    dispatch_joint_trace as trace,
    dispatch_receipts as receipts,
    dispatch_settlement_release as pricing,
)
from .dispatch_renew_release import canonical
from .record import ROOT, VERIFY, digest, fingerprints, read, require, rows, finish, private_directory, write_json


REG = ROOT/'references/lc_evidence_dispatch_delivery_gap_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([
    *terminal.FILES, terminal.PUBLIC, *trace.FILES, trace.PUBLIC, *pricing.FILES, pricing.PUBLIC,
    REG, Path(__file__).resolve(),
]))
ARM = 'both_i1_near'
DAYS = tuple(trace.market.DATES)
EPS = 1.e-12
MODEL = ('expected_log_growth', 'basis', 'expected_log_spot_over_forward')
START = 4 + len(trace.FIELDS)
NEXT = START + len(trace.MEASURES)
LOG_SPOT = trace.MEASURES.index('logspot')
LOG_BASIS = trace.MEASURES.index('logbasis')


def plan():
    p = read(REG)
    population = p['sample']
    require(p['id'] == 748 and p['source'] == [739,710,656] and p['arm'] == ARM
            and p['epsilon'] == EPS and p['max_trace_bytes'] == 8*1024*1024
            and population['full_months'] == len(DAYS) == 22 and population['full_addresses'] == 1856
            and population['natural_links'] == 20
            and population['paired_overlap'] == len(population['delivery_months']) == 11,
            'Frozen endpoints, address support and comparison sizes')
    return p


def prior():
    delivery = read(terminal.PUBLIC)
    arithmetic = read(pricing.PUBLIC)
    model = read(trace.PUBLIC)
    terminal.verify(delivery)
    pricing.verify(arithmetic)
    trace.verify(model)
    return delivery, arithmetic, model


def model_month(block, expected):
    require(block.shape == (expected, NEXT+len(trace.MEASURES)) and np.isfinite(block).all(),
            'Complete signed model addresses')
    current = block[:, START+LOG_SPOT]
    expected_log = block[:, NEXT+LOG_SPOT]
    basis = block[:, START+LOG_BASIS]
    next_basis = block[:, 3]
    np.testing.assert_allclose(basis, next_basis, rtol=0., atol=EPS)
    growth = expected_log-current
    log_gap = expected_log-(current+basis)
    np.testing.assert_allclose(basis, growth-log_gap, rtol=0., atol=EPS)
    return dict(zip(MODEL, map(float, (growth.mean(), basis.mean(), log_gap.mean())), strict=True))


def model_rows(path, receipt, ref):
    p = plan()
    require(path.stat().st_size <= p['max_trace_bytes'], 'Use only the small archived branch panel')
    sha = digest(path)
    require(read(receipt) == dict(digest=sha, report=ref), 'Signed #656 panel bytes and public receipt')
    monthly = {}
    with np.load(path, allow_pickle=False) as saved:
        require(tuple(saved['dates']) == DAYS, 'Original dated model order')
        truth = saved['truth']
        require(truth.shape == (22,4) and np.isfinite(truth).all(), 'Signed four-coordinate outcomes')
        for i, day in enumerate(DAYS):
            n = 512 if day == '2026-03' else 64
            monthly[day] = model_month(saved[f'{ARM}_{i}'], n)
    require(digest(path) == sha, 'Stable signed #656 panel')
    return dict(zip(DAYS, truth, strict=True)), monthly, sha


def market_rows(crosswalk, expected_sha):
    panel = rows(crosswalk, expected_sha)
    require(len(panel) == 24 and len({r['issue_month'] for r in panel}) == 24, 'Complete #739 crosswalk')
    links = []
    for r in panel:
        t, u = r['issue_month'],r['terminal_month']
        require(u == terminal.source.shift(t,1)
                and r['same_contract'] == terminal.curve.name(t,1)
                and r['next_month_quoted_contract'] == terminal.curve.name(u,1) != r['same_contract']
                and r['issue_day'].startswith(t+'-') and r['expiry_session_10'].startswith(u+'-')
                and date.fromisoformat(r['issue_day']) < date.fromisoformat(r['expiry_session_10']),
                'Quote and terminal use the same expiring contract, not the successor quote')
        linked = t in DAYS and u in DAYS
        require(r['linked_scored_607'] == str(linked), 'Preserve the #739 original scoring gap')
        if linked:
            links.append(r)
    require(len(links) == 20, 'All natural adjacent links')
    linked = [r for r in links if r['delivery_vwap_116']]
    p = plan()['sample']
    require([r['terminal_month'] for r in linked] == p['delivery_months']
            and all(r['terminal_source'] == '116_reconstructed' and r['signed_official_delivery'] == ''
                    for r in linked), 'Fixed same-contract reconstructed overlap')
    return linked


def comparison(row, truth, monthly):
    t, u = row['issue_month'],row['terminal_month']
    p, f, s, d = (float(row[key]) for key in ('issue_spot','F_close','next_spot_same_source','delivery_vwap_116'))
    require(np.isfinite([p,f,s,d]).all() and min(p,f,s,d) > 0., 'Matched terminal and quote levels')
    market_basis = float(np.log(f/p))
    np.testing.assert_allclose(market_basis, [float(row['issue_basis']),truth[t][3]], rtol=0., atol=EPS)
    spot_real = float(truth[u][0])
    bridge = float(np.log(d/s))
    delivery_real = spot_real+bridge
    nominal_spot_over_quote = float(np.log(s/f))
    nominal_delivery_over_quote = float(np.log(d/f))
    implied_cpi_log_change = float(np.log(s/p))-spot_real
    require(abs(nominal_delivery_over_quote-nominal_spot_over_quote-bridge) < EPS
            and abs(delivery_real-(np.log(d/p)-implied_cpi_log_change)) < EPS,
            'Same quote denominator and inflation change in both endpoint comparisons')
    prediction = monthly[t]['expected_log_growth']
    return dict(issue_month=t, terminal_month=u, contract=row['same_contract'], market_basis=market_basis,
                **monthly[t], spot_real=spot_real, delivery_real=delivery_real, delivery_over_spot=bridge,
                spot_over_quote=nominal_spot_over_quote, delivery_over_quote=nominal_delivery_over_quote,
                implied_cpi_log_change=implied_cpi_log_change,
                error_spot=spot_real-prediction, error_delivery=delivery_real-prediction)


def average(entries, fields):
    return {k:float(np.mean([row[k] for row in entries])) for k in fields}


def direction(x):
    return (x > EPS).astype(int)-(x < -EPS).astype(int)


def scores(error, forecast, truth):
    return dict(bias=float(error.mean()), mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt(np.mean(error**2))),
                direction=int(np.count_nonzero(direction(forecast)==direction(truth))))


def sensitivity(panel):
    fields = ('market_basis', *MODEL, 'spot_real','delivery_real',
              'delivery_over_spot','spot_over_quote','delivery_over_quote')
    means = average(panel, fields)
    pred, p, d, shift, ep, ed = [np.array([row[k] for row in panel]) for k in (
        'expected_log_growth','spot_real','delivery_real','delivery_over_spot','error_spot','error_delivery')]
    require(len(panel) > 1 and np.isfinite([pred,p,d,shift,ep,ed]).all(), 'Complete paired error vectors')
    np.testing.assert_allclose([p-pred,d-pred,d-p,ed-ep], [ep,ed,shift,shift], rtol=0., atol=EPS)
    ap, ad = abs(ep),abs(ed)
    sp, sd = ep**2,ed**2
    changes = ad-ap

    def leave(x):
        return (x.sum()-x)/(len(panel)-1)

    def extrema(x):
        return [float(x.min()),float(x.max())]

    spot = scores(ep,pred,p)
    delivery = scores(ed,pred,d)
    return dict(
        n=len(panel), means=means, spot=spot, reconstructed_delivery=delivery,
        loss_change=dict(
            mae=float(changes.mean()), rmse=delivery['rmse']-spot['rmse'], mse=float((sd-sp).mean()),
            shift_mse=float(np.mean(shift**2)), cross=float(2.*np.mean(ep*shift)),
            wins=int((changes < -EPS).sum()), losses=int((changes > EPS).sum()),
            ties=int((abs(changes) <= EPS).sum()),
            leave_one_mae=extrema(leave(changes)),
            leave_one_rmse=extrema(np.sqrt(leave(sd))-np.sqrt(leave(sp))),
        ),
        target_direction_changes=int(np.count_nonzero(direction(p)!=direction(d))),
    )


def all_months(monthly, published):
    g = average(list(monthly.values()), MODEL)
    exact = published['panels']['D']['all']['means']
    arithmetic = dict(
        log_arithmetic_spot_growth=exact['outlook'],
        basis=exact['logbasis'],
        log_arithmetic_spot_over_forward=exact['premium_log'],
        level_growth_over_spot=exact['growth'],
        level_premium_over_spot=exact['premium'],
        level_basis_over_spot=exact['spread'],
    )
    require(abs(g['basis']-arithmetic['basis']) < EPS, '#656 and #710 basis on the same 22 months')
    return dict(n=len(monthly), addresses=published['targets'], expected_log=g, arithmetic_710=arithmetic,
                jensen_gap=arithmetic['log_arithmetic_spot_growth']-g['expected_log_growth'])


def _finite(values):
    return all(type(v) in (int,float) and np.isfinite(v) for v in values)


def verify(body, sources=None):
    p = plan()
    delivery, pricing_body, trace_body = prior() if sources is None else sources
    require(set(body) == {'id','sha256_lf','all22','overlap','private_output_sha256','trace_panel_sha256'}
            and body['id'] == 748 and body['sha256_lf'] == fingerprints(FILES)
            and receipts._hash(body['trace_panel_sha256'])
            and set(body['private_output_sha256']) == {'comparison.csv'}
            and receipts._hash(body['private_output_sha256']['comparison.csv']),
            'Portable aggregate only and source signatures')
    whole = body['all22']
    require(set(whole) == {'n','addresses','expected_log','arithmetic_710','jensen_gap'}
            and whole['n'] == 22 and whole['addresses'] == pricing_body['targets'] == 1856
            and set(whole['expected_log']) == set(MODEL) and _finite(whole['expected_log'].values())
            and whole['arithmetic_710'] == all_months({DAYS[0]:whole['expected_log']},pricing_body)['arithmetic_710']
            and _finite([whole['jensen_gap']]) and whole['jensen_gap'] >= -EPS
            and abs(whole['jensen_gap']-(
                whole['arithmetic_710']['log_arithmetic_spot_growth']-whole['expected_log']['expected_log_growth']
            )) < EPS, 'Separate arithmetic and expected-log moments')
    report = body['overlap']
    n = report['n']
    reference = delivery['summary']['linked_607']
    require(set(report) == {'n','means','spot','reconstructed_delivery','loss_change','target_direction_changes'}
            and type(n) is int and n == p['sample']['paired_overlap'] == reference['shared_n'] == 11
            and type(report['target_direction_changes']) is int and 0 <= report['target_direction_changes'] <= n,
            'Same reconstructed target set and no monthly values')
    means = report['means']
    require(set(means) == {'market_basis', *MODEL, 'spot_real','delivery_real',
                            'delivery_over_spot','spot_over_quote','delivery_over_quote'}
            and _finite(means.values()), 'Only the registered model, basis and outcome aggregates')
    require(all(abs(row['expected_log_growth']-row['basis']-row['expected_log_spot_over_forward']) < EPS
                for row in (whole['expected_log'],means))
            and abs(means['delivery_real']-means['spot_real']-means['delivery_over_spot']) < EPS
            and abs(means['delivery_over_quote']-means['spot_over_quote']-means['delivery_over_spot']) < EPS,
            'Separate model basis, nominal cash comparison and real target change')
    for side in ('spot','reconstructed_delivery'):
        r = report[side]
        require(set(r) == {'bias','mae','rmse','direction'} and _finite(r.values())
                and abs(r['bias']) <= r['mae']+EPS <= r['rmse']+2.*EPS
                and abs(r['bias']-(means['spot_real' if side=='spot' else 'delivery_real']
                                  -means['expected_log_growth'])) < EPS
                and type(r['direction']) is int and 0 <= r['direction'] <= n,
                'Same frozen expected-log forecast on both real endpoints')
    delta = report['loss_change']
    require(set(delta) == {'mae','rmse','mse','shift_mse','cross','wins','losses','ties',
                           'leave_one_mae','leave_one_rmse'}
            and _finite(delta[k] for k in ('mae','rmse','mse','shift_mse','cross'))
            and all(type(delta[k]) is int and delta[k] >= 0 for k in ('wins','losses','ties'))
            and delta['wins']+delta['losses']+delta['ties'] == n and delta['shift_mse'] >= 0,
            'Complete paired loss counts')
    spot, rebuilt = report['spot'],report['reconstructed_delivery']
    require(abs(delta['mae']-(rebuilt['mae']-spot['mae'])) < EPS
            and abs(delta['rmse']-(rebuilt['rmse']-spot['rmse'])) < EPS
            and abs(delta['mse']-(rebuilt['rmse']**2-spot['rmse']**2)) < EPS
            and abs(delta['mse']-delta['shift_mse']-delta['cross']) < EPS,
            'Squared error change includes the cross term')
    for key in ('mae','rmse'):
        limits = delta['leave_one_'+key]
        require(type(limits) is list and len(limits) == 2 and _finite(limits)
                and limits[0] <= limits[1]
                and (key != 'mae' or limits[0]-EPS <= delta[key] <= limits[1]+EPS),
                'Every paired leave-one case')
    return canonical(body)


def project(bridge, model, out, edition):
    require(edition in ('A','B'), 'Use the two signed #739 editions')
    bridge, model, out = (p.resolve() for p in (bridge,model,out))
    require(all(not p.is_relative_to(ROOT) for p in (bridge,model,out))
            and not any(out.is_relative_to(p) for p in (bridge,model)), 'Private disjoint archives and output')
    public = prior()
    crosswalk = market_rows(bridge/edition/'crosswalk.csv', public[0]['private_output_sha256']['crosswalk.csv'])
    truth, monthly, sha = model_rows(model/'panel.npz',model/'summary.json',public[2])
    comparison_rows = [comparison(row,truth,monthly) for row in crosswalk]
    body = dict(id=748, sha256_lf=fingerprints(FILES), all22=all_months(monthly,public[1]),
                overlap=sensitivity(comparison_rows), trace_panel_sha256=sha)
    path = private_directory(out/edition)
    body = finish(path,body,{'comparison.csv':comparison_rows})
    body['private_output_sha256'] = body.pop('local_sha256')
    verify(body,public)
    if edition == 'B':
        require(all(digest(out/'A'/name) == digest(path/name) for name in ('comparison.csv','audit.json')),
                'Both #739 editions and the signed D recomputation match byte-for-byte')
    return body


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('bridge','model','out'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--edition',choices=('A','B'))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(len(set(map(bool,(args.bridge,args.model,args.out,args.edition)))) == 1
            and (not args.publish or args.edition == 'B'), 'Full private inputs and dual editions for publication')
    if args.edition:
        body = project(args.bridge,args.model,args.out,args.edition)
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC,body)
        if PUBLIC.exists():
            require(read(PUBLIC) == body, 'Unchanged public #748 aggregate')
        print('Private '+args.edition,canonical(body))
    else:
        print('Portable checks',verify(read(PUBLIC)))
