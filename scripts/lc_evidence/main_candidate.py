"""Explicit research reference, no promotion to the estimation model.

Check source, rule and history digests before any decision. At identical
holdout indices, re-evaluate decisions, transitions and both levels of
the successor tree. Never splice policies across time or designs.
"""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import (feed_transfer_read as ft, line_recourse as lr, quote_use as qu,
               route_association as ra, route_calendar_split as cal, stock_branch as sb)
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

pc = ra.pc
fw, tr, fa = pc.wr.fw, ft.tr, pc.wr.wr.audit
OUT = VERIFY/'lc_evidence_main_candidate_20261223.json'
FILES = list(dict.fromkeys([*ft.FILES,ft.OUT,*lr.FILES,lr.OUT,*qu.FILES,qu.OUT,
                           *ra.FILES,ra.OUT,*cal.FILES,cal.OUT,*sb.FILES,sb.OUT,Path(__file__).resolve()]))
ROLES = dict(reference='same_all_peak_4_joint_buffer', alternative='214_buffer_peak_4_joint_buffer')
FIELDS = ['q','inv','earmarked','client','physical','planned','toll','c','spot','forward',
          'q_mica','q_sc','q_salt','active','capacity']
PLAN = dict(roles=ROLES, diagnostic=[k for k in pc.RULES if k not in ROLES.values()],
            paths=[0,5,10,15], dates=[0,34,53,64,68], fields=FIELDS, sample='holdout',
            limits=ft.fo.fd.PLAN['limits'], endpoints=['expiry_spot','prior_end'],
            scope='Choose one working reference for aggregate price and quantity experiments. '
                  'Do not adopt it for structural estimation. Maintain the separate cost comparison. '
                  'This is a replay, not a new independent validation cohort.')


def summary():
    """Apply a transparent hierarchy. The opportunity cost of the choice stays visible."""
    ft.validate(read(ft.OUT))
    ft.fo.validate(read(ft.fo.OUT))
    inputs = fw.inputs()
    pa = pc.validate(read(pc.OUT))
    route = ra.validate(read(ra.OUT))
    stock = sb.validate(read(sb.OUT))
    quote = read(qu.OUT)
    qu.validate(quote)
    lr.validate(read(lr.OUT))
    cases = {}
    for k,(ref,prev) in inputs.items():
        require(ref['policy']==prev['policy'] and ref['frozen']==prev['correction'],'Same rule')
        volume = {w:route['cases'][k][w][1][2] for w in ra.qa.PERIODS}
        cases[k] = dict(policy=ref['policy'],correction=ref['frozen'],archive=ref['archive'],
                        random=prev['iid'],stress={tag:prev['groups'][tag]['batch']['passed']
                                                   for tag in ('constant','turn')},
                        largest_projected=volume)
    # Use a nested contrast: carry vs direct first. Conditional on carry compare
    # common vs separate costs on contemporaneous price/volume, not a pooled score.
    def support(pair,coordinate,side):
        return [pa['pairs'][pair][w]['physical']['monthly'][side][coordinate] for w in ra.qa.PERIODS]
    counts = dict(carry_common=support('0_1',3,'b'),carry_separate=support('2_3',3,'b'),
                  pq_common=support('1_3',0,'a'),route_separate=support('1_3',10,'b'))
    require(list(inputs)==[PLAN['diagnostic'][0],ROLES['reference'],PLAN['diagnostic'][1],
                          ROLES['alternative']] and all(c['random'] for c in cases.values()),'Roles')
    require(min(min(x) for x in counts.values())>pc.N//2,'Reconsider comparison priorities')
    raw = stock['results']['all']['0']
    prices = quote['price']['all/expiry_spot/level/close10']
    hedge = quote['hedge']['all/close10/prior_end']['score']
    return dict(cases=cases, paired_wins=counts,
                projected={k:obs[1] for k,obs in route['market'].items()},
                stock=dict(sample_max=stock['panel_peak'],active_conflicts=raw['calendar_forced'],
                           survey_required=raw['by_route']['any_min']['value']),
                prices=dict(contracts=prices['n'],forecast_difference=prices['improvement'],
                            budget_difference=hedge['improvement']))


def dates():
    src = read(pc.qa.OUT)
    check_hashes(src,pc.qa.FILES)
    split = cal.validate(read(cal.OUT))
    result = {}
    for w in ra.qa.PERIODS:
        g = np.array(src['sessions'][w]['monthly'])
        observed = np.column_stack([g[:,i+7]/np.sqrt(g[:,a]*g[:,b])
                                    for i,(a,b) in enumerate(pc.PAIRS) if i in (0,3,6)])
        np.testing.assert_allclose(observed[:,2],[split['slots'][str(k)][
            'short' if w=='short' else 'long']['total'] for k in range(1,11)],atol=1.e-10,rtol=0.)
        result[w] = observed
    return result


def calendar(root):
    """Keep the common synthetic tapes fixed while varying only the measured price date."""
    tapes = {}
    observed = dates()
    for key,pair in fw.inputs().items():
        info,z = pc.wr.repack(root/'双窗实物B'/key,key,pair[0])
        require(info['valid'] and info['rows']==read(pc.wr.OUT)['cases'][key]['rows'],'Archives')
        tapes[key] = {w:pc.profiles(z,w,'physical')[0][:,[0,3,6]] for w in observed}
    report = {}
    for w,obs in observed.items():
        a,b,c,d = [tapes[key][w] for key in pc.RULES]
        def wins(left,right):
            delta = abs(left[:,None,:]-obs)-abs(right[:,None,:]-obs)
            return (delta < -pc.PLAN['tolerance']).sum(0).T.tolist()
        def joint(left,right):
            delta = abs(left[:,None,:]-obs)-abs(right[:,None,:]-obs)
            return (delta[:,:,[0,2]] < -pc.PLAN['tolerance']).all(2).sum(0).tolist()
        report[w] = dict(bounds=np.column_stack([obs.min(0),obs.max(0)]).tolist(),
                         common_vs_separate=wins(b,d),common_carry=wins(b,a),
                         separate_carry=wins(d,c),better_pq_and_pr=joint(b,d),
                         worse_pq_and_pr=joint(d,b))
    return report


def check_calendar(record):
    v = record['calendar']
    wins = record['summary']['paired_wins']
    for i,(w,obs) in enumerate(dates().items()):
        rec = v[w]
        np.testing.assert_allclose(rec['bounds'],np.column_stack([obs.min(0),obs.max(0)]),
                                   atol=1.e-12,rtol=0.)
        for k,j,field in [('common_carry',1,'carry_common'),('separate_carry',1,'carry_separate'),
                          ('common_vs_separate',0,'pq_common')]:
            a = np.asarray(rec[k])
            require(a.shape==(3,10) and a.min()>=0 and a.max()<=pc.N and
                    a[j,-1]==wins[field][i],'Day-ten and range')
        both = np.asarray(rec['better_pq_and_pr'])
        neither = np.asarray(rec['worse_pq_and_pr'])
        comp = np.asarray(rec['common_vs_separate'])[[0,2]]
        require(both.shape==neither.shape==(10,) and np.all((both>=0)&(neither>=0))
                and np.all(both<=comp) and np.all(neither<=pc.N-comp)
                and np.all(both>=comp.sum(0)-pc.N),'Paired signs')


def frozen(root,k):
    ref = fw.inputs()[k][0]
    with tr.settings() if k in tr.KEYS else nullcontext():
        m, f, info = tr.pr.load_rule(k, root/'原料投影政策', root/'原料随机')
    require(info['policy']==ref['policy'] and info['correction']==ref['frozen'] and
            m.storage and len(m.prob)==16 and (np.array(m.prob)==1/16).all(),'Identical rule and law')
    folder = root/'原料投影冻结'/k
    require(digest(folder/'audit.json')==ref['archive'],'Frozen archive')
    table = rows(folder/'rows.csv',ref['local']['rows.csv'])
    stream = {(int(r['path']),int(r['t'])):r for r in table if r['tag']==PLAN['sample']}
    indices = [(i,t) for i in PLAN['paths'] for t in PLAN['dates']]
    r = [stream[i] for i in indices]
    nxt = [stream[i,t+1] for i,t in indices]
    require(all(u['valid']=='True' for u in r+nxt),'Original status')
    state = np.array([json.loads(u['state']) for u in r])
    today = f(state)
    data = np.array([[float(u[col]) for col in FIELDS] for u in r])
    current = np.column_stack([today[col] for col in FIELDS])
    future = m.successors(state,today)[np.arange(len(r)),[int(u['sign']) for u in nxt]]
    target = np.array([json.loads(u['state']) for u in nxt])
    diff = np.maximum(abs(current-data).max(1),abs(future-target).max(1))
    require(np.max(diff)<1.e-11,'Stored decision or transition changed')
    result = []
    for j,audit in enumerate(fa.audit(m,state,f)):
        item = []
        order = fa.two_step(m,state[j],f,item)
        tree = item[0]
        link = abs(audit['forecast']-float(r[j]['forecast']))
        peak = max(audit['peak'],tree['allocation_error'],tree['ore_peak'],float(abs(order[0])))
        settlement = max(abs(audit['settlement']),tree['settlement'])
        slack = min(audit['floor'],tree['minimum_slack'])
        a,b = PLAN['limits']
        result.append(dict(key=k,path=indices[j][0],t=indices[j][1],delta=float(diff[j]),forecast=link,
                           peak=peak,settlement=settlement,slack=slack,
                           passed=bool(peak<=a and slack>0 and settlement<=b and link<1.e-11)))
    require(len(result)==len(indices),'All probes')
    return result


def group(rows_):
    def top(label):
        return max(i[label] for i in rows_)
    return dict(probes=len(rows_),passed=sum(int(i['passed']) for i in rows_),
                peak=top('peak'),settlement=top('settlement'),lowest=min(i['slack'] for i in rows_),
                state_and_decisions=top('delta'),forecast=top('forecast'))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['summary']==summary() and not v['estimation_ready'],'Locked selection')
    check_calendar(v)
    report = v['summary']
    for rec in report['cases'].values():
        require(max(rec['stress'].values())<1536 and all(
            x<report['projected'][w] for w,x in rec['largest_projected'].items()),'Missing comparison')
    require(report['stock']['active_conflicts']>0 and
            report['stock']['survey_required']>report['stock']['sample_max'],'Inventory warning')
    require(list(v['replay'])==list(ROLES),'Both roles')
    for g in v['replay'].values():
        require(g['probes']==len(PLAN['paths'])*len(PLAN['dates']) and
                0<=g['passed']<=g['probes'] and
                (g['passed']==g['probes'])==(g['peak']<=PLAN['limits'][0] and
                 g['settlement']<=PLAN['limits'][1] and g['lowest']>0 and
                 max(g['state_and_decisions'],g['forecast'])<1.e-11),'Full accounting')
    return v


def run(root,out):
    private_directory(out)
    record = dict(plan=PLAN,sha256_lf=fingerprints(FILES),summary=summary(),estimation_ready=False,
                  calendar=calendar(root),replay={})
    saved = []
    for role,k in ROLES.items():
        evidence = frozen(root,k)
        saved.extend(evidence)
        record['replay'][role] = group(evidence)
        print(role,record['replay'][role],flush=True)
    return finish(out,validate(record),{'replay.csv':saved})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    cfg = cli.parse_args()
    v = run(cfg.root,cfg.out)
    if cfg.publish:
        write_json(OUT,v)
