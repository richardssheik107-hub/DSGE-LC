"""#1009. Retrospective decomposition on existing January-rooted D histories."""
import argparse
from pathlib import Path
import re

import numpy as np

from . import (dispatch_bridge_paths as bridge, dispatch_common_retiming as timing,
               dispatch_hours_common as same, dispatch_round_inputs as printed,
               spring_restart as spring)
from .record import digest, fingerprints, mapped, read, require, rows, write_json

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT/'references/lc_evidence_dispatch_restart_base_20261231.json'
PUBLIC = ROOT/'docs/validation'/REG.name
TEST = ROOT/'tests/test_lc_dispatch_restart_base.py'
PRIOR = list(dict.fromkeys([*bridge.FILES, bridge.PUBLIC, *timing.FILES, timing.PUBLIC,
                            *same.FILES, same.PUBLIC, *printed.FILES, spring.SCHEDULE,
                            Path(spring.__file__).resolve()]))
FILES = [*PRIOR, REG, TEST, Path(__file__).resolve()]
SEAL = timing.prices.SEAL
TREES = ('2025-02', '2026-02', '2026-03')
MODES = ('display', 'center_band', 'display_band', 'compound')
B, EPS = .01, 1.e-10
DAY = np.log(31./28.)


def signature():
    r = read(REG)
    require((r['id'], tuple(r['calendar']), tuple(r['classification']), r['sources'],
             r['model'], r['roots'], r['children'], r['days'], r['band'], r['tolerance']) ==
            (1009, TREES, MODES, [909,956,1003,1004], 'D/both/i1_near', 8, 8, [31,28,31], B, EPS),
            'Frozen months, days, tolerances, tree and aggregation')
    return SEAL({**fingerprints(PRIOR),
                 **{f.relative_to(ROOT).as_posix(): digest(f, True) for f in FILES[len(PRIOR):]}})


def close(*errors):
    require(all(np.max(np.abs(e)) <= EPS for e in errors), 'Same addresses and physical ratios')


def interval(top, base):
    """Natural log ratio and extreme printed levels, with no interpolation."""
    x,u = top
    y,v = base
    require(x>u>=0. and y>v>=0. and np.isfinite([x,y,u,v]).all(), 'Positive print intervals')
    return np.log([x/y, (x-u)/(y+v), (x+u)/(y-v)])


def side(x,low,high):
    # Closed endpoints can differ by a few ulps after logaddexp and ratio conversion.
    noise = 16.*np.finfo(float).eps*max(1.,abs(low),abs(high))
    return np.where(x<low-noise,-1,np.where(x>high+noise,1,0))


def classes(values, box, months):
    x = np.asarray(values)
    c,l,h = box
    require(months in (1,2) and x.ndim==1 and len(x)>0 and np.isfinite(x).all()
            and np.isfinite(box).all() and l<=c<=h, 'Ordered support and dated printed interval')
    bounds = [(l,h),(c-B,c+B),(l-B,h+B),(l-months*B,h+months*B)]
    return {k:side(x,low,high) for k,(low,high) in zip(MODES,bounds,strict=True)}


def counts(flags):
    return {k:np.bincount(v+1,minlength=3).tolist() for k,v in flags.items()}


def report(values, box, months=1, calendar=0.):
    res = dict(n=len(values), counts=counts(classes(values,box,months)))
    if calendar:
        daily = values+calendar
        close((daily-(box[0]+calendar))-(values-box[0]))
        res.update(observed_daily_sign=int((box[1]+calendar>0.))-int((box[2]+calendar<0.)),
                   observed_total_sign=int(box[1]>0.)-int(box[2]<0.),
                   daily_up=int((daily>0.).sum()))
    return res


def branch(feb,mar):
    """Each node reports log Q/Qprev and log H/Qprev in that order."""
    n = len(feb)
    require(n in (8,64) and feb.shape==(n,2) and mar.shape==(8*n,2)
            and all(np.isfinite(v).all() for v in (feb,mar)), 'All ordered D branches')
    q,h = feb.T
    m,p = mar.T
    q3 = m+q.repeat(8)
    # Recover H3/Q1 on all children before keeping the single February decision.
    inherited = (p+q.repeat(8)).reshape(n,8)
    close(np.ptp(h.reshape(-1,8),axis=1),np.ptp(p.reshape(n,8),axis=1),
          np.ptp(inherited,axis=1))
    return q,h,q3,inherited[:,0]


def total_output(q2,q3,jan,feb,mar):
    """The middle print cancels from Q3/Q1. Low and high sums each have a shared witness."""
    require(q2.shape==q3.shape, 'One February parent per March path')
    low = (feb[0]-feb[1])*np.exp(-B)+(mar[0]-mar[1])*np.exp(-2.*B)
    high = (feb[0]+feb[1])*np.exp(B)+(mar[0]+mar[1])*np.exp(2.*B)
    lo,hi = low/(jan[0]+jan[1]),high/(jan[0]-jan[1])
    for sign,bound in ((-1,lo),(1,hi)):
        y,z = feb[0]+sign*feb[1],mar[0]+sign*mar[1]
        r = y/(jan[0]-sign*jan[1])*np.exp(sign*B)
        close(bound-r*(1.+z/y*np.exp(sign*B)))
    s = np.logaddexp(q2,q3)
    flag = classes(s,interval(np.add(feb,mar),jan),1)
    flag['compound'] = side(s,np.log(lo),np.log(hi))
    return flag


def actual_chain(feb,mar,book,include_errors=False):
    jan,f,h,m,p = book
    q2,h2,q3,h3 = branch(feb,mar)
    q = q2.repeat(8)
    oq,oh,om,op = [interval(x,jan) for x in (f,h,m,p)]
    e2,e3 = q-oq[0],q3-om[0]
    plan2,plan3 = h2-oh[0],h3-op[0]
    # Repeat only for the execution identity, never when counting planned output.
    a2,a3 = plan2.repeat(8),plan3.repeat(8)
    u2,u3 = e2-a2,e3-a3
    gap = mar[:,0]-interval(m,f)[0]
    signal = mar[:,1]-interval(p,f)[0]
    close(gap-e3+e2,gap-(a3-a2)-(u3-u2),signal-a3+e2,gap-signal-u3)
    x,y = classes(q2,oq,1),classes(q3,om,2)
    cumulative = total_output(q,q3,jan,f,m)
    wrong = (x['display_band'].repeat(8)>0)&(y['display_band']<0)
    summary = dict(feb_q=report(q2,oq,1,DAY), mar_q=report(q3,om,2),
                mar_h=report(h3,op,2),
                rebound=report(mar[:,0],interval(m,f),1,-DAY),
                plan_signal=report(mar[::8,1],interval(p,f),1,-DAY),
                plan_change=report(h3-h2,interval(p,h),1,-DAY),
                total_output=counts(cumulative),
                total_inside_both_errors=int((wrong&(cumulative['compound']==0)).sum()),
                feb_dominates=int((abs(e2)>abs(e3)).sum()))
    if include_errors:
        total=float((e3-e2).mean())
        plan=float((plan3-plan2).mean())
        execution=float((u3-u2).mean())
        close(total-plan-execution)
        summary['split_signs']=dict(both_negative=bool(max(plan,execution)<0),
                                    plan_above_three_quarters=bool(total<0 and plan<.75*total))
    return summary


def split_scope(feb,mar,jan,feb_old,h_old,feb_new,h_new,march):
    """No old-sample March realization and no expanded-sample January level."""
    q2,_,_,_ = branch(feb,mar)
    return dict(feb_old=report(q2,interval(feb_old,jan),1,DAY),
                plan_old=report(mar[::8,1],interval(h_old,feb_old),1,-DAY),
                plan_expanded=report(mar[::8,1],interval(h_new,feb_new),1,-DAY),
                rebound_scale_only=report(mar[:,0],interval(march,feb_new),1,-DAY))


def observations(study,ed):
    data = printed.levels(study,ed,bridge.s.DAYS)
    plans,_ = printed.signed.sources(study,ed)
    def one(year):
        d,e = year+'-02',year+'-03'
        initial,r0,actual,r1 = data[d][:4]
        close(np.array([actual,r1])-data[e][:2])
        def h(day):
            return float(plans[day]['planned']),float(plans[day]['plan_half'])
        return (initial,r0),(actual,r1),h(d),data[e][2:4],h(e)
    name = 'lc202502'
    root = study/'Agent'/'排产机制复核_20261228'/'sources'
    articles = mapped(rows(spring.SCHEDULE),'id')
    docs = {k:root/(k+'.html') for k in ('lc202501',name,'lc202503','lc202601','lc202602','lc202603')}
    require(all(digest(v)==articles[k]['sha256'] for k,v in docs.items()), 'Exact signed reports')
    text = spring.extract(docs,name)
    def pair(label):
        pattern = label+r'（68厂家，83基地）为(\d+\.\d{2})万吨.{0,60}（63厂家，78基地）为(\d+\.\d{2})w吨'
        pairs = re.findall(pattern,text)
        require(len(pairs)==1, 'Two recorded samples and two decimal places')
        return [(float(x)*10000.,50.) for x in pairs[0]]
    new,old = pair('2月中国碳酸锂产量')
    hnew,hold = pair('3月中国碳酸锂调研排产')
    jan,feb,_,mar,h = one('2025')
    close(np.subtract(new,feb),np.subtract(hnew,h))
    return (jan,old,hold,new,hnew,mar),one('2026')


def archives(lab,ed):
    bank,receipt = bridge.s.load(lab,ed,'D')
    require(receipt==read(bridge.PUBLIC)['panels'], 'Signed #956 continuation file')
    path = lab/'夜间_20261229'/'二三同根'/('details'+ed+'.json')
    require(digest(path)==read(same.PUBLIC)['private'], 'Signed #909 same-root branches')
    cases = read(path)['models']
    def two(d):
        u,v = bank['first'+d],bank['second'+d]
        close(u[:,10].repeat(8)-v[:,12],u[:,11].repeat(8)-v[:,13])
        return u[:,[1,6]],v[:,[1,6]]
    earlier = two('2025-02')
    feb,mar = [(np.array(u)[:,[1,6]],np.array(v)[:,[1,6]]) for u,v in cases]
    alt = two('2026-02')
    close(feb[0]-alt[0],feb[1]-alt[1],mar[1]-bank['first2026-03'][:,[1,6]])
    close(np.subtract([float(op(mar[1][:64,0]-DAY)*100.) for op in (np.min,np.max)],
                      read(timing.g.PUBLIC)['arms']['original']['daily_log']))
    return earlier,feb,mar


def valid_count(value,n):
    return type(value) is int and 0<=value<=n


def check_counts(obj,n):
    require(set(obj)==set(MODES), 'Only registered categories')
    for c in obj.values():
        require(type(c) is list and len(c)==3 and all(valid_count(i,n) for i in c)
                and sum(c)==n,'Every address counted once')
    x,y,z,t = (obj[k][1] for k in MODES)
    require(max(x,y)<=z<=t, 'Nested tolerance envelopes')


def check_report(r,n,daily=True):
    keys = {'n','counts'}
    if daily:
        keys.update(('observed_daily_sign','observed_total_sign','daily_up'))
        require(valid_count(r['daily_up'],n) and all(type(r[k]) is int and abs(r[k])<=1
                for k in ('observed_daily_sign','observed_total_sign')), 'Direction only')
    require(set(r)==keys and valid_count(r['n'],n) and r['n']==n, 'Count-only payload')
    check_counts(r['counts'],n)


def verify(doc):
    same.verify(read(same.PUBLIC))
    bridge.verify(read(bridge.PUBLIC))
    timing.verify(read(timing.PUBLIC))
    require(set(doc)=={'id','source','editions','split','february','march','seal'}
            and doc['id']==1009 and doc['source']==signature() and doc['editions']==2
            and doc['seal']==SEAL({k:v for k,v in doc.items() if k!='seal'}),
            'Code fingerprints and aggregate only')
    require(set(doc['split'])=={'feb_old','plan_old','plan_expanded','rebound_scale_only'},
            'No mixed-sample history')
    for k,r in doc['split'].items():
        check_report(r,512 if k=='rebound_scale_only' else 64)
    old = read(timing.PUBLIC)
    for label,day in zip(('february','march'),same.DAYS,strict=True):
        d = doc[label]
        allowed = {'feb_q','mar_q','mar_h','rebound','plan_signal','plan_change','total_output',
                   'total_inside_both_errors','feb_dominates'}
        if label=='march':
            allowed.add('split_signs')
            z=d['split_signs']
            require(set(z)=={'both_negative','plan_above_three_quarters'} and
                    all(v is True for v in z.values()), 'Direction and broad contribution bin')
        require(set(d)==allowed, 'No unregistered series')
        for k in ('feb_q','mar_q','mar_h','rebound','plan_signal','plan_change'):
            check_report(d[k],512 if k in ('mar_q','rebound') else 64,k not in ('mar_q','mar_h'))
        check_counts(d['total_output'],512)
        count = d['total_output']['compound'][1]
        require(valid_count(d['feb_dominates'],512)
                and valid_count(d['total_inside_both_errors'],min(count,
                    d['mar_q']['counts']['display_band'][0],8*d['feb_q']['counts']['display_band'][2]))
                and count==old['results']['same'][day]['hold_y'], 'Cumulative and joint counts')
    require(doc['march']['feb_q']['counts']['display']==[0,0,64]
            and doc['march']['mar_q']['counts']['compound']==[464,48,0]
            and doc['split']['feb_old']['counts']['display']==[0,0,64]
            and doc['split']['feb_old']['counts']['display_band']==[0,4,60],
            'Independent stocktaking of monthly counts')
    return True


def run(lab):
    # Compare the original records directly, never publish a commitment to a short input vector.
    observations_a,observations_b = (observations(lab.parent.parent,ed) for ed in 'AB')
    require(observations_a==observations_b, 'Same observed levels, precision and dates')
    a,b = (archives(lab,ed) for ed in 'AB')
    require(all(np.array_equal(x,y) for pair,other in zip(a,b,strict=True)
                for x,y in zip(pair,other,strict=True)), 'Same full ordered histories')
    def summarize(obs,panels):
        before,current = obs
        old,left,right = panels
        return dict(split=split_scope(*old,*before),february=actual_chain(*left,current),
                    march=actual_chain(*right,current,True))
    result = summarize(observations_a,a)
    require(result==summarize(observations_b,b), 'Identical A and B summaries')
    body = dict(id=1009,source=signature(),editions=2,**result)
    return dict(body,seal=SEAL(body))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    doc = run(args.lab) if args.lab else read(PUBLIC)
    verify(doc)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'Create one new aggregate only')
        write_json(PUBLIC,doc)
    require(read(PUBLIC)==doc,'Original aggregate unchanged')
    print(doc['id'],doc['seal'])
