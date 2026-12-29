"""#778. Full one-row opening sets, inherited displacement and information dates."""
import argparse
from datetime import date
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import (dispatch_dated_inputs as archive, dispatch_forecast_inputs as timing,
               dispatch_signal_release as prior)
from .dispatch_renew_release import canonical
from .record import ROOT, VERIFY, fingerprints, months, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_opening_rows_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*archive.FILES,*timing.FILES,*prior.FILES,prior.PUBLIC,
                            REG,Path(__file__).resolve()]))
lag = prior.inputs.lag
box = prior.box.box
DAYS = tuple(lag.DAYS)
PILOT = ('2024-10','2025-05','2026-03')
ZERO = (Fraction(0),Fraction(0))
CLOCKS = ('target_at_prior_quote','target_at_score','opening_at_root','all_at_score')


def signature():
    r = read(REG)
    require((r['id'],r['rule'],r['arm']) == (778,'i1_near','both') and
            tuple(r['pilot']) == PILOT and r['excluded'] == ['2025-04'] and
            tuple(d for d in months(*r['dates']) if d not in r['excluded']) == DAYS ==
            archive.DAYS == timing.DAYS and len(DAYS)==22, 'Fixed signed calendar')
    return canonical(fingerprints(FILES))


def segment(row, target):
    """Intersect the nearest attainable scalar signal with the four unit-box edges."""
    a = box.vector(row)
    cap = sum(map(abs,a))
    require(cap>0,'A nonzero signal row is required for a point or segment')
    level = max(-cap,min(cap,box.real(target)))
    points = set()
    for i in range(2):
        if a[1-i]:
            for side in (-box.ONE,box.ONE):
                other = (level-side*a[i])/a[1-i]
                if abs(other)<=1:
                    points.add((side,other) if i==0 else (other,side))
    require(1<=len(points)<=2 and all(box.dot(a,v)==level for v in points),'Full closed segment')
    return min(points),max(points),level


def nearest(a,b,x):
    direction = box.difference(b,a)
    if a==b:
        return a
    step = box.dot(box.difference(x,a),direction)/box.dot(direction,direction)
    step = max(box.ZERO,min(box.ONE,step))
    return tuple(v+step*d for v,d in zip(a,direction,strict=True))


def physical(u,radius):
    return [float(v*r) for v,r in zip(u,radius,strict=True)]


def single(row, gap, joint, radius):
    a,b,level = segment(row,gap)
    closest = nearest(a,b,joint)
    origin = nearest(a,b,ZERO)
    representative = prior.box.choose(np.array(row,dtype=float),float(gap))
    prior.same(representative,box.floats(origin))
    inside = box.dot(row,joint)==level
    require((closest==joint)==inside,'Exact segment membership')
    lo,hi = zip(*((min(pair),max(pair)) for pair in zip(a,b,strict=True)),strict=True)
    distances = [max(l-z,z-h,box.ZERO) for l,h,z in zip(lo,hi,joint,strict=True)]
    reverse = [l*z<0 and h*z<0 for l,h,z in zip(lo,hi,joint,strict=True)]
    return dict(low=physical(a,radius),high=physical(b,radius),
                representative=physical(representative,radius),
                member=inside, singleton=a==b, exact=level==gap,
                distance=box.euclidean(box.difference(closest,joint)),
                min_component_change=physical(distances,radius),
                move=[d>0 for d in distances],reverse=reverse,flip=[d==2 for d in distances])


def inspect(item):
    radius = box.vector(item['radii'])
    jac = tuple(tuple(r*v for r,v in zip(radius,box.vector(row),strict=True))
                for row in item['slope'])
    gap = box.vector(item['gap'])
    require(box.det(*jac)!=0 and min(radius)>0,'Two original non-collinear signals')
    u = box.closest(jac,gap,2)
    raw = physical(u,radius)
    require(raw==item['response']['nearest']['control'],'Same #571 nearest joint displacement')
    def alternative(target):
        x = box.closest(jac,target,2)
        return dict(control=physical(x,radius),same=x==u,edges=sum(abs(v)==1 for v in x),
                    reverse=[a*b<0 for a,b in zip(x,u,strict=True)])
    return dict(joint=raw,radius=box.floats(radius),edges=sum(abs(v)==1 for v in u),
                plan=single(jac[0],gap[0],u,radius),quote=single(jac[1],gap[1],u,radius),
                plan_zero=alternative((box.ZERO,gap[1])),
                quote_zero=alternative((gap[0],box.ZERO)),no_input=alternative(ZERO))


def _read(study,edition):
    prior.verify(read(prior.PUBLIC))
    _,_,_,_,terms = lag.prepare(Path(study)/'交付与存量_20261226',1,'near',edition)
    require(tuple(terms)==DAYS,'Same ordered 22-month local inputs')
    old = prior.coordinates(terms,DAYS)
    rows = {d:inspect(row) for d,row in terms.items()}
    for k,label in (('plan','plan'),('quote','basis')):
        values = [np.array(terms[d]['slope'])@rows[d][k]['representative'] for d in DAYS]
        prior.same(old['origin']+values,old[label])
    return rows


def proposals(study,edition):
    """Return two physical displacements per key. Quote endpoints use lexicographic order."""
    return {d:dict(joint=r['joint'],radius=r['radius'],quote=r['quote']['representative'],
                   plan=r['plan']['representative'],low=r['quote']['low'],high=r['quote']['high'])
            for d,r in _read(study,edition).items()}


def verify_roots(study,edition,rows):
    original = archive.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',edition,0,1)
    paths = {d:[] for d in DAYS}
    for d,k,j,t,(x,_),seal,_,key in original:
        delta = rows[d]['joint']
        require(k==len(paths[d]) and key['delta']==delta and seal['arm']=='both' and
                seal['rule']=='i1_near' and j==1+int(d=='2026-03'), 'Same 571 input at every D root')
        shock = t.m.eps[2*k+1,:2]*np.array(t.m.p.shock_scales[:2])
        prior.same(x[0][0,:2],shock+delta)
        prior.same(x[0][0,23],delta[0])
        require(np.all(abs(shock)>rows[d]['radius']),'No reversal of realized root shock signs')
        paths[d].append(seal['tree'])
    require(all(len(a)==8 for a in paths.values()),'176 signed D openings')
    return paths


def status(times,deadline):
    if any(t is not None and t>=deadline for t in times):
        return 'late'
    return 'unknown' if None in times else 'early'


def clocks(study):
    records = timing.market.timing.snapshot(study)
    require(timing.market.timing.aggregate(records)==read(timing.CLOCK)['timing'],
            'Same conservative availability evidence')
    result = {}
    for d in DAYS:
        r = records[d]
        prior_day,root,score = r['d0'],r['root_tenth'],r['score']
        announced = r['printed']['target_announcement']
        require(root<=prior_day<announced<score and (root<prior_day)==(d=='2026-03'),
                'Original target and quotation dates')
        safe = r['safe']
        opening = [safe['opening_plan'],safe['opening_stock']]
        plan = [safe['target_announcement']]
        result[d] = dict(target_at_prior_quote=status(plan,prior_day),
                         target_at_score=status(plan,score),opening_at_root=status(opening,root),
                         all_at_score=status(opening+plan,score),prior_after_root=root<prior_day,
                         label_before_month=announced<date.fromisoformat(d+'-01'))
    return result

def summarize(rows,days):
    def count(f):
        return sum(int(f(rows[d])) for d in days)
    def sides(key):
        def flags(label):
            return [count(lambda r:any(r[key][label]))]+[
                count(lambda r:r[key][label][j]) for j in (0,1)]
        return dict(member=count(lambda r:r[key]['member']),point=count(lambda r:r[key]['singleton']),
                    exact=count(lambda r:r[key]['exact']),move=flags('move'),
                    reverse=flags('reverse'),flip=flags('flip'))
    return dict(n=len(days),joint_faces=[count(lambda r:r['edges']==i) for i in (0,1,2)],
                quote=sides('quote'),plan=sides('plan'),
                neither=count(lambda r:not (r['quote']['member'] or r['plan']['member'])),
                both=count(lambda r:r['quote']['member'] and r['plan']['member']),
                unchanged={k:count(lambda r:r[k]['same']) for k in ('plan_zero','quote_zero','no_input')})


def validate_group(r,n):
    counts = r['joint_faces']
    require(r['n']==n and len(counts)==3 and sum(counts)==n and min(counts)>=0 and
            r['quote']['member']+r['plan']['member']+r['neither']-r['both']==n and
            0<=r['both']<=min(r[k]['member'] for k in ('quote','plan')) and
            all(0<=r['unchanged'][k]<=n for k in ('plan_zero','quote_zero','no_input')),
            'Membership and boundary partition')
    for k in ('quote','plan'):
        q = r[k]
        require(0<=q['member']<=n and 0<=q['point']<=n and n-q['point']<=q['exact']<=n and
                0<=q['move'][0]<=n-q['member'],'Membership includes the entire closest segment')
        for key in ('move','reverse','flip'):
            total,first,second = q[key]
            require(0<=min(first,second)<=max(first,second)<=total<=first+second,'Component unions')
        for a,b,c in zip(q['move'],q['reverse'],q['flip'],strict=True):
            require(c<=b<=a,'Endpoint reversal implies sign reversal and motion')


def verify(body):
    require(body['id']==778 and body['source']==signature() and body['roots']==176 and
            len(body['private_sha'])==64 and set(body['private_sha'])<=set('0123456789abcdef'),
            'Stable #778 source and private check')
    validate_group(body['all'],len(DAYS))
    validate_group(body['pilot'],len(PILOT))
    c = body['clock']
    require(c['prior_after_root']==1 and 0<=c['label_before_month']<=len(DAYS) and
            all(len(c[k])==3 and min(c[k])>=0 and sum(c[k])==len(DAYS) for k in CLOCKS) and
            c['all_at_score'][0]<=c['target_at_score'][0] and c['target_at_prior_quote'][0]==0,
            'Strict date classes and delayed root')
    return canonical(body)


def run(study,lab,edition,publish):
    folder = (lab/'rows778').resolve()
    require(folder==lab.resolve()/'rows778' and not folder.is_relative_to(ROOT) and
            (not publish or edition=='B'),'Separate private output and second-edition publication')
    code = signature()
    rows = _read(study,edition)
    timing_rows = clocks(study)
    inputs = verify_roots(study,edition,rows)
    private = dict(rows=rows,timing=timing_rows,inputs=inputs)
    clock = {k:[sum(r[k]==a for r in timing_rows.values()) for a in ('early','late','unknown')]
             for k in CLOCKS}
    for key in ('prior_after_root','label_before_month'):
        clock[key] = sum(r[key] for r in timing_rows.values())
    result = dict(id=778,source=code,private_sha=canonical(private),roots=sum(map(len,inputs.values())),
                  all=summarize(rows,DAYS),pilot=summarize(rows,PILOT),clock=clock)
    seal = verify(result)
    for label,obj in (('details',private),('summary',result)):
        path = folder/f'{label}{edition}.json'
        if edition=='B':
            require(read(folder/f'{label}A.json')==obj,'A/B opening sets and dates match')
        if not path.exists():
            write_json(path,obj)
        require(read(path)==obj,'Stable private record')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if PUBLIC.exists():
        require(read(PUBLIC)==result,'Same published checks')
    print(edition,seal,result,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path)
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--edition',choices=('A','B'))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(bool(args.study)==bool(args.lab)==bool(args.edition) and (not args.publish or args.edition=='B'),
            'Use both private directories or aggregate verification')
    if args.lab:
        run(**vars(args))
    else:
        print('Aggregates only',verify(read(PUBLIC)))
