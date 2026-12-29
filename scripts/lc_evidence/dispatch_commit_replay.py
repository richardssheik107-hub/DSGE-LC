"""#792. Recheck saved candidates against the opposite archive and both monthly signs."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_commit_inner as job
from .record import ROOT,read,require,digest,fingerprints


old = job.old
trial = job.trial
SPEC = job.SPEC
FILES = [*job.FILES,Path(__file__).resolve()]
PUBLIC = ROOT/'docs/validation'/SPEC.name
T = 1.e-8
MODES = job.comparison.MODES
LABELS = ('excluded','unknown','strict')


def stamp():
    return old.canonical(fingerprints(FILES))


def common(z,c):
    """Keep original E20_2 errors and use the same E20_1 error in Xi and H.

    A sufficient interval test. Independent [-t5,t5] residuals can be
    allocated to E05 at the first layer. At the parent use E20 as well.
    """
    a = T*min(1.,z['spotref'])
    b = T*min(1.,z['pref'])
    l = z['late']
    w = z['prob']*z['M_D']
    h = np.array(c['child'])
    lo = np.maximum(-b,(h-a)/(1.-l))
    hi = np.minimum(b,(h+a)/(1.-l))
    room = a+(1.-l)*b
    return bool(np.all(lo<=hi) and l*(w@lo)-room<=c['parent']<=l*(w@hi)+room)


def market(z,box,x,s,t):
    p1,p2 = z['P1'][s],z['P2'][s,t]
    Q0,I0 = z['Q'],z['stock']
    I1 = z['stock1'][s]+Q0*x[1]
    I2 = z['stock2'][s,t]+Q0*x[2]
    q1 = x[5]
    pred = np.log([[p1/z['P'],q1,I1/I0,z['F1'][s]/p1],
                   [p2/p1,x[6+t]/q1,I2/I1,z['F2'][s,t]/p2]])
    require(np.isfinite(pred).all(),'Positive market levels')
    cls = lambda a:(a>1.e-10).astype(int)-(a< -1.e-10).astype(int)
    sign = cls(pred)==cls(box)
    distance = abs(pred-box)
    hit = sign & (distance<=.01)
    return dict(qs=bool(hit[:,1:3].all()),price=bool(hit[:,[0,3]].all()),
                price_sign=bool(sign[:,[0,3]].all()),joint=bool(hit.all()),
                excess=float(max(0.,np.max(distance[:,1:3])-.01)),
                signs=bool(sign[:,1:3].all()))


def label(reject,raw):
    require(not (reject and any(raw)),'Exclusion conflicts with witness')
    return ('excluded' if reject else 'strict' if any(raw) else 'unknown')


def compare(trials):
    # All returned points can be checked for both systems; failing one
    # initialization must not erase another valid constructive witness.
    out = {}
    for name in job.TRACK:
        blocked = [a[name]['status']=='outer_reject' for a in trials]
        require(blocked[0]==blocked[1] and (not blocked[0] or name=='continued'),
                'Agreement on linear exclusion')
        mask = [any(v.get(name,False) for v in a.values()) for a in trials]
        score = label(blocked[0],mask)
        strict = [v for a in trials for v in a.values() if v.get(name,False)]
        out[name] = dict(label=score,A=mask[0],B=mask[1],
            growth=any(v['market']['qs'] for v in strict),
            direction=any(v['market']['price_sign'] for v in strict),
            price=any(v['market']['price'] for v in strict),
            joint=any(v['market']['joint'] for v in strict))
    require(out['continued']['label']!='strict' or out['primary']['label']=='strict',
            'Nested witness')
    return out


def inspect(problem,results,proofs,row,truth):
    z,b,c,replay = problem
    _,_,s,t,band,_ = row
    decisions = {}
    for track,item in results.items():
        key = job.draw_key(row)+'_'+track
        status = item['status']
        require(status in ('strict','unknown','outer_reject','numeric'),'Status')
        a = dict(status=status)
        if status=='outer_reject':
            r = item['screen']
            require(r['lower_bound']>job.seq.TOL>=max(r[k] for k in job.comparison.prior.CHECKS),
                    'Phase certificate')
        elif status!='numeric':
            x = proofs[key+'_x']
            q = replay(x,bool(band))
            require(q==item['checks'] and (status=='strict')==q[track],
                    'Opposite archive, same original values and equations')
            good = q['continued'] and common(z,q)
            a.update(primary=q['primary'],continued=good,isolated=q['continued'] and not good,
                     min_flex=q['min_flex'],order=abs(q['parent']),hold=q['stock'],peak=q['next'],
                     diff=q['difference'],n=len(item['trace']['moves']),
                     market=market(z,truth,x,s,t) if q['primary'] else None)
        decisions[track] = a
    return decisions


def lane(lab,k):
    path = lab/job.FOLDER
    require(not path.is_relative_to(ROOT) and path.resolve()==path,'Private path')
    roster = job.roster(lab)
    code = job.signature()
    key = stamp()
    sources = {ed:job.seq.inputs(lab,ed) for ed in 'AB'}
    files,records = {},{}
    for pilot in (True,False):
        group = job.addresses(roster,pilot,k)
        saved = {}
        for e in 'AB':
            p = job.path_for(lab,pilot,e,k)
            saved[e] = job.load(lab,pilot,e,k,group,code)['results']
            files[p.parent.name+e] = digest(p)
        def opened(e):
            return np.load(job.path_for(lab,pilot,e,k).with_suffix('.npz'),allow_pickle=False)
        with opened('A') as left,opened('B') as right:
            for row in group:
                d,i,s,t,band,_ = row
                name = job.draw_key(row)
                checks = []
                for source,opposite,points in [('A','B',left),('B','A',right)]:
                    entry = sources[opposite][d]
                    a = trial.problem(entry,i,s,t)
                    checks.append(inspect(a,saved[source][name],points,row,entry[0][4]))
                records[name] = dict(allocations=checks,comparison=compare(checks),
                    low=a[2]['low'],address=list(row))
    old.store(path/f'paired{k}.json',dict(id=792,source=key,files=files,records=records))
    print('verified',k,len(records),flush=True)


def counts(entries,name):
    items = [r['comparison'][name] for r in entries]
    flat = [w for r in entries for a in r['allocations'] for w in a.values()]
    proofs = [w for w in flat if w.get(name)]
    return dict(n=len(entries),**{k:sum(a['label']==k for a in items) for k in LABELS},
          **{k:sum(a[k] for a in items) for k in ('A','B','growth','direction','price','joint')},
          both=sum(a['A'] and a['B'] for a in items),
          numeric=sum(w['status']=='numeric' for w in flat),
          separate_only=sum(w.get('isolated',False) for w in flat),
          peak_hold=max((w['hold'] for w in proofs),default=None),
          peak_order=max((w['order'] for w in proofs),default=None),
          peak_next=max((w['peak'] for w in proofs),default=None) if name=='continued' else None,
          floor=min((w['min_flex'] for w in proofs),default=None))


def tables(records):
    return {mode:{n:counts([a for a in records if a['address'][4]==i],n)
                  for n in job.TRACK} for i,mode in enumerate(MODES)}


def verify(body):
    p = read(job.comparison.PUBLIC)
    job.comparison.verify(p)
    days = read(old.cap.PUBLIC)['accumulation']
    require(tuple(body['windows'])==tuple(days) and body['id']==792 and body['source']==stamp()
            and body['stock_floor']>T and len(bytes.fromhex(body['archive']))==32
            and body['discrepancy']<=job.seq.TOL,'Direct replay, source and inventory bounds')
    for mode in MODES:
        for key in job.TRACK:
            total = body['all'][mode][key]
            require(total['n']==p['rising'][mode]['counts']['open'],'Roster')
            by = [r[mode][key] for r in body['windows'].values()]
            for a in [*by,total,body['pilot'][mode][key]]:
                require(a['n']==sum(a[k] for k in LABELS)
                    and a['strict']==a['A']+a['B']-a['both'] and a['both']<=min(a['A'],a['B'])
                    and 0<=a['joint']<=a['price']<=a['direction']<=a['strict']
                    and a['joint']<=a['growth']<=a['strict']
                    and (key=='continued' or a['excluded']==0)
                    and (not a['strict'] or (a['floor']>T and a['peak_hold']<=T)),
                    'Same witnesses and counts')
            for name in total:
                if not name.startswith('peak_') and name!='floor':
                    require(total[name]==sum(r[name] for r in by),'Window sum')
        for d,data in body['windows'].items():
            r = data[mode]
            require(r['primary']['n']==r['continued']['n']==p['windows'][d][mode]['counts']['open']
                    and r['continued']['strict']<=r['primary']['strict'],'Original census')
    return [{k:r['continued'][k] for k in ('n','strict','excluded','unknown','joint')}
            for r in body['all'].values()]


def combine(lab,publish):
    group = job.roster(lab)
    key = stamp()
    records,hashes = {},{}
    path = lab/job.FOLDER
    require(path.resolve()==path and not path.is_relative_to(ROOT),'Local verified archives')
    for k in range(8):
        file = path/f'paired{k}.json'
        p = read(file)
        hashes[str(k)] = digest(file)
        require(p['id']==792 and p['source']==key,'Matching independent replay')
        for pilot in (True,False):
            for e in 'AB':
                raw = job.path_for(lab,pilot,e,k)
                require(p['files'][raw.parent.name+e]==digest(raw)
                        and read(raw)['sha']==digest(raw.with_suffix('.npz')),'Archive unchanged')
        for n,a in p['records'].items():
            require(n not in records and n==job.draw_key(a['address']) and a['address'][1]%8==k,
                    'Address not duplicated')
            records[n] = a
    require({k:v['address'] for k,v in records.items()}=={job.draw_key(r):list(r) for r in group},
            'Original pilot and full roster')
    archive = path/'witnesses.json'
    old.store(archive,dict(hashes=hashes,source=key,records=records))
    entries = list(records.values())
    days = read(old.cap.PUBLIC)['accumulation']
    err = max(v['diff'] for a in entries for ed in a['allocations'] for v in ed.values() if 'diff' in v)
    out = dict(id=792,source=key,archive=digest(archive),stock_floor=min(a['low'] for a in entries),
               discrepancy=err,all=tables(entries),pilot=tables([a for a in entries if a['address'][5]]),
               windows={d:tables([a for a in entries if a['address'][0]==d]) for d in days})
    print(verify(out))
    old.store(path/'combined.json',out)
    if publish:
        old.store(PUBLIC,out)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--lane',type=int,choices=range(8))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.lab is None:
        require(not args.publish and args.lane is None,'Portable check')
        print(verify(read(PUBLIC)))
    elif args.lane is not None:
        require(not args.publish,'No partial publication')
        lane(args.lab,args.lane)
    else:
        combine(args.lab,args.publish)
