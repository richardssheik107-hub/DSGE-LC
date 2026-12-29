"""#791. Joint lower bounds on the 56 newly released shipments."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_commit_flex as seq
from .record import ROOT, read, digest, fingerprints, require


prior = seq.mod.prior
old = seq.old
PUBLIC = ROOT/'docs/validation'/seq.REG.name
FILES = [*seq.FILES,Path(__file__).resolve()]
DAYS = old.DAYS
OUTCOMES = ('physical','owner','joint','prior','open')
MODES = ('unrestricted','physical_logs')


def check(cell,before,earlier):
    code = cell['code']
    require(code in OUTCOMES and (code=='physical')==(not before[0]) and
            (code=='prior')==bool(before[3]),'Original exclusions and carry-forward')
    if code in ('prior','physical'):
        require(len(cell)==1,'Never rerun a retained group')
        return 0
    n = 0
    if cell.get('subset'):
        require(earlier and earlier['code']==code and code in ('owner','joint'),
                'Only stricter log rows added')
    if 'holding' in cell:
        require(not before[1],'No repetition of a previously supported owner')
    elif code!='owner' or not cell.get('subset'):
        require(before[1],'Earlier holding decision')
    for name,key in (('holding','owner'),('coupled','joint')):
        if name not in cell:
            continue
        q = cell[name]
        n += 1
        require(max(q[k] for k in prior.CHECKS)<=seq.TOL and (q['lower_bound']>seq.TOL)==(code==key),
                'Phase issue, dual or witness')
    require(('coupled' in cell)==(code=='open' or (code=='joint' and not cell.get('subset'))),
            'Joint feasibility decision')
    if code=='open':
        q = cell['minimum']
        require(max(q['violation'],q['stationarity'],q['gap'])<=seq.TOL
                and abs(q['lower_bound']-cell['value'])<=seq.TOL,'Certified movement')
        n += 2
    return n


def whole(record):
    p = record['actual']
    return bool(p['owner_ok'] and p['buyer_ok'] and p['flow_ok'] and not p['boundary'])


def capture(lab,edition,reference):
    path = lab/'flex791_verified'
    code = seq.signature()
    keys = {}
    peak,minimum,lp,opts = 0.,np.inf,0,0
    results = {}
    for d in DAYS:
        buckets = {}
        ref = np.array(reference[d]['flags'],dtype=bool)
        for lane in range(8):
            p = path/d/f'{edition}{lane}.json'
            file = read(p)
            require(file['id']==791 and file['source']==code and file['date']==d
                    and file['lane']==lane and file['edition']==edition
                    and digest(p.with_suffix('.npz'))==file['proof'],'Matching decision and certificate')
            keys[d+str(lane)] = digest(p)
            count = 0
            for r in file['data']:
                i,s,t = r['address']
                require(i%8==lane and 0<=i<ref.shape[2] and 0<=s<8 and 0<=t<8 and
                        len(r['cases'])==2 and (i,s,t) not in buckets,'One original address')
                buckets[i,s,t] = r
                for b,cell in enumerate(r['cases']):
                    count += check(cell,ref[b,:,i,s,t],r['cases'][0] if b else None)
                    for key in ('holding','coupled','minimum'):
                        if key in cell:
                            q = cell[key]
                            peak = max(peak,q['stationarity'],q['gap'],q['violation'])
                            if key=='minimum':
                                opts += 1
                            else:
                                lp += 1
                                if q['lower_bound']>seq.TOL:
                                    minimum = min(minimum,q['lower_bound'])
            with np.load(p.with_suffix('.npz'),allow_pickle=False) as x:
                loc = x['ends']
                require(len(loc)==count and (np.diff(np.r_[0,loc])>0).all() and
                        (int(loc[-1]) if count else 0)==len(x['values']) and np.isfinite(x['values']).all(),
                        'All witnesses preserved')
        require(len(buckets)==ref.shape[2]*64,'Complete original roster')
        results[d] = [buckets[k] for k in sorted(buckets)]
    return results,keys,dict(peak=peak,least_exclusion=minimum,lp=lp,minimum=opts)


def stats(rows,mode):
    codes = [x[mode]['code'] for x in rows]
    groups = {n:codes.count(n) for n in OUTCOMES}
    owner = np.isin(codes,['joint','prior','open']).reshape(-1,8,8)
    supported = np.isin(codes,['prior','open']).reshape(-1,8,8)
    newly = [p[mode] for p in rows if p[mode]['code']=='open']
    adjustments = np.array([p['lower'] for p in newly])
    lower = None if not newly else float(adjustments.min())
    median = None if not newly else float(np.median(adjustments))
    return dict(counts=groups,owner=prior.counts(owner),supported=prior.counts(supported),
                minimum=lower,median=median,positive=int((adjustments>seq.TOL).sum()),
                inner=sum(p['inner'] for p in newly))


def aggregate(windows,selected):
    result = {}
    for m in MODES:
        z = [windows[d][m] for d in selected]
        counts = {k:sum(a['counts'][k] for a in z) for k in OUTCOMES}
        n = sum(counts.values())
        result[m] = dict(n=n,counts=counts,windows=len(z),positive=sum(a['positive'] for a in z),
                   inner=sum(a['inner'] for a in z),**{
                       name:dict(windows=sum(a[name][2]>0 for a in z),
                                 counts=np.sum([a[name] for a in z],axis=0).tolist(),
                                 share=float(np.mean([a[name][2]/sum(a['counts'].values()) for a in z])))
                       for name in ('owner','supported')})
    return result


def verify(report):
    last = read(prior.PUBLIC)
    prior.verified(last)
    require(report['id']==791 and report['source']==old.canonical(fingerprints(FILES))
            and len(bytes.fromhex(report['archive']))==32 and tuple(report['windows'])==DAYS,
            'Verified public release')
    wins = report['windows']
    rising = read(old.cap.PUBLIC)['accumulation']
    for category,chosen in (('all',DAYS),('rising',rising),('other',[d for d in DAYS if d not in rising])):
        require(report[category]==aggregate(wins,chosen),'Equal-window summary')
    for d in DAYS:
        for m,row in wins[d].items():
            r = last['windows'][d][m]
            counts = row['counts']
            require(counts['prior']==r['joint'][2] and counts['prior']+counts['open']==row['supported'][2]
                    and sum(counts.values())==last['windows'][d]['n']
                    and row['owner'][2]==row['supported'][2]+counts['joint']>=r['owner'][2]
                    and counts['physical']==last['windows'][d]['n']-r['base'][2]
                    and 0<=row['inner']<=counts['open'] and 0<=row['positive']<=counts['open'],
                    'Original projected supports are retained')
    for item in report['solver'].values():
        require(item['peak']<=seq.TOL<item['least_exclusion'] and
                item['minimum']==sum(v['counts']['open'] for v in report['all'].values()),
                'Verified lower-bound audit')
    return [report[k]['unrestricted']['supported'] for k in ('all','rising')]


def run(lab,publish):
    path = lab/'flex791_verified'
    require(not path.is_relative_to(ROOT) and path.resolve()==path,'Local summary')
    link = lab/'commit790'/'manifest.json'
    require(digest(link)==read(prior.PUBLIC)['archive'],'First-bound decisions')
    baseline = read(link)['decisions']
    a,ka,sa = capture(lab,'A',baseline)
    b,kb,sb = capture(lab,'B',baseline)
    joint,windows = {},{}
    for d in DAYS:
        lines = []
        for x,y in zip(a[d],b[d],strict=True):
            seq.confirm(x,y)
            summary = []
            for cf,cg in zip(x['cases'],y['cases'],strict=True):
                item = dict(code=cf['code'])
                if cf['code']=='open':
                    item.update(lower=min(c['minimum']['lower_bound'] for c in (cf,cg)),
                                inner=whole(cf) or whole(cg))
                summary.append(item)
            require(summary[1]['code'] not in ('open','prior') or
                    summary[0]['code'] in ('open','prior'),'Physical log subset')
            lines.append(summary)
        joint[d] = lines
        windows[d] = {m:stats(lines,i) for i,m in enumerate(MODES)}
    archive = path/'manifest.json'
    old.store(archive,dict(inputs_A=ka,inputs_B=kb,decisions=joint))
    rising = read(old.cap.PUBLIC)['accumulation']
    body = dict(id=791,source=old.canonical(fingerprints(FILES)),archive=digest(archive),
                solver=dict(A=sa,B=sb),windows=windows,all=aggregate(windows,DAYS),
                rising=aggregate(windows,rising),other=aggregate(windows,[d for d in DAYS if d not in rising]))
    print(verify(body))
    old.store(path/'combined.json',body)
    if publish:
        old.store(PUBLIC,body)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.lab is None:
        require(not args.publish,'Read-only certification')
        print(verify(read(PUBLIC)))
    else:
        run(**vars(args))
