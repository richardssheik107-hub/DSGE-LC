"""#930. Conditional receipt-clock bounds on unchanged D deliveries, no solver calls."""
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import dispatch_hours_demand as use, dispatch_hours_pickup as chain
from .record import ROOT, VERIFY, digest, fingerprints, months, read, require

REG = ROOT/'references/lc_evidence_dispatch_clock_coverage_20261230.json'
PUBLIC = VERIFY/REG.name
basis = chain.span.basis
rings = chain.span.rings
FILES = list(dict.fromkeys([*chain.FILES, chain.PUBLIC, *use.FILES, use.PUBLIC, rings.PUBLIC[0],
                            REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_clock_coverage.py']))
MODES = ('free','parent','zero','steady')
SOURCES = ('two','five')
GATES = ('full','second','end','use')
WIDTH = (.5,2.)
A = .99
EPS = 1.e-10


def signature():
    plan = read(REG)
    require(plan['id']==930 and plan['radii']==list(WIDTH) and plan['entries']==list(MODES)
            and plan['sources']==list(SOURCES) and plan['retention']==A and plan['box']==[0,1]
            and (plan['windows'],plan['paths'],plan['early'])==(20,13824,7),'Frozen supplementary design')
    chain.verify(read(chain.PUBLIC))
    use.verify(read(use.PUBLIC))
    return basis.canonical(fingerprints(FILES))


def prior(lab):
    home = lab/'结构续验_20261230'/'领料时钟'/'物量'
    require(lab.is_absolute() and home.resolve()==home and not home.is_relative_to(ROOT),
            'Read the original private screen only')
    signed = read(REG)['private']
    receipt = home/'SHA256SUMS'
    require(digest(receipt)==signed['receipt'],'Pre-existing private record')
    for row in receipt.read_text(encoding='utf8').splitlines():
        sha,name = row.split('  ',1)
        file = home/name
        require(file.resolve().parent==home and digest(file)==sha,'Unaltered historical file')
    require(digest(home/'预先登记.md')==signed['plan'] and
            all(digest(home/f'intervals{e}.npz')==signed['intervals'] and
                digest(home/f'summary{e}.json')==signed['summary'] for e in 'AB'),
            'Two original screens and registered design')
    return home


def stocks(lab, files, ed):
    from pypdf import PdfReader
    plan = use.plan()['reports']
    editions = {}
    for code,n in zip(('20250426','20250920','20260223','F309','F302'),(12,12,12,16,16),strict=True):
        stamp,start,end,pred = plan[code]
        with files[code].open('rb') as stream:
            report = PdfReader(stream)
            require(stamp.replace('-','/') in report.pages[0].extract_text(),'Dated domestic balance sheet')
            page = report.pages[4].extract_text()
        header = [s for s in page.splitlines() if '单位' in s and '月' in s]
        require(len(header)==1 and '国内碳酸锂供需平衡表' in ''.join(page.split()),'Single table')
        head = header[0]
        if code=='20250426':
            head = ''.join(head.split())
            require(head.startswith('单位4月') and '2025.1' in head,'First partial year and rollover')
            head = head.replace('单位','单位2024年').replace('2025.1','2025年1月')
        dates = chain.table.calendar(head,start,end,pred)
        row = use.prior.table_row(page,'正极库存',n)
        # Never extend the stock row with the materials or demand horizon.
        size = min(n,len(dates))
        editions[code] = dict(zip(dates[:size],row[:size],strict=True))
    registered = chain.table.records(lab.parent.parent,read(chain.table.REG))
    for code,t in zip(('20250920','20260223','F309'),registered,strict=True):
        require(editions[code]=={k:v['C'] for k,v in t.items()},'Earlier cathode-stock extractions')
    require(editions['F302']==editions['F309'] and max(editions['F302'])=='2026-04',
            'Last inventory cell precedes the May materials cell')
    file = lab/'行业检验_20261229'/f'history{ed}.json'
    require(digest(file)==read(rings.PUBLIC[0])['private'],'Signed printed history')
    series = read(file)['series']
    history = series['early_aug2023']
    require(all(x==series['late_aug2023'][k] for k,x in history.items() if k>='2024-07'),
            'No version conflict on these dates')
    return history,editions


def coverage(history, tables, dates, early):
    priority = ('20250920','20250426') if early else ('F302','F309','20260223','20250920')
    out = {('none','use'):('none',[])}
    for gate,n in zip(GATES[:3],(3,2,1),strict=True):
        days = dates[-n:]
        shared = set.intersection(*[{p['sha256'] for p in history[k]['prints']} for k in days])
        if shared:
            out['two',gate] = (min(shared),[history[k]['downstream_t'] for k in days])
        for code in priority:
            if all(k in tables[code] for k in days):
                out['five',gate] = (code,[tables[code][k] for k in days])
                break
    return out


def physical(z):
    x = chain.paths(z)
    ref = np.repeat(z['flex_star']/z['Q'],64)
    require((ref>0).all() and np.all(z['flex_star']==z['flex_star'][0]),'Constant native f star')
    return np.column_stack([x['picked'][:,1:],x['flex'][:,1:],x['flex'][:,0],ref])


def prepare(p, u, stock, gate, mode, e):
    require(gate in GATES and mode in MODES and (mode=='free' or gate in ('use','full'))
            and e in WIDTH and len(stock)==(3,2,1,0)[GATES.index(gate)] and len(u)==2
            and p.ndim==2 and p.shape[1]==6 and len(p) and np.isfinite(p).all() and p.min()>0
            and all(np.isfinite(v) and v>e for v in [*stock,*u]),'Positive dated inputs in tonnes')
    l1,l2,f1,f2,f0,star = p.T
    j = dict(free=None,parent=f0,zero=np.zeros(len(p)),steady=star)[mode]
    return l1,l2,f1,f2,j


def project(p, u, stock, gate, mode, e):
    """r = printed U2 / lambda. Eliminate independent J0, then r, without gridding h."""
    l1,l2,f1,f2,j = prepare(p,u,stock,gate,mode,e)
    v = u[1]
    def bound(x,y,den):
        return x*v/den,y*v/den
    lo = [bound(l2+f2,A*f1-f2,v+e)]
    hi = [bound(l2+f2,A*f1-f2,v-e)]
    if gate in ('full','use'):
        slope = -f1 if j is None else A*j-f1
        lo.append(bound(l1+f1,slope,u[0]+e))
        lower = u[0]-e
        if j is None:
            lower = lower-A*(stock[0]+e) if gate=='full' else 0.
        if lower>0:
            hi.append(bound(l1+f1,slope,lower))
    if gate=='full' and j is not None:
        lo.append(bound(0,j,stock[0]+e))
    if gate in ('full','second'):
        lo.append(bound(0,f1,stock[-2]+e))
    if gate!='use':
        lo.append(bound(0,f2,stock[-1]+e))
    a,b = np.zeros(len(p)),np.ones(len(p))
    for x,y in hi:
        for z,w in lo:
            # (w-y)*h <= x-z
            m,c = w-y,x-z
            root = c/np.where(m==0.,1.,m)
            a = np.where(m<0,np.maximum(a,root),a)
            b = np.where(m>0,np.minimum(b,root),b)
            b = np.where((m==0.) & (c<0.),-1.,b)
    return np.where((a<=b)[:,None],np.column_stack([a,b]),np.nan)


def corners(p, u, stock, gate, mode, e):
    """Independent projection in a=lambda/U2 and b=lambda*h/U2, in the original quantity budget."""
    l1,l2,f1,f2,j = prepare(p,u,stock,gate,mode,e)
    ref = u[1]
    z = np.zeros(len(p))
    rows = []
    def add(x,y,c):
        rows.append(np.column_stack([z+x,z+y,z+c]))
    add(0,1,0)
    add(1,-1,0)
    add(l2+f2,A*f1-f2,-(u[1]-e)/ref)
    add(-l2-f2,f2-A*f1,(u[1]+e)/ref)
    if gate in ('full','use'):
        if j is None:
            add(-l1-f1,f1,(u[0]+e)/ref)
            if gate=='full':
                add(l1+f1,-f1,(A*(stock[0]+e)-u[0]+e)/ref)
        else:
            add(-l1-f1,f1-A*j,(u[0]+e)/ref)
            add(l1+f1,A*j-f1,(-u[0]+e)/ref)
            if gate=='full':
                add(0,-j,(stock[0]+e)/ref)
    if gate in ('full','second'):
        add(0,-f1,(stock[-2]+e)/ref)
    if gate!='use':
        add(0,-f2,(stock[-1]+e)/ref)
    rows = np.stack(rows,1)
    i,k = np.triu_indices(rows.shape[1],1)
    out = []
    for start in range(0,len(p),256):
        r = rows[start:start+256]
        pts = np.cross(r[:,i],r[:,k])
        nz = abs(pts[:,:,2])>1.e-15
        pts /= np.where(nz,pts[:,:,2],1.)[:,:,None]
        ok = nz & (pts[:,:,0]>0) & (np.einsum('bik,bjk->bij',pts,r)>=-1.e-11).all(2)
        h = pts[:,:,1]/np.where(ok,pts[:,:,0],1.)
        x = np.stack([np.where(ok,h,np.inf).min(1),np.where(ok,h,-np.inf).max(1)],1)
        out.append(np.where(ok.any(1)[:,None],x,np.nan))
    return np.concatenate(out)


def union(pairs):
    """Closed intervals, including singletons. Do not bridge any positive gap."""
    result = []
    for a,b in sorted((float(a),float(b)) for a,b in pairs if np.isfinite(a)):
        require(0<=a<=b<=1,'Share interval')
        if result and result[-1][1]>=a:
            result[-1][1] = max(b,result[-1][1])
        else:
            result.append([a,b])
    return result


def intersect(groups):
    if not groups:
        return None
    ans = [[0.,1.]]
    for g in groups:
        ans = union((max(x,a),min(y,b)) for x,y in ans for a,b in g if max(x,a)<=min(y,b))
    return ans


def sweep(groups):
    """Handle simultaneous arrivals before departures. Duplicate addresses in a
    window contribute at most one vote. Sweep original, unmerged address sets.
    """
    if not groups:
        return None
    events = []
    for i,g in enumerate(groups):
        for a,b in g:
            if np.isfinite(a):
                events.extend([(float(a),0,i),(float(b),1,i)])
    result,active = [],[0]*len(groups)
    n = 0
    for x,close,i in sorted(events):
        if close:
            active[i] -= 1
            if not active[i]:
                if n==len(groups):
                    result[-1].append(x)
                n -= 1
        else:
            if not active[i]:
                n += 1
                if n==len(groups):
                    result.append([x])
            active[i] += 1
    require(n==0 and not any(active),'All endpoints accounted for')
    return result


def entry_floor(p,u,stock,h):
    """Necessary minimum initial pending goods, imposing both future ceilings."""
    l1,l2,f1,f2 = p[:,:4].T
    a,b = l1+(1.-h)*f1,l2+(1.-h)*f2+A*h*f1
    c = np.asarray(stock)+.5
    cap = np.minimum((u[0]+.5)/a,(u[1]+.5)/b)
    if h>0:
        cap = np.minimum(cap,np.minimum(c[1]/(h*f1),c[2]/(h*f2)))
    j = np.maximum(0.,(u[0]-.5-cap*a)/A)
    ok = (cap*b>=u[1]-.5-1.e-6) & (j<=c[0]+1.e-6)
    require(ok.any(),'Previously signed share survives')
    i = int(np.argmin(np.where(ok,j,np.inf)))
    return dict(count=int(ok.sum()),minimum=float(j[i]/c[0]),row=i)


def aggregate(rows):
    batches = [union(v) for v in rows]
    joint = intersect(batches)
    require(joint==sweep(rows),'Gaps, contacts, and common-share intersection')
    return dict(n=len(rows),empty=sum(not g for g in batches),split=sum(len(g)>1 for g in batches),
                segments=len(joint or []),common=joint)


def roster(raw,flags):
    out = {}
    for key,dates in raw.items():
        source,gate,mode,e = key.split('/')
        for t in ('strict','raw'):
            keep = [k for k in dates if t=='raw' or all(flags[k][-(1 if gate in ('second','end') else 2):])]
            for group in ('early','late','all'):
                days = [k for k in keep if group=='all' or (k in chain.book.DAYS[:7])==(group=='early')]
                out[key+'/'+t+'/'+group] = aggregate([dates[k] for k in days])
    return out


def checked(p, amounts, stock, gate, mode, e):
    bounds = project(p,amounts,stock,gate,mode,e)
    dual = corners(p,amounts,stock,gate,mode,e)
    np.testing.assert_allclose(bounds,dual,rtol=0,atol=EPS,equal_nan=True)
    return bounds


def evaluate(lab,home,ed):
    _,files = use.sealed(lab,use.plan())
    _,records,good,timing = use.clocks(files,ed)
    require(timing==read(use.PUBLIC)['aggregate']['timing'],'Original timing')
    history,editions = stocks(lab,files,ed)
    cal = chain.book.pairs.CALENDAR
    arrays,raw,flags,rows,floors = {},{},{},{},{s:[] for s in SOURCES}
    n = 0
    with np.load(home/f'intervals{ed}.npz',allow_pickle=False) as old:
        for day,z in chain.book.load(lab,ed):
            i = cal.index(day)
            prev = (date.fromisoformat(day+'-01')-timedelta(days=1)).isoformat()[:7]
            dates = months(prev,cal[i+1])
            require(len(dates)==3 and dates[1]==day,'Single continuous history')
            u = [int(records[d]['value']) for d in dates[1:]]
            flags[day] = [d in good for d in dates[1:]]
            p = physical(z)
            np.testing.assert_array_equal(p[:,:4],old[day])
            arrays[day] = p
            n += len(p)
            row = dict(use=u,strict=flags[day],dates=dates,stocks={},entry={},sets={})
            rows[day] = row
            for (s,gate),(issue,stock) in coverage(history,editions,dates,i<8).items():
                row['stocks'][s+'/'+gate] = [issue,stock]
                if gate=='full' and all(flags[day]):
                    floor = entry_floor(p,u,stock,.5)
                    row['entry'][s] = floor
                    floors[s].append(floor['minimum'])
                for e in WIDTH:
                    for mode in MODES if gate in ('full','use') else ('free',):
                        key = f'{s}/{gate}/{mode}/{e}'
                        x = checked(p,u,stock,gate,mode,e)
                        if mode=='free':
                            prior_name = 'unbounded' if s=='none' else s
                            np.testing.assert_allclose(x,old[f'{day}_{prior_name}_{gate}_{e}'],
                                                       rtol=0.,atol=EPS,equal_nan=True)
                        else:
                            loose = raw[f'{s}/{gate}/free/{e}'][day]
                            ok = np.isfinite(x[:,0])
                            require(np.all(x[ok,0]>=loose[ok,0]-EPS) and
                                    np.all(x[ok,1]<=loose[ok,1]+EPS),'Entry cannot add support')
                        raw.setdefault(key,{})[day] = x
                        arrays[day+'_'+key.replace('/','_')] = x
                        row['sets'][key] = union(x)
    require(n==13824 and tuple(rows)==chain.book.DAYS and all(len(g)==10 for g in floors.values()),
            'Original windows and strict observations')
    summary = roster(raw,flags)
    earlier = read(home/f'summary{ed}.json')['summary']
    for key,r in summary.items():
        if '/free/' in key:
            check = earlier[key.replace('/free/','/').replace('none/','unbounded/')]
            require(r['n']==check['count'] and r['empty']==len(check['empty']),'Prior sample')
            if r['common'] is None:
                require(check['ranges'] is None,'Prior missing group')
            else:
                np.testing.assert_allclose(r['common'],check['ranges'],atol=EPS,rtol=0.)
    target = home/'正式930'
    target.mkdir(exist_ok=True)
    require(target.resolve()==target,'Dedicated directory')
    file = target/f'intervals{ed}.npz'
    if not file.exists():
        with file.open('xb') as f:
            np.savez_compressed(f,**arrays)
    with np.load(file,allow_pickle=False) as f:
        require(set(f.files)==set(arrays),'All original and restricted arrays')
        for k,v in arrays.items():
            np.testing.assert_array_equal(f[k],v)
    data = target/f'details{ed}.json'
    basis.seal(data,rows)
    result = dict(cases=summary,half={s:max(a) for s,a in floors.items()},
                  private=dict(segments=digest(file),witnesses=digest(data)))
    basis.seal(target/f'summary{ed}.json',result)
    return result


def build(lab):
    stamp = signature()
    home = prior(lab)
    a,b = [evaluate(lab,home,ed) for ed in 'AB']
    require(a==b and signature()==stamp and prior(lab)==home,'Two identical completed audits')
    # Single-window interval lists stay private. In particular, none of
    # the small disconnected pieces should be mistaken for a single hull.
    dst = home/'正式930'
    details = read(dst/'detailsA.json')
    data = dict(half=a['half'],private=dict(a['private'],summary=digest(dst/'summaryA.json')),cases={})
    require(digest(dst/'summaryB.json')==data['private']['summary'],'Same complete interval inventory')
    for k,r in a['cases'].items():
        key,screen,period = k.rsplit('/',2)
        record = dict(r)
        if r['n']==1:
            record['common'] = None
        if period=='all' and screen=='strict' and '/zero/' in k:
            bands = [v['sets'][key] for v in details.values() if all(v['strict']) and key in v['sets']]
            require(len(bands)==r['n'] and all(bands),'Check separation of the zero-entry hulls')
            record['hulls'] = [max(g[0][0] for g in bands),min(g[-1][1] for g in bands)]
        data['cases'][k] = record
    return dict(id=930,code=stamp,hash=basis.canonical(data),**data)


def check(r):
    a,n = r['common'],r['n']
    require(type(n) is int and 0<=n<=20 and 0<=r['empty']<=n and 0<=r['split']<=n-r['empty']
            and (a is None)==(n<=1) and (not r['empty'] or not a)
            and (n!=1 or (r['segments']>1)==bool(r['split']) and
                 (r['segments']==0)==bool(r['empty']))
            and (n==1 or len(a or [])==r['segments'])
            and (a is None or a==union(a)),'Closed common intervals')


def verify(body):
    data = {k:body[k] for k in ('cases','half','private')}
    require(body['id']==930 and body['code']==signature() and body['hash']==basis.canonical(data)
            and set(data['private'])=={'segments','witnesses','summary'}
            and all(len(bytes.fromhex(v))==32 for v in data['private'].values())
            and set(data['half'])==set(SOURCES) and all(0.<v<=1. for v in data['half'].values()),
            'Published provenance and initial lower bounds')
    out = data['cases']
    expected = set()
    for gate in GATES:
        for s in ('none',) if gate=='use' else SOURCES:
            for mode in MODES if gate in ('full','use') else ('free',):
                for e in WIDTH:
                    for screen in ('strict','raw'):
                        k = f'{s}/{gate}/{mode}/{e}/{screen}/'
                        groups = [k+part for part in ('early','late','all')]
                        expected.update(groups)
                        early,late,all_rows = [out[g] for g in groups]
                        for key in groups:
                            row = out[key]
                            check(row)
                            wider = out[key.replace('/0.5/','/2.0/')]['common']
                            loose = out[key.replace('/'+mode+'/','/free/')]['common']
                            if row['common'] is not None:
                                for other in (wider,loose):
                                    require(other is not None and all(any(x-EPS<=a<=b<=y+EPS
                                            for x,y in other) for a,b in row['common']),
                                            'All components nested')
                        active = [r['common'] for r in (early,late) if r['n']>1]
                        require(all(all_rows[x]==early[x]+late[x] for x in ('n','split','empty'))
                                and (all_rows['common']==intersect(active) if 1 not in (early['n'],late['n'])
                                     else not all_rows['common'] or all_rows['common']==intersect(active+[all_rows['common']])),
                                'Periods intersect without a reset')
                        if screen=='strict' and mode=='zero':
                            left,right = all_rows['hulls']
                            require(0<=right<left<=1 and not all_rows['empty'] and
                                    not all_rows['common'],'Even interval hulls are separated')
                        if gate in ('full','use'):
                            size = dict(two=14,five=18,none=20)[s]
                            require(all_rows['n']==(10 if screen=='strict' else size)
                                    and (screen!='strict' or early['n']==1),'Publication coverage')
    require(set(out)==expected,'Registered entry designs and diagnostic relaxations')
    return {s:{m:(out[f'{s}/full/{m}/0.5/strict/all']['empty'],
                  out[f'{s}/full/{m}/0.5/strict/all']['segments']) for m in MODES} for s in SOURCES}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda x:Path(x).resolve())
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    require(args.lab or not args.publish,'Local signed data required')
    report = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.publish:
        basis.seal(PUBLIC,report)
    if PUBLIC.exists():
        require(report==read(PUBLIC),'Exact public receipt')
