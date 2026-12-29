"""#837–838. Inventory scope before attributing stocks to a dispatch choice."""
import argparse
from fractions import Fraction
from pathlib import Path

from . import (dispatch_industry_stock_history as history,dispatch_industry_basis as basis,
               dispatch_joint_trace as trace,dispatch_v2_support as support,
               dispatch_industry_supplement as audit)
from .record import ROOT, VERIFY, digest, read, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_stock_balance_20261229.json'
FILES = list(dict.fromkeys([*history.FILES,*audit.FILES,*audit.PUBLIC,*trace.FILES,trace.PUBLIC,
                            *support.FILES,support.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_stock_history.py',
                            ROOT/'tests/test_lc_dispatch_industry_stock_balance.py']))
PUBLIC = [VERIFY/r.name for r in (history.REG,REG)]
MEASURES = ('refinery','downstream','total','share')
POINTS = ('2025-08','2025-09','2025-10','2026-02','2026-03','2026-04')
WIDTHS = ('printed','outer')


def signature():
    require([read(r)['id'] for r in (history.REG,REG)]==[837,838],'Printed histories')
    return basis.canonical(fingerprints(FILES))


def frozen(lab,edition):
    s = read(support.PUBLIC)
    require(s['code']==support.signature(),'Parent-support source')
    file = support.checks.ref.private(lab)/'observation'/f'parent_support{edition}.json'
    require(digest(file)==s['source']['decisions'],'Immutable classification')
    panel = read(file)
    require(tuple(panel)==tuple(trace.market.DATES)==support.DAYS and
            {k:sum(p['group']==k for p in panel.values()) for k in support.GROUPS}
            ==s['groups']['all']['classification'],'No reclassification')
    return {d:r['group'] for d,r in panel.items()}


def bounds(row,mode):
    """Exact vertices of a rectangle clipped by the two printed-total faces.

    Work in half tonnes. Vertices of the 2D box-and-sum intersection are
    integral in these coordinates. The denominator of each share is positive.
    """
    require(mode in WIDTHS,'Prespecified resolution')
    R,D,H = (2*int(row[k]) for k in ('refinery_t','downstream_t','subtotal_t'))
    w = 1 if mode=='printed' else 10
    require(min(R,D)>w and abs(R+D-H)<=2,'Physical stocks and printed discrepancy')
    pts = set()
    for i in (-1,1):
        for j in (-1,1):
            pts.add((R+i*w,D+j*w))
            if mode=='printed':
                pts.add((R+i,H+j-R-i))
                pts.add((H+j-D-i,D+i))
    pts = [(r,d) for r,d in pts if abs(R-r)<=w and abs(D-d)<=w
           and (mode=='outer' or abs(r+d-H)<=1)]
    values = [(Fraction(r,2),Fraction(d,2),Fraction(r+d,2),Fraction(r,r+d)) for r,d in pts]
    require(len(values)>0,'Stocks admit a joint value')
    return {k:(min(v),max(v)) for k,v in zip(MEASURES,zip(*values,strict=True),strict=True)}


def sign(a,b):
    return 1 if b[0]>a[1] else -1 if b[1]<a[0] else 0


def move(first,last,b0,b1):
    R,D = (int(first[k]) for k in ('refinery_t','downstream_t'))
    r,d = (int(last[k]) for k in ('refinery_t','downstream_t'))
    prev,now = R+D,r+d
    old,new = Fraction(R,prev),Fraction(r,now)
    net = (old+new)*(now-prev)/2
    shift = (prev+now)*(new-old)/2
    require(net+shift==r-R and now-prev-net-shift==d-D,'Exact midpoint decomposition')
    signals = {k:sign(b0[k],b1[k]) for k in MEASURES}
    return dict(**signals,net_t=float(net),share_t=float(shift),change_t=r-R)


def profile(items):
    n = len(items)
    def count(fn):
        return sum(int(fn(x)) for x in items)
    return dict(pairs=n,
                together=count(lambda x:x['refinery']*x['downstream']>0),
                both_up=count(lambda x:min(x['refinery'],x['downstream'])>0),
                opposite=count(lambda x:x['refinery']*x['downstream']<0),
                either_uncertain=count(lambda x:x['refinery']*x['downstream']==0),
                reject_transfer=count(lambda x:x['total']!=0),
                reject_scale=count(lambda x:x['share']!=0),
                reject_each=count(lambda x:x['total']*x['share']!=0),
                rising_refinery=count(lambda x:x['refinery']==1),
                rising_loss_share=count(lambda x:x['refinery']==1 and x['share']==-1),
                rising_net_down=count(lambda x:x['refinery']==1 and x['total']==-1),
                net_up=count(lambda x:x['total']==1),
                offset=count(lambda x:x['total']*x['share']<0),
                share_larger=count(lambda x:abs(x['share_t'])>abs(x['net_t'])))


def windows(groups,growth):
    month = history.MONTHS
    require(len(month)==67 and len(groups)==22 and len(growth)==11,'Three frozen counts')
    return dict(history=month[1:],early=month[1:20],main=month[21:],through_sep=month[21:53],
                extension=month[53:],targets=list(groups),outside=[d for d,g in groups.items() if g in ('high','low')],
                steel_up=growth)


def analyze(series,pairs,groups,growth,width):
    B = {m:bounds(row,width) for m,row in series.items()}
    changes = {}
    for v in pairs:
        left,right = v['left'],v['right']
        changes[right] = dict(same_print=v['same_print'],left=left,
                              **move(series[left],series[right],B[left],B[right]))
    views = {}
    for k,dates in windows(groups,growth).items():
        cells = [changes[d] for d in dates]
        v = dict(all=profile(cells),same=profile([x for x in cells if x['same_print']]))
        if k in ('history','early','main','through_sep','extension'):
            levels = [cells[0]['left'],*dates]
            require(levels[:-1]==[x['left'] for x in cells],'Unbroken levels only')
            # One value at each level, including the common middle month.
            v['constant'] = {field:max(B[d][field][0] for d in levels)<=min(B[d][field][1] for d in levels)
                             for field in ('total','share')}
        views[k] = v
    focus = {d:{k:changes[d][k] for k in ('same_print',*MEASURES)} for d in POINTS}
    return changes,dict(views=views,events=focus)


def compute(lab):
    code = signature()
    home = basis.folder(lab)
    audit.verify(list(map(read,audit.PUBLIC)))
    old = home/'supplement.json'
    require(digest(old)==read(audit.PUBLIC[0])['private'],'Fourteen-month receipt')
    source = read(old)['stock']
    truth,_ = trace.load(lab.parent.parent/'交付与货权_20261227')
    growth = [d for d,t in zip(trace.market.DATES,truth,strict=True) if t[2]>0]
    batches = []
    for ed in 'AB':
        groups = frozen(lab,ed)
        item,summary = history.load(lab,ed)
        data,result = {},{}
        for label in history.VERSIONS:
            rows = item['series'][label]
            require(all((rows[d]['refinery_t'],rows[d]['downstream_t'],rows[d]['subtotal_t'])==
                        (r['smm'],r['down'],r['reported']) for d,r in source.items()),'Unchanged #830')
            data[label],result[label] = {},{}
            for width in WIDTHS:
                data[label][width],result[label][width] = analyze(rows,item['pairs'][label],groups,growth,width)
        batch = []
        for name,i,raw,report in [('history',837,item,summary),('rings',838,data,result)]:
            file = home/f'{name}{ed}.json'
            basis.seal(file,raw)
            batch.append(dict(id=i,code=code,private=digest(file),results=report))
        basis.seal(home/f'stocks{ed}.json',batch)
        batches.append(batch)
    require(batches[0]==batches[1] and signature()==code,'A/B and input agreement')
    return batches[0]


def verify(batch):
    a,b = batch
    require([v['id'] for v in batch]==[837,838] and a['code']==b['code']==signature()
            and all(len(bytes.fromhex(v['private']))==32 for v in batch),'Signature')
    original = a['results']
    require((original['extension_months'],original['main_months'])==(20,47),'Report scope')
    spans = dict(history=66,early=19,main=46,through_sep=32,extension=14,targets=22,outside=8,steel_up=11)
    out = {}
    for k in history.VERSIONS:
        v = original['versions'][k]
        require(v['months']==67 and v['adjacent_pairs']==66 and v['september_october_2025_same_pdf'],
                'Original seam needed')
        p,q = [b['results'][k][w] for w in WIDTHS]
        for view in (p,q):
            require(set(view['events'])==set(POINTS),'Preserve preselected episodes')
            for label,n in spans.items():
                a1,b1 = [view['views'][label][m] for m in ('all','same')]
                require(a1['pairs']==n and b1['pairs']<=n and
                        all(s['together']+s['opposite']+s['either_uncertain']==s['pairs'] and
                            s['reject_each']<=min(s['reject_transfer'],s['reject_scale'])
                            for s in (a1,b1)),'All directions, even when ambiguous')
            require(view['views']['history']['same']['pairs']==v['same_pdf_pairs'],'Same editions')
        for key in spans:
            for name in ('reject_transfer','reject_scale','reject_each'):
                require(p['views'][key]['all'][name]>=q['views'][key]['all'][name],'Wider endpoints')
        out[k] = p['views']['main']
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Require authorized files')
    data = compute(a.lab) if a.lab else list(map(read,PUBLIC))
    print(verify(data))
    if a.publish:
        for path,item in zip(PUBLIC,data,strict=True):
            basis.seal(path,item)
