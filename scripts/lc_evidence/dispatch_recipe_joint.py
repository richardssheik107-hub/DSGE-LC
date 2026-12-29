"""#920. Matched conditional pilot. Retain the old two-row policy and joint errors."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_recipe_solve as q
from .record import ROOT, VERIFY, read, digest, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_recipe_joint_20261230.json'
PUBLIC = VERIFY/REG.name
marks, score = q.screen.marks, q.screen.score
FILES = list(dict.fromkeys([*q.FILES,q.PUBLIC,REG,Path(__file__).resolve()]))
DATES = q.ref.NEW
MARKS = marks.MARKS
ORDER = ('two_rows','simple','quote','ces')
BAND = .01


def signature():
    z = read(REG)
    q.verify(read(q.PUBLIC))
    require(read(q.PUBLIC)['eligible'] and tuple(z['dates'])==DATES and z['id']==920 and
            z['band']==BAND and tuple(z['marks'])==MARKS and z['errors']==8 and
            z['rule']==read(q.REG)['specification'], 'Original pilot and both marks')
    return marks.canonical(fingerprints(FILES))


def summarize(x,y):
    require(x.shape in ((64,6),(8,4)) and y.shape==(6,) and
            np.isfinite(x).all() and np.isfinite(y).all(),'Complete paired addresses')
    a = x[:,:4]
    m = score.metrics(a,y[:4],np.zeros(4))
    physical = (np.abs(a-y[:4])<=BAND) & (marks.spot.sign(a)==marks.spot.sign(y[:4]))
    all4 = physical.all(1)
    mean = a.mean(0)
    diff = np.sign(mean)==np.sign(y[:4])
    require(np.array_equal(diff,marks.spot.sign(mean)==marks.spot.sign(y[:4])) and
            abs(m['probability']-all4.mean())<1.e-12,'Signs agree with original scoring')
    block = dict(energy=float(m['energy']),hits=int(diff.sum()),by_item=diff.astype(int).tolist(),
                 stock=float(abs(mean[2]-y[2])),joint=int(all4.sum()),
                 signs=int(m['joint_sign']),mean_hit=int(m['joint_close']),
                 crps=m['crps'].tolist(),support=physical.sum(0).tolist(),n=len(x))
    if len(x)==8:
        return block,None
    legs = x[:,4:]-y[4:]
    both = (abs(legs)<=BAND).all(axis=1)
    qs = physical[:,1:3].all(1)
    block.update(common=float(np.mean(np.square(legs.mean(1)))),
                 leg=int(both.sum()),qs=int(qs.sum()),joint6=int((both & all4).sum()),
                 witness=int((both & qs).sum()))
    return block,both & qs


def paired(a,b):
    require(a.shape==b.shape==(64,) and a.dtype==b.dtype==bool,'One ordered support')
    return dict(gained=int((~a & b).sum()),lost=int((a & ~b).sum()),shared=int((a & b).sum()))


def benchmark(panel,observed,strip,mark):
    dates = panel['dates']
    w = panel['w'].copy()
    y = np.asarray([observed[d][mark][0][:4] for d in dates])
    marks.same(y[:,:3],panel['actual'][:,:3],'Invariant spot and physical observations')
    for i,d in enumerate(dates):
        prior = marks.roll.clock.strip.src.src.shift(d,-1)
        row = strip[prior]
        require(row['legs'][0]['code']==marks.forecast.opening.early.curve.name(d,0),
                'Prior next-month expiry')
        w[i,0] = np.log(float(row['legs'][0][mark])/float(row['spot']))
    if mark=='close':
        marks.same(w,panel['w'],'#733 predictor')
        marks.same(y,panel['actual'],'#733 actuals')
    result = {}
    for day in DATES:
        i = dates.index(day)
        require(i>=8 and dates[7]=='2025-03' and dates[8]=='2025-05','Intact error vectors')
        result[day] = w[i]+(y-w)[:8]
    return result


def policies(lab,day,ed):
    root = q.folder(lab)/day
    batch = []
    for k in range(8):
        v = read(root/f'pair{k}'/'verify.json')
        sealed = read(q.screen.folder(lab)/f'{day}_{k}{ed}.json')
        require(v['original']['values']==sealed['base'] or
                np.allclose(v['original']['values'],sealed['base'],rtol=0.,atol=marks.EPS),
                'Unchanged decision at the backstop')
        batch.append(v)
    a = np.vstack([r['original']['values'] for r in batch])
    b = np.vstack([r['values'] for r in batch])
    require(a.shape==b.shape==(64,21) and np.isfinite([a,b]).all(),'Two complete panels')
    for z in a,b:
        marks.same(z[:,17]-z[:,18],z[:,16],'Log intensity equals use less output')
    return a,b


def assess(lab,ed):
    old,observed,hashes = marks.archive(lab,ed)
    ref,book = marks.original(lab,ed,old)
    panel = marks.forecast.load(lab.parent.parent,ed)
    strip = marks.roll.clock.finance.basis.folder(lab)/f'finance{ed}.json'
    dates = {r['month']:dict(r) for r in read(strip)['levels']['10']}
    core,*_ = marks.forecast._market_rows(lab.parent.parent,ed)
    for d,row in dates.items():
        if d in core:
            row['spot'] = core[d]['spot']
    simple = {m:benchmark(panel,observed,dates,m) for m in MARKS}
    rows = {}
    for day in DATES:
        a,b = policies(lab,day,ed)
        i = panel['dates'].index(day)
        marks.same(ref[day][2][:,:4],panel['branches'][i],'Canonical D and address order')
        keep = [0,1,2,3,8,9]
        by = dict(sd=[float(z[:,16].std()) for z in (a,b)],
                  change=(b-a).mean(0).tolist(),max_change=np.abs(b-a).max(0).tolist())
        for mark in MARKS:
            truth = observed[day][mark][0]
            table = {}
            flags = []
            for name,x in zip(ORDER,(ref[day][2],simple[mark][day],a[:,keep],b[:,keep]),strict=True):
                table[name],flag = summarize(x,truth)
                flags.append(flag)
            table['pair'] = paired(*flags[-2:])
            by[mark] = table
        rows[day] = by
    return dict(input_hash=marks.canonical([hashes,book,panel['sha256']]),rows=rows)


def compare(rows):
    require(set(rows)==set(DATES),'Stress and normal')
    result = {}
    for mark in MARKS:
        group = [rows[d][mark] for d in DATES]
        summary = {}
        for name in ORDER:
            keys = ['energy','stock','hits','joint','mean_hit','signs','support','crps']
            if name!='simple':
                keys += ['leg','qs','common','witness','joint6']
            agg = {}
            for key in keys:
                values = [r[name][key] for r in group]
                if key in ('energy','common','stock','crps'):
                    agg[key] = np.mean(values,axis=0).tolist()
                else:
                    agg[key] = np.sum(values,axis=0).tolist()
            summary[name] = agg
        pair = {k:sum(r['pair'][k] for r in group) for k in ('gained','lost','shared')}
        a,b = (summary[k] for k in ORDER[2:])
        require(pair['gained']+pair['shared']==b['witness'] and
                pair['lost']+pair['shared']==a['witness'],'Support accounting')
        stress = group[0]
        conditions = dict(intensity=sum(x['sd'][1] for x in rows.values())<
                                    sum(x['sd'][0] for x in rows.values()),
                          energy=b['energy']<a['energy'],
                          stress=stress['ces']['stock']<stress['quote']['stock'],
                          common=b['common']<=a['common'],hits=b['hits']>=a['hits'],
                          witness=pair['gained']>pair['lost'])
        summary.update(pair=pair,tests=conditions)
        result[mark]=summary
    return result,all(all(result[m]['tests'].values()) for m in MARKS)


def build(lab):
    require(q.review(lab)==read(q.PUBLIC),'All endpoint controls and attempts still sealed')
    code = signature()
    z = [assess(lab,ed) for ed in 'AB']
    require(z[0]==z[1],'Identical two editions')
    root = q.folder(lab).parent/'联合评价'
    root.mkdir(exist_ok=True)
    for row,ed in zip(z,'AB',strict=True):
        p = root/f'{ed}.json'
        if not p.exists():
            q.seal(p,row)
        require(read(p)==row,'No alteration of original evidence')
    summaries,extend = compare(z[0]['rows'])
    return dict(id=920,source=code,private=marks.canonical(z[0]),
                cases=z[0]['rows'],comparison=summaries,expand=extend)


def verify(z):
    require(z['id']==920 and z['source']==signature() and len(z['private'])==64,
            'Program and upstream receipts')
    for r in z['cases'].values():
        require(len(r['sd'])==2 and len(r['change'])==len(r['max_change'])==len(q.screen.OBS)
                and np.isfinite([r['change'],r['max_change']]).all() and
                np.all(np.abs(r['change'])<=np.asarray(r['max_change'])+1.e-14) and
                all(0.<s<np.inf for s in r['sd']),'Finite decision shifts')
        for m in MARKS:
            for n in ORDER:
                a = r[m][n]
                size = 8 if n=='simple' else 64
                require(0<=a['energy']<np.inf and a['n']==size and
                        0<=a['hits']==sum(a['by_item'])<=4 and
                        int(a['hits']==4)==a['signs']>=a['mean_hit']>=0 and
                        0<=a['stock']<np.inf and 0<=a['joint']<=min(a['support'])<=max(a['support'])<=size
                        and len(a['crps'])==len(a['by_item'])==len(a['support'])==4 and
                        all(0<=x<np.inf for x in a['crps']),'Four conditional errors')
                if n!='simple':
                    require(0<=a['joint6']<=min(a['witness'],a['joint']) and
                            max(a['witness'],a['joint'])<=a['qs']<=min(a['support'][1:3]) and
                            a['witness']<=a['leg']<=size and 0<=a['common']<np.inf,
                            'Joint support on intact addresses')
            b = r[m]['pair']
            require(min(b.values())>=0 and sum(b.values())<=64 and
                    b['gained']+b['shared']==r[m]['ces']['witness'] and
                    b['lost']+b['shared']==r[m]['quote']['witness'],'Address changes')
    require(compare(z['cases'])==(z['comparison'],z['expand']),'Preserve every comparison')


def main():
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    z = build(a.lab) if a.lab else read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'Initial release only')
        q.seal(PUBLIC,z)
    require(z==read(PUBLIC),'Same comparison')
    print(z['expand'],[z['comparison'][m]['tests'] for m in MARKS])


if __name__=='__main__':
    main()
