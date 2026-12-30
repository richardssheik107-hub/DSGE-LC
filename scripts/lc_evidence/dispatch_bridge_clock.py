"""#957. Calendar alignment, observable information and finite-horizon coverage."""
import argparse
from datetime import date
from pathlib import Path

import numpy as np

from . import (dispatch_hours_common as common, dispatch_hours_marks as marks,
               dispatch_hours_reset as reset)
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_bridge_clock_20261230.json'
PUBLIC = VERIFY/REG.name
roll, quote = marks.roll, marks.prior.run
canonical = reset.canonical
FILES = list(dict.fromkeys([*common.FILES, *marks.FILES, *reset.FILES, common.PUBLIC,
                            reset.PUBLIC, roll.PUBLIC, marks.prior.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_bridge_clock.py']))
DAYS = tuple(reset.dated.DAYS)
CASES = quote.NEW + quote.OLD
EPS = 1.e-10
STATES = ('early','late','unknown')


def signature():
    spec = read(REG)
    require((spec['id'],spec['windows'],spec['terminal'],spec['tolerance'])==(957,20,4,EPS)
            and (spec['arm'],spec['rule'])==(reset.dated.ARM, reset.dated.RULE)
            and tuple(spec['marks'])==marks.MARKS and len(DAYS)==22, 'Original clock registration')
    return canonical(fingerprints(FILES))


def coverage(depth):
    """Remaining transitions after settlement. None means beyond terminal."""
    require(type(depth) is int and depth in (1,2,3), 'Dynamic exit only')
    return [4-depth-r if depth+r<=4 else None for r in (1,2)]


def align(left,right):
    """Prices and quantities may differ; align sign tuples by calendar labels."""
    require(2<=len(right)<=len(left)<=4 and list(left[-len(right):])==list(right)
            and all(reset.month(a,1)==b for a,b in zip(left,left[1:])), 'Common natural-month suffix')
    n, m = 8**len(left), 8**len(right)
    seq = np.array(np.unravel_index(np.arange(n),(8,)*len(left)))
    index = np.ravel_multi_index(tuple(seq[left.index(d)] for d in right),(8,)*len(right))
    require(np.array_equal(index,np.arange(n)%m) and np.all(np.bincount(index)==n//m),
            'Complete, equally repeated reset blocks')
    return index


def layout(day,nxt):
    require(reset.month(day,1)==nxt, 'No bridging gaps')
    axes = []
    for target in (day,nxt):
        base,count = reset.dated.source.market.market.opening(target)
        axes.append([reset.month(base,i) for i in range(1,count+1)])
        require(axes[-1][-1]==target,'Target month in signed opening')
    left,right = axes[0]+[nxt],axes[1]
    index = align(left,right)
    return dict(old=left, reset=right, n=len(index), unique=8**len(right),
                old_tail=coverage(len(left)-1), reset_tail=coverage(len(right)-1))


def windows():
    return {d:layout(d,u) for d,u in zip(DAYS,DAYS[1:]) if reset.month(d,1)==u}


def support(calendar):
    out = {}
    for i in range(2):
        valid = [x for x in calendar.values() if None not in (x['old_tail'][i],x['reset_tail'][i])]
        out[str(i+1)] = dict(windows=len(valid), addresses=sum(x['n'] for x in valid),
                             reset=sum(x['unique'] for x in valid),
                             terminal=[sum(x[k][i]==0 for x in valid) for k in ('old_tail','reset_tail')])
    return out


def inputs(t,full=True):
    keys = ['opening_stock','opening_plan']+(['target_announcement'] if full else [])
    return [t['safe'][k] for k in keys]


def clocks(left,right,core,d,u):
    """Different cutoffs. The third status is a joint test at the same window."""
    status = common.opening.status
    entry,exit_day = left['score'],right['score']
    require(entry==right['d0'] and entry<exit_day and
            entry<right['printed']['target_announcement']<exit_day and
            left['safe']['target_stock']==right['safe']['previous_stock'], 'Actual common date and stock')
    cut = min(right['safe']['target_announcement'] or right['printed']['target_announcement'],exit_day)
    result = {}
    for when,t in [('entry',entry),('exit',exit_day),('cut',cut)]:
        for label,full in [('base',False),('all',True)]:
            a,b = inputs(left,full),inputs(right,full)
            result[when+'_'+label] = [status(dates,t) for dates in (a,b,a+b)]
    for name in ('opening_stock','opening_plan','target_announcement'):
        result[name] = [status([z['safe'][name]],entry) for z in (left,right)]
    result['own_root'] = [status(inputs(z,False),z['root_tenth']) for z in (left,right)]
    result['stock'] = [status([right['safe']['previous_stock']],t) for t in (entry,cut,exit_day)]
    result['quote_after_root'] = [z['d0']>z['root_tenth'] for z in (left,right)]
    result['cpi_after'] = [date.fromisoformat(core[f]['cpi_release'][:10])>t
                           for f,t in ((d,entry),(u,exit_day))]
    return result


def count(data):
    return [[col.count(x) for x in STATES] for col in zip(*data,strict=True)]


def aggregate(rows):
    result = {}
    for name in next(iter(rows.values())):
        series = [x[name] for x in rows.values()]
        result[name] = ([sum(x) for x in zip(*series,strict=True)] if name in ('quote_after_root','cpi_after')
                        else count(series))
    return result


def simultaneous(records,calendar):
    # Identify contiguous calendar ranges only. Do not export individual release dates.
    early = [d for d,x in records.items() if x['entry_base'][2]=='early']
    shared = [d for d,x in records.items() if x['exit_all'][2]=='early']
    selected = {d:calendar[d] for d in early}
    require(early==shared and all(reset.month(a,1)==b for a,b in zip(early,early[1:])),
            'Identical contiguous overlap for these two retrospective checks')
    return dict(first=early[0],last=early[-1],n=len(early),support=support(selected),
                both_roots=sum(x['own_root']==['early','early'] for x in records.values()),
                reset_quote_only=sum(d in early and calendar[d]['reset'][-1] in CASES for d in records))


def contrast(lab,timing,calendar):
    # The only changed information row of #875. No transplanting of solutions.
    prior = read(marks.prior.PUBLIC)
    marks.prior.verify(prior)
    seals,seen = [],{}
    for day in CASES:
        for k in range(8):
            trial,h = quote.sealed(lab,day,k,prior['run'])
            require(trial['numerical'] and trial['check']['support'], 'Verified quote-only comparison')
            seals.append(h)
        z = timing[day]
        seen[day] = [common.opening.status(inputs(z,full),z['root_tenth']) for full in (True,False)]
    require(canonical(seals)==prior['seals'], 'Exact #875 and #780 inputs')
    later = [x['reset'][-1] for x in calendar.values()]
    return dict(new=count([seen[d] for d in quote.NEW]), old=count([seen[d] for d in quote.OLD]),
                after_root=sum(timing[d]['d0']>timing[d]['root_tenth'] for d in CASES),
                left=sum(d in calendar for d in CASES), right=sum(d in later for d in CASES),
                both=sum(d in CASES and x['reset'][-1] in CASES for d,x in calendar.items()))


def archive(lab,ed,history,calendar):
    """Read D controls once per edition. Reconstruct the common sign support and maturity quotes only."""
    near,far = (roll.book.ref.private(lab)/'calendar'/f'{ed}.npz',
                marks.spot.c.issue.basis.folder(lab)/f'third{ed}.npz')
    require(digest(near)==read(roll.book.PUBLIC)['private'] and
            digest(far)==read(marks.spot.c.issue.PUBLIC)['private'], 'Signed #819/#828 marks')
    with np.load(near,allow_pickle=False) as f, np.load(far,allow_pickle=False) as g:
        book,third = f['book'],g['J']
    errors = {}
    def check(name,a,b):
        require(a.shape==b.shape, 'Same address dimensions')
        v = float(abs(a-b).max())
        require(v<=EPS, name)
        errors[name] = max(errors.get(name,0.),v)
    H,F = (book[:,:,:,roll.book.rows.BOOK.index(k)] for k in ('H','F'))
    for x in (F,H,third):
        check('collateral',x[:,0],x[:,1])
    base = lab.parent.parent/'交付与货权_20261227/runs607/both/i1_near'
    signs = common.flows.contingent.SIGNS[1::2,:3]
    roll1 = roll.model(lab,ed)
    src = lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json'
    require(digest(src)==read(marks.spot.PUBLIC)['private'], 'Original reset marks')
    original = read(src)
    home = lab/'夜间_20261229'/'二三同根'/f'details{ed}.json'
    require(digest(home)==read(common.PUBLIC)['private'], 'Same-root history')
    paired = read(home)['models']
    for i,d in enumerate(DAYS):
        target = reset.dated.source.market.market.opening(d)[1]-1
        rows = {target:[]}
        if d in calendar:
            rows[target+1] = []
        for k in range(8):
            folder = base/f'lane{k%4}'/d/f'pair{k}'
            audit = read(folder/'audit.json')
            step = audit['steps'][-1]
            require(audit['passed'] and step['sha']==history['inputs'][d][k], 'Signed D input')
            X,V = reset.dated.solver.load(folder/(step['label']+'.npz'),step['sha'])
            init = X[0][0,:3]-np.r_[history['rows'][d]['joint'],0.]
            check('root',np.sign(init),signs[k])
            for x in X[1:]:
                v = x[:,:3].reshape(-1,8,3)
                check('innovations',v-v.mean(1,keepdims=True),np.broadcast_to(signs*abs(init),v.shape))
            idx = 8*i+k
            unit = np.log(F[idx,0,0])-V[0][0,5]
            parts = (slice(0,1),slice(1,9),slice(9,73))
            for h,values in rows.items():
                entry = parts[h-1]
                one = V[h][:,5]+unit-np.log(H[idx,0,entry]).repeat(8)
                if coverage(h)[1] is None:
                    values.append(one[:,None])
                    continue
                two = np.log(H[idx,0,parts[h]])-np.log(third[idx,0,entry]).repeat(8)
                values.append(np.column_stack((one,two)))
                check('maturity',values[-1],common.marks.decompose(V,h)['mark'])
        direct = np.concatenate(rows[target])
        check('reset',direct,np.asarray(original[d]['model'])[:,4:6])
        if d in calendar:
            old = np.concatenate(rows[target+1])
            require(old.shape==(calendar[d]['n'],sum(a is not None for a in calendar[d]['old_tail'])),
                    'No artificial second maturity')
            check('first',old[:,0],roll1[d]['news'])
            if d==common.DAYS[0]:
                check('common',old,np.asarray(paired[0][1])[:,4:6])
        if d==common.DAYS[1]:
            check('common',direct,np.asarray(paired[1][1])[:,4:6])
    return errors


def edition(lab,ed,calendar,prior,timing):
    study = lab.parent.parent
    core = reset.forecast._market_rows(study,ed)[0]
    history = read(lab/'rows778'/f'details{ed}.json')
    require(canonical(history)==read(common.opening.PUBLIC)['private_sha']
            and history['timing']==common.opening.clocks(study), 'Original opening dates')
    finance = roll.clock.finance
    file = finance.basis.folder(lab)/f'finance{ed}.json'
    require(digest(file)==read(finance.PUBLIC)['private'], 'Actual D10 quotes')
    data = {row['month']:row for row in read(file)['levels']['10']}
    records = {}
    for d,layout_ in calendar.items():
        u = layout_['reset'][-1]
        a,b = data[d],data[u]
        w = prior[d]
        require(w['next']==u and w['shared']+[u]==layout_['reset'] and
                w['score']['n']*8==layout_['n'] and
                w['old_survey']==reset.month(layout_['old'][0],-1) and
                w['reset_boundary']==reset.month(layout_['reset'][0],-1), 'Same #912 date maps')
        require(a['day']==core[d]['day']==timing[d]['score'].isoformat() and
                b['day']==core[u]['day']==timing[u]['score'].isoformat() and
                all(all(v is None for v in roll.quoted(a,b,k)['missing']) for k in marks.MARKS),
                'Exact same codes on both common D10 dates')
        records[d] = clocks(timing[d],timing[u],core,d,u)
        require((records[d]['stock'][1]=='early')==w['clock']['adjacent_scored_stock_strict_before_target_cutoff'],
                'Same adjacent inventory convention')
    return dict(clock=aggregate(records),overlap=simultaneous(records,calendar),
                errors=archive(lab,ed,history,calendar),
                private=canonical([records,calendar,digest(file),history['inputs']]))


def compute(lab):
    require(lab.is_absolute() and not lab.is_relative_to(ROOT), 'Private archives outside project')
    code = signature()
    calendar = windows()
    prior = reset.old_receipt(lab,read(reset.REG))['full']
    timing = reset.forecast.market.timing.snapshot(lab.parent.parent)
    require(tuple(prior)==tuple(calendar) and reset.forecast.market.timing.aggregate(timing)==
            read(reset.forecast.CLOCK)['timing'], 'No date selection')
    a,b = [edition(lab,e,calendar,prior,timing) for e in 'AB']
    require(a==b and code==signature(),'Both editions and same sources')
    return dict(id=957,code=code,editions=2,solves=0,support=support(calendar),
                contrast=contrast(lab,timing,calendar),**a)


def verify(z):
    c = windows()
    require(z['id']==957 and z['code']==signature() and z['editions']==2 and z['solves']==0
            and len(bytes.fromhex(z['private']))==32 and len(c)==20 and z['support']==support(c)
            and set(z['errors'])=={'collateral','root','innovations','maturity','reset','first','common'}
            and all(0<=v<=EPS for v in z['errors'].values()), 'Signed indicators and common support')
    x = z['clock']
    for when in ('entry','exit','cut'):
        for label in ('base','all'):
            a,b,both = x[when+'_'+label]
            require(max(0,a[0]+b[0]-20)<=both[0]<=min(a[0],b[0])
                    and max(a[1],b[1])<=both[1]<=a[1]+b[1], 'Joint intersection and late union')
    overlap = z['overlap']
    chosen = {d:v for d,v in c.items() if overlap['first']<=d<=overlap['last']}
    require(overlap['n']==len(chosen)==x['entry_base'][2][0]==x['exit_all'][2][0]==5 and
            overlap['support']==support(chosen) and overlap['reset_quote_only']==sum(
                v['reset'][-1] in CASES for v in chosen.values()), 'Joint timing denominator')
    for k,rows in x.items():
        if k not in ('cpi_after','quote_after_root'):
            require(all(len(t)==3 and sum(t)==20 and all(type(n) is int and n>=0 for n in t)
                        for t in rows),'Complete timing categories')
    require(z['contrast']['left']==sum(d in CASES for d in c)
            and z['contrast']['right']==sum(v['reset'][-1] in CASES for v in c.values())
            and all(sum(col)==n for k,n in [('new',2),('old',3)] for col in z['contrast'][k]),
            'Original quote-only reach')
    require(x['stock'][1][0]==3 and x['cpi_after']==[20,20] and x['quote_after_root']==[1,1]
            and x['entry_all'][2][0]==x['target_announcement'][1][0]==0
            and z['contrast']['new'][1]==[1,1,0] and z['contrast']['both']==0,
            'Original date limits and quote-only controls')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve())
    parser.add_argument('--publish',action='store_true')
    a = parser.parse_args()
    z = compute(a.lab) if a.lab else read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(), 'Original local publication only')
        write_json(PUBLIC,z)
    require(read(PUBLIC)==z, 'Same receipt')
    print(z['support'],z['clock']['entry_all'],z['contrast'])


if __name__=='__main__':
    main()
