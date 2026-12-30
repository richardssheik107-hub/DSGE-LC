"""#1002. Only the shared opening. Never join a first layer to an unrelated tree."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import (dispatch_common_verify as replay, dispatch_dual_support as support,
               dispatch_support_usage as survey)
from .record import VERIFY, read, require, fingerprints, digest, write_json

run = replay.run
pilot = support.pilot
REG = run.REG
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*replay.FILES,*support.FILES,support.PUBLIC,*survey.FILES,survey.PUBLIC,
                            Path(__file__).resolve()]))
ARMS = ('original','dual','pool','common')
T,B = 1.e-8,.01


def signature():
    return run.canonical(fingerprints(FILES))


def measurements(lab):
    obs = survey.sources(lab)
    old = read(survey.prev.home(lab).parent/'usage987.json')
    require(survey.SEAL(old)==read(survey.PUBLIC)['private'] and
            old['levels']=={k:v.tolist() for k,v in obs.items()} and
            survey.DATES[1:3]==run.frozen.DIAGNOSTIC,'Exact dated survey inputs')
    out = {}
    for name in ('Cwide','Dwide'):
        k,w = survey.MAPS[name]
        f,m = survey.bounds(obs[k],w)[1:3]
        out[name] = (m[0]/f[1],m[1]/f[0])
    return out


def compatible(now,old,bounds):
    # A strictly positive, fixed scale; then a fixed nonnegative additive component as well.
    lo,hi = bounds
    require(1.<lo<=hi and min(old.min(),now.min())>=-T,'A rising external level, no negative holdings')
    both = (now>T)&(old>T)
    ratio = now[both]/old[both]
    affine = (now>old+T)&((old<=T)|(now>=lo*old))
    return dict(strict=int(((ratio>=lo)&(ratio<=hi)).sum()),
                relaxed=int(((ratio>=lo*np.exp(-B))&(ratio<=hi*np.exp(B))).sum()),
                affine=int(affine.sum()))


def direction(block,labels,intervals):
    def levels(j):
        m = np.array(block[j]['material'])
        def column(k):
            return m[:,labels.index(k)]
        if 'inventory' in labels:
            held,use = column('inventory'),column('use')
        else:
            held = column('held_f')+column('held_c')
            use = column('used_f')+column('used_c')
        return np.column_stack((held,use,column('gate_out'),column('q'),column('plant_stock')))
    prior = levels('1').repeat(8,axis=0)
    current = levels('2')
    inc = current-prior
    held,used,gate,q,stock = current.T
    require(inc.shape==(64,5) and replay.audit.peak(held-.99*prior[:,0]+used-gate,
            q+.99*prior[:,4]-gate-stock)<=1.e-10,'Common parent and two physical accounts')
    up = inc[:,0]>T
    return dict(up=int(up.sum()),down=int((inc[:,0]<-T).sum()),
                both=int(((held>T)&(prior[:,0]>T)).sum()),used_not_down=int((up&(inc[:,1]>=-T)).sum()),
                gate_down=int((up&(inc[:,2]<-T)).sum()),plant_up=int((up&(inc[:,4]>T)).sum()),
                maps={k:compatible(held,prior[:,0],b) for k,b in intervals.items()})


def subgroup(tables):
    """Post hoc only. Condition on rising common inventory, not on an error or outcome score."""
    def table(arm,layer):
        labels = pilot.replay.MATERIAL if arm in support.ARMS else replay.MATERIAL
        a = np.array(tables[arm][str(layer)]['material'])
        def q(k):
            return a[:,labels.index(k)]
        usage = q('used_c')+q('used_f') if arm in support.ARMS else q('use')
        end = q('held_f')+q('held_c') if arm in support.ARMS else q('inventory')
        return np.column_stack((q('gate_out'),q('picked'),q('ds'),usage,end,q('q')))
    first = {k:table(k,1).repeat(8,axis=0) for k in ARMS}
    last = {k:table(k,2) for k in ARMS}
    pick = last['common'][:,4]>first['common'][:,4]+T
    n = int(pick.sum())
    require(n>0,'Specified diagnostic group')
    monthly = {k:int(np.all((last[k]-first[k])[pick][:,[0,3,5]] < -T,axis=1).sum()) for k in ARMS}
    diff = (last['common']-last['pool'])[pick]
    inflow = (last['common'][:,4]-.99*first['common'][:,4])[pick]
    require(replay.audit.peak(diff[:,0]-diff[:,1]-diff[:,2],diff[:,0]-diff[:,3]-inflow)<=1.e-10,
            'Same two dates and common addresses')
    g,x,f,u = diff[:,:4].mean(0)
    return dict(n=n,monthly=monthly,up_gate=int((diff[:,0]>T).sum()),up_flex=int((diff[:,2]>T).sum()),
                lower_use=int((diff[:,3]<-T).sum()),lower_picked=int((diff[:,1]<-T).sum()),
                gate=float(g),picked=float(x),flex=float(f),used=float(u),inflow=float(inflow.mean()))


def results(tables,truth):
    return {arm:{day:{m:pilot.score_one(doc[str(j)]['rows'],truth[day][m][0]) for m in support.MARKS}
                 for j,day in enumerate(support.DAYS,1)} for arm,doc in tables.items()}


def gate(market):
    x,y = (market[a][run.D] for a in ('pool','common'))
    def both(test):
        return all(test(x[m],y[m]) for m in support.MARKS)
    return dict(energy=both(lambda a,b:b['energy']<a['energy']),
                plant=both(lambda a,b:b['mae_center'][2]<a['mae_center'][2]),
                joint_repricing=both(lambda a,b:b['common']<a['common']),
                four=both(lambda a,b:b['four']>0),
                quantity_plant_legs=both(lambda a,b:b['quantity_plant_legs']>0))


def root_change(lab,ref):
    # Predetermined opening stocks coincide. January realized closing stocks need not.
    core,x,v,key,stamp = run.inputs(lab,'B')
    X,V = run.step.read_policy(*ref)
    with run.step.pre.base.model.installed(core,'both'):
        t = run.model.Common(core)
        base = t.allocation(run.model.extend(x)[0],run.model.extend(v)[0])
        new = t.allocation(X[0],V[0])
        require(np.array_equal(X[0],run.model.extend(x)[0]),'Same predetermined opening')
        change = lambda k:float(new[k][0]-base[k][0])
        out = {k:change(k) for k in ('q','plant_stock','gate_out','picked','ds')}
        out.update(use=change('buyer_use'),inventory=change('buyer_stock'),
                   inflow=change('buyer_stock'),new_orders=change('c'))
        return out


def differences(old,new,labels,opened):
    out = {'2026-01':opened}
    for j,day in enumerate(support.DAYS,1):
        k = str(j)
        idx = labels.index
        effects = (np.array(new[k]['material'])-np.array(old[k]['material'])).mean(0)
        col = lambda s:float(effects[idx(s)])
        opening = float(np.mean(new[k]['prior']))
        require(opening>0.,'Positive prior reference')
        gate_diff = col('gate_out')
        prior = out['2026-01' if j==1 else support.DAYS[0]]['plant_stock']
        require(max(abs(gate_diff-col('ds')-col('picked')),abs(gate_diff-col('use')-col('inflow')),
                    abs(col('plant_stock')-.99*prior-col('q')+gate_diff))<=1.e-10,
                'Conditional mean of same-history differences')
        out[day] = {name:col(name) for name in ('q','plant_stock','gate_out','picked','ds',
                                                'use','inventory','inflow','new_orders')}
    return out


def verify_match(doc):
    require(doc['source']==run.canonical(fingerprints(replay.FILES)) and
            doc['input']['source']==run.signature() and doc['achieved']==1. and
            doc['numerical'] and doc['financial'] and tuple(doc['material'])==replay.MATERIAL and
            tuple(doc['labels'])==replay.LABELS,'Numerical and portfolio prerequisite')
    pilot.check_signs(dict(original=doc['pool'],dual=doc['common'],checks=doc['checks'],
                           financial=doc['financial'],input=dict(layer=2)),run.D)


def summarize(lab):
    where = run.folder(lab)
    doc = read(where/'verify.json')
    verify_match(doc)
    log,selected = run.step.load(where,doc['input'])
    require(doc['policy']==selected[1] and digest(where/'solve.json')==doc['solve'] and
            log['initial']==digest(where/'initial.json'),'Retained attempts and terminal solution')
    history = [read(where/f'level{j:02d}.json') for j in range(len(log['levels']))]
    prior = read(pilot.PUBLIC)
    pilot.verify(prior)
    roots = [run.frozen.folder(lab,d)/'verify.json' for d in run.frozen.DAYS]
    require(run.canonical([digest(p) for p in roots])==prior['private'],'Original D and dedicated comparator')
    comparison = read(run.frozen.folder(lab,run.D)/'verify.json')
    pilot.check_signs(comparison,run.D)
    require(comparison['input']['control']==doc['input']['control'],'Identical opening')
    _,obs,a = pilot.quotes.archive(lab,'A')
    _,bobs,b = pilot.quotes.archive(lab,'B')
    require(run.canonical([a,b])==prior['observations'],'Original marks')
    for d in support.DAYS:
        for m in support.MARKS:
            pilot.quotes.same(obs[d][m][0],bobs[d][m][0],'Same observed movements')
    tables = {k:(comparison if k in support.ARMS else doc)[k] for k in ARMS}
    market = results(tables,obs)
    require(market==results(tables,bobs),'Two sealed market scores')
    intervals = measurements(lab)
    physical,pricing = {},{}
    original = read(support.PUBLIC)
    support.verify(original)
    for arm in ARMS:
        data = comparison if arm in support.ARMS else doc
        physical[arm] = direction(data[arm],data['material'],intervals)
        pricing[arm] = support.arm(data,arm,obs)
        if arm in support.ARMS:
            require(pricing[arm]==original['cases'][run.D][arm],'#999 shared origin')
            for day in support.DAYS:
                for m in support.MARKS:
                    require(market[arm][day][m]==prior['diagnostics'][run.D][day][arm][m],
                            'Same four market metrics for #997 and D')
    change = differences(doc['pool'],doc['common'],replay.MATERIAL,root_change(lab,selected))
    return dict(id=1002,code=signature(),private=digest(where/'verify.json'),policy=selected[1],
                old=doc['input']['original'],attempts=len(history),
                failed=sum(not a['passing'] for a in history),
                branches=sum(z['branches'] for z in doc['checks']),
                max_error=max(z['limit'] for z in doc['checks']),
                embedding=read(where/'initial.json')['embedding']['identity'],
                seconds=sum(z['seconds'] for z in history),market=market,pricing=pricing,
                physical=physical,change=change,subgroup=subgroup(tables),decision=gate(market),expand=False)

def verify(r):
    require(r['id']==1002 and r['code']==signature() and r['branches']==18720 and
            0.<=r['max_error']<=T and 0.<=r['embedding']<=1.e-10 and
            0<=r['failed']<r['attempts']<=run.SPEC['levels'] and
            0.<r['seconds']<=run.SPEC['budget_seconds'] and
            all(len(bytes.fromhex(r[k]))==32 for k in ('private','policy','old')),'One signed tree')
    for k in ('market','physical','pricing'):
        require(tuple(r[k])==ARMS,'All four same-opening comparisons')
    for arm in ARMS:
        x = r['physical'][arm]
        require(0<=x['up']<=64-x['down']<=64 and 0<=x['used_not_down']<=x['up'] and
                0<=x['gate_down']<=x['up'] and 0<=x['plant_up']<=x['up'] and
                all(0<=z['strict']<=z['relaxed']<=x['both']<=64 and z['strict']<=z['affine']<=x['up']
                    for z in x['maps'].values()),'Joint inventory accounting')
        require(tuple(r['pricing'][arm])==support.MARKS,'Pricing under both marks')
        for v in r['pricing'][arm].values():
            y,w = v['january'],v['two_levels']
            for g in (y,w):
                require(0<=g['shift']<=1. and 0<=g['width']<=1. and len(g['single'])==2 and
                        0<=min(g['single'])<=max(g['single'])<=g['shift']+support.EPS and
                        (g['width']<=B+support.EPS)==g['possible']==(g['shift']<=support.EPS),
                        'Single and common pricing support')
            require(w['shift']<=y['shift']+support.EPS and
                    w['width']<=y['width']+support.EPS,'Nested weight relaxations')
            for path in v['paths'].values():
                require(0<=path['width']<np.inf and 0<=path['hits']<=64 and
                        (path['width']<=B+support.EPS)==(path['hits']>0),'Finite quote geometry')
        for d,n in zip(support.DAYS,(8,64),strict=True):
            for mark in support.MARKS:
                z = r['market'][arm][d][mark]
                require(z['n']==n and 0.<=z['energy']<np.inf and 0.<=z['common']<np.inf and
                        0<=z['six']<=z['four']<=z['physical']<=z['n'] and
                        z['six']<=z['quantity_plant_legs']<=min(z['physical'],z['legs']),
                        'No dropped address')
    z = r['subgroup']
    require(z['n']==r['physical']['common']['up'] and
            z['n']==z['up_gate']==z['up_flex']==z['lower_use']==z['lower_picked'] and
            all(z['monthly'][k]==z['n'] for k in ARMS) and
            abs(z['gate']-z['picked']-z['flex'])<=1.e-10 and
            abs(z['inflow']-z['gate']+z['used'])<=1.e-10 and z['gate']>0.>z['used'],
            'Within-policy changes and between-policy comparisons')
    prev = held = 0.
    for d in ('2026-01',*support.DAYS):
        a = r['change'][d]
        require(abs(a['gate_out']-a['ds']-a['picked'])<=1.e-10 and
                abs(a['gate_out']-a['use']-a['inflow'])<=1.e-10 and
                abs(a['inventory']-.99*held-a['inflow'])<=1.e-10 and
                abs(a['q']+.99*prev-a['plant_stock']-a['gate_out'])<=1.e-10,'Mean flow audit')
        prev,held = a['plant_stock'],a['inventory']
    require(r['decision']==gate(r['market']) and r['expand'] is False,'Stop after one comparison')
    return True


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    p.add_argument('--fresh',action='store_true')
    a = p.parse_args()
    if a.lab:
        out = summarize(a.lab)
    else:
        out = read(PUBLIC)
    verify(out)
    if a.publish:
        require(a.lab and not a.fresh and not PUBLIC.exists(),'Only the original archived pilot')
        write_json(PUBLIC,out)
    if not a.fresh:
        require(out==read(PUBLIC),'Unchanged receipts')
    else:
        require(a.lab,'New timing, same comparison and market checks')
        original = read(PUBLIC)
        verify(original)
        for k in ('pricing','market','physical','change','subgroup','decision'):
            require(out[k]==original[k],'Exact economic replication')
    print(out['id'],out['decision'],out['max_error'])
