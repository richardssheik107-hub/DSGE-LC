"""Independent replay of the publication clocks, nominal controls and deletion sets."""
from copy import deepcopy
from datetime import date, timedelta
from math import fsum, log, sqrt
from pathlib import Path
import sys
import unittest

from scripts.lc_evidence import available_stocks as av
from scripts.lc_evidence.record import close, mapped, months, read, require, rows

WINDOWS = dict(early=months('2024-07','2025-08'),primary=months('2025-09','2026-06'))
TAGS = WINDOWS['early']+WINDOWS['primary']
CLOCKS = ('prior','stamp','date','fixed')
MODES = ('raw','close','settlement')
KEYS = ('plan_change','base_effect','execution','forecast','total')


def lag(t):
    return (date.fromisoformat(t+'-01')-timedelta(days=1)).isoformat()[:7]


def timing():
    """Use the original article metadata without reading the joined month table."""
    old = read(av.ex.fe.OLD)['sources']
    new = read(av.ex.fe.REG)['articles']
    plans = {t:min(r['reported'] for r in old+list(new.values()) if r['month']==lag(t))
             for t in TAGS}
    a,b,c = [read(f)['monthly'] for f in (av.ex.se.pc.REF,av.ex.se.REG,av.ex.sf.REG)]
    feb = '2026-02'
    require(set(b)&set(c)=={feb} and b[feb]['seen_label']==c[feb]['seen_label']
            and b[feb]['url']==c[feb]['url'],'Two captures of one issue')
    stamps = {m:r['seen_label'] for m,r in {**a,**b,**c}.items()}
    require(sorted(stamps)==months('2024-01','2026-06'),'Continuous survey')
    return plans,stamps


def available(t,rule,plans,stamps):
    plan = plans[t]
    prior = lag(t)
    if rule=='prior':
        end = prior
    elif rule=='fixed':
        end = lag(prior)
        if max(stamps[end],stamps[lag(end)])>=plan:
            return None
    else:
        limit = 10 if rule=='date' else 16
        ready = sorted((m for m in stamps if m<t and stamps[m][:limit]<plan[:limit]),reverse=True)
        if len(ready)<2 or lag(ready[0])!=ready[1]:
            return None
        end = ready[0]
    start = lag(end)
    return dict(first=start,last=end,asof=max(stamps[start],stamps[end]),
                age=len(months(end,t))-1)


def calendar():
    plan,stamps = timing()
    return {(t,c):available(t,c,plan,stamps) for t in TAGS for c in CLOCKS}


def cuts(tab,mode,target):
    support = {}
    for t,r in tab.items():
        used = {t,lag(t),r['first'],r['last']}
        if mode!='raw':
            used.add(lag(lag(t)))
        support[t] = {t} if target else used
    return {m:[t for t in tab if m not in support[t]]
            for m in sorted(set().union(*support.values()))}


def check_identity(d):
    require(set(d)==set(KEYS),'All terms')
    close(d['total'],d['forecast']+d['execution'],1.e-12)
    close(d['forecast'],d['plan_change']+d['base_effect'],1.e-12)


def public(v):
    av.validate(v)
    clock = calendar()
    require(set(v['local_sha256'])=={'release_pairs.csv'},'Ledger receipt')
    for label,tags in WINDOWS.items():
        window = v['windows'][label]
        require(set(window)==set(CLOCKS),'All clocks')
        for c in CLOCKS:
            row = window[c]
            tab = {t:clock[t,c] for t in tags if clock[t,c]}
            ages = [r['age'] for r in tab.values()]
            require(row['ages']==ages and row['older']==sum(j>=2 for j in ages)
                    and row['reused']==len(tab)-len({(a['first'],a['last']) for a in tab.values()})
                    and row['missing']==[t for t in tags if t not in tab],'Timing and exclusions')
            for mode in MODES:
                score = row['scores'][mode]
                check_identity(score['full'])
                check_identity(row['same_subset'][mode])
                if len(tab)==len(tags):
                    require(row['same_subset'][mode]==window['prior']['scores'][mode]['full'],
                            'Matched prior sample')
                for key in ('target','source'):
                    q = score[key]
                    sizes = [len(s) for s in cuts(tab,mode,key=='target').values()]
                    require(q['total']==len(sizes) and q['smallest']==min(sizes)
                            and q['defined']==sum(n>=(4 if mode=='raw' else 8) for n in sizes)
                            and set(q['ranges'])==set(KEYS)
                            and all(a<=b for a,b in q['ranges'].values()),'Deletion eligibility')
    require(v['windows']['primary']['stamp']==v['windows']['primary']['date'],'Primary clocks')


class AvailableStockTests(unittest.TestCase):
    def test_record(self):
        public(read(av.OUT))

    def test_release_dates(self):
        z = calendar()
        self.assertEqual([t for t in TAGS if z[t,'stamp']!=z[t,'date']],['2025-02'])
        self.assertEqual(z['2025-02','stamp']['last'],'2025-01')
        self.assertEqual(z['2025-02','date']['last'],'2024-12')
        for key in ('first','last','asof'):
            self.assertEqual(z['2026-02','stamp'][key],z['2026-03','stamp'][key])
        self.assertEqual(z['2026-03','stamp']['age'],3)
        self.assertEqual(z['2026-03','stamp']['last'],'2025-12')
        self.assertEqual([t for t in TAGS if z[t,'fixed'] is None],['2026-03'])

    def test_empty_or_discontinuous(self):
        t,p = '2026-04','2026-04-03 11:31'
        raw = {'2026-01':'2026-02-03 00:01','2026-03':'2026-04-03 10:00'}
        for c in ('stamp','date'):
            self.assertIsNone(available(t,c,{t:p},raw))
            self.assertIsNone(av.latest({k:dict(published=v) for k,v in raw.items()},t,p,c))

    def test_mutations(self):
        for key in ('age','repeat','clock','outcome','omission'):
            info = deepcopy(read(av.OUT))
            r = info['windows']['early']['stamp']
            if key=='age':
                r['ages'][0] += 1
            if key=='repeat':
                r['reused'] += 1
            if key=='clock':
                r['older'] += 1
            if key=='outcome':
                r['scores']['close']['full']['forecast'] += .1
            if key=='omission':
                r['scores']['settlement']['source']['defined'] -= 1
            with self.subTest(key=key),self.assertRaises(ValueError):
                public(info)



def numeric(a,b):
    close(float(a),float(b),2.e-11)


def scores(tab,tags,mode):
    """Scalar projections on the mean and two orthogonalized price controls."""
    if len(tags)<(4 if mode=='raw' else 8):
        return None
    def dot(x,y):
        return fsum(a*b for a,b in zip(x,y,strict=True))
    controls = []
    def resid(k):
        seq = [tab[t][k] for t in tags]
        avg = fsum(seq)/len(tags)
        res = [y-avg for y in seq]
        for x in controls:
            coeff = dot(x,res)/dot(x,x)
            res = [y-coeff*u for y,u in zip(res,x,strict=True)]
        return res
    if mode!='raw':
        controls.append(resid(mode+'_basis'))
        controls.append(resid('nominal'))
    stock,output = resid('x'),resid('total')
    scale = sqrt(dot(stock,stock)*dot(output,output))
    return {k:dot(stock,resid(k))/scale for k in KEYS}


def match(actual,expected):
    require(actual.keys()==expected.keys(),'Numeric fields')
    for k,x in expected.items():
        numeric(actual[k],x)


def source(night,src,terms):
    ex = av.ex
    history = mapped(rows(src/'history.csv',read(ex.OUT)['local_sha256']['history.csv']),'month')
    earlier = mapped(rows(terms/'terms.csv',read(av.pl.OUT)['local_sha256']['terms.csv']),'month')
    require(list(history)==list(earlier)==TAGS,'All targets')
    old = mapped(rows(night.parent/'生产决策_20261220/Mysteel/monthly.csv',
                      read(ex.fe.OLD)['private_sha256']['monthly.csv']),'month')
    new = mapped(rows(night/'排产延续A/核验/monthly.csv',
                      read(ex.fe.OUT)['local_sha256']['monthly.csv']),'month')
    for shared in ('2025-08','2025-09'):
        for k in ('planned_t','actual_t'):
            numeric(old[shared][k],new[shared][k])
    production = {**old,**new}
    prices = rows(night/'报价时点E/links.csv',read(ex.qc.OUT)['local_sha256']['links.csv'])
    by_quote = {q:mapped([r for r in prices if r['kind']=='rank' and r['key']=='10' and
                          r['quote']==q],'month') for q in MODES[1:]}
    seals,stamps = timing()
    table = {}
    for path,module in [(night/'调查扩展A/月度/articles.csv',ex.se),(night/'调查延续A/月度/late.csv',ex.sf)]:
        for z in rows(path,read(module.OUT)['local_sha256'][path.name]):
            month,qty = z['month'],int(z['stock_mysteel'])
            require(z['published']==stamps[month] and
                    (month not in table or (month=='2026-02' and table[month]==qty)),'Survey issue')
            table[month] = qty
    records = {}
    for t in TAGS:
        u = lag(t)
        r = history[t]
        require(seals[t]==production[t]['plan_reported']==r['plan_release'],'Production date')
        q,f,b,g = [int(float(production[k][field])) for k in (t,u)
                   for field in ('actual_t','planned_t')]
        core = dict(y=(q-b)/b,f=(f-b)/b,miss=(q-f)/b,plan_to_plan=log(f)-log(g),
                    remove_last_miss=log(g)-log(b),current_miss=log(q)-log(f))
        for mode,lookup in by_quote.items():
            a = lookup[u]
            require(a['previous'][:7]==lag(u) and a['current'][:7]==u and
                    a['current']==r[mode+'_date']<seals[t][:10],'Quotations before forecast')
            raw = float(a['spot'])-float(a['old_spot'])
            if 'nominal' in core:
                numeric(raw,core['nominal'])
            core.update(nominal=raw)
            core[mode+'_basis'] = float(a['future'])-float(a['spot'])
        for name,value in core.items():
            numeric(value,earlier[t][name])
            if name in r:
                numeric(value,r[name])
        for clock in CLOCKS:
            d = available(t,clock,seals,stamps)
            if d:
                i,j = table[d['last']],table[d['first']]
                d['x'] = (i-j)/j
                if clock=='prior':
                    numeric(d['x'],r['x'])
                    numeric(d['x'],earlier[t]['x'])
            else:
                d = dict(first='',last='',asof='',age='',x='')
            records[t,clock] = dict(month=t,clock=clock,plan_date=seals[t],**core,**d)
    return records


def local(night,src,terms,out):
    record = read(av.OUT)
    public(record)
    require(record==read(out/'audit.json'),'Stored certificate')
    panel = source(night,src,terms)
    csv = rows(out/'release_pairs.csv',record['local_sha256']['release_pairs.csv'])
    require([(r['month'],r['clock']) for r in csv]==list(panel),'All release pairs')
    for row in csv:
        z = panel[row['month'],row['clock']]
        require(z.keys()==row.keys(),'Archive fields')
        for key,value in z.items():
            if isinstance(value,str):
                require(row[key]==value,'Calendar '+key)
            else:
                numeric(row[key],value)
        z.update(plan_change=z['plan_to_plan'],base_effect=z['remove_last_miss'],
                 execution=z['current_miss'],forecast=log(1+z['f']),total=log(1+z['y']))
    attempted,completed = 0,0
    for label,dates in WINDOWS.items():
        for clock in CLOCKS:
            report = record['windows'][label][clock]
            tab = {t:panel[t,clock] for t in dates if panel[t,clock]['last']}
            for mode in MODES:
                match(report['same_subset'][mode],scores({t:panel[t,'prior'] for t in tab},tab,mode))
                case = report['scores'][mode]
                match(case['full'],scores(tab,tab,mode))
                for kind in ('target','source'):
                    samples = cuts(tab,mode,kind=='target')
                    trials = {t:scores(tab,s,mode) for t,s in samples.items()}
                    valid = {k:r for k,r in trials.items() if r is not None}
                    require(case[kind]['defined']==len(valid),'All admissible deletions')
                    attempted += len(trials)
                    completed += len(valid)
                    for k in KEYS:
                        low,high = case[kind]['ranges'][k]
                        lo,hi = [method(valid,key=lambda t:valid[t][k]) for method in (min,max)]
                        numeric(low,valid[lo][k])
                        numeric(high,valid[hi][k])
                        if clock=='stamp' and k in ('plan_change','execution'):
                            print(label,mode,kind,k,lo,round(low,5),hi,round(high,5))
    print('Validated',len(panel),'rows,',completed,'of',attempted,'deletions supported.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
