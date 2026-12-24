"""Independent monthly joins, adjacent pairs and frozen-window checks for section 248."""
from copy import deepcopy
from math import log
from pathlib import Path
import re
import sys
import unittest

import numpy as np

from scripts.lc_evidence import reported_market as rm
from scripts.lc_evidence.record import VERIFY, digest, mapped, months, read, require, rows

LABELS = 'pq pi partial_ib_pq lag_qi qi ib pb sd_p sd_q sd_i sd_b'.split()
DATES = months('2024-05','2026-02')
CHANGES = dict(early=months('2024-06','2025-08'),late=months('2025-10','2026-02'),
               full=months('2024-06','2026-02'))
STARTS = (20,42,64,86)
GROUPS = ('first','fresh','reference')


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-10)


def moments(panel,keep):
    """Original indices determine every lag. The QR controls use the retained contemporaries."""
    p,q,i,b = np.asarray(panel)[list(keep)].T
    H = np.column_stack([np.ones(len(q)),p,q])
    U = np.linalg.qr(H)[0]
    w = np.stack([i,b])
    r,s = w-(w@U)@U.T
    pairs = [(panel[j][2],panel[j+1][1]) for j in keep if j+1 in keep]
    require(len(pairs)>=3,'Unsupported lag')
    def corr(x,y):
        a,c = np.asarray(x)-np.mean(x),np.asarray(y)-np.mean(y)
        return (a@c)/(np.linalg.norm(a)*np.linalg.norm(c))
    return [corr(p,q),corr(p,i),corr(r,s),corr(*zip(*pairs)),corr(q,i),corr(i,b),corr(p,b),
            *[np.sqrt(sum((u-u.mean())**2)/(len(u)-1)) for u in (p,q,i,b)]]


def omit(level):
    return [j for j,(old,new) in enumerate(zip(DATES,DATES[1:])) if level not in (old,new)]


class ReportedMarket(unittest.TestCase):
    def test_calendar(self):
        v = rm.validate(read(rm.OUT))
        plan = v['plan']
        self.assertEqual(plan['months'],DATES)
        self.assertEqual(plan['labels'],LABELS)
        self.assertEqual(plan['starts'],list(STARTS))
        self.assertEqual(plan['share'],.5)
        self.assertEqual(plan['primary'],'10_close')
        for k,dates in CHANGES.items():
            left,right = plan['spans'][k]
            self.assertEqual(DATES[1:][left:right],dates)
        clocks = {f'{i}_{q}' for i in range(1,15) for q in ('close','settlement')}
        self.assertEqual(set(v['flags']),clocks)
        self.assertEqual({k:x for k,x in v['flags'].items() if x},{'7_close':2,'7_settlement':2})
        self.assertEqual(v['market']['relaxed']['n'],len(clocks)*(1+len(DATES)))
        self.assertEqual(v['sim']['n'],len(GROUPS)*16*len(STARTS))
        self.assertEqual([LABELS[j] for j,u in enumerate(v['sim']['calendar_only']) if u is None],
                         ['lag_qi','qi','sd_q','sd_i'])
        for edit in (lambda a:a['market']['relaxed'].update(n=616),
                     lambda a:a['sim'].update(n=191),lambda a:a['flags'].update({'8_close':1})):
            t = deepcopy(v)
            edit(t)
            self.assertRaises(ValueError,rm.validate,t)

    def test_no_lag_bridge(self):
        x = np.random.default_rng(248).normal(size=(21,4))
        for date in DATES:
            keep = omit(date)
            self.assertEqual(len(keep),20 if date in (DATES[0],DATES[-1]) else 19)
            near(rm.statistics(x,keep),moments(x,keep))
        keep = omit('2025-09')
        self.assertNotIn(15,keep)
        self.assertNotIn(16,keep)
        # A compressed panel would put August stock next to November output.
        self.assertNotAlmostEqual(rm.statistics(x[keep])[3],moments(x,keep)[3])
        self.assertRaises(ValueError,rm.statistics,x,[0,2,4,6,8])


def load_table(folder,certificate,name):
    return rows(folder/name,read(certificate)['local_sha256'][name])


def real_quantities(base,night):
    # Verify the archive bridge by date. Do not use the chart proxy for a reported stock.
    a = load_table(base/'续期联合_20261223/市场核验B',rm.ls.early.OUT,'calendar.csv')
    early = mapped([r for r in a if r['slot']=='10'],'month')
    late = mapped(load_table(night/'后期核验A',rm.ls.late.OUT,'levels.csv'),'month')
    ledger = night/'调查扩展A/月度'
    reports = mapped(load_table(ledger,rm.se.OUT,'articles.csv'),'month')
    end = mapped(load_table(ledger,rm.se.OUT,'late.csv'),'month')
    require(list(early)==DATES[:17] and list(late)==list(end)==DATES[16:],'September bridge')
    original = read(rm.se.pc.REF)['monthly']
    extension = read(rm.se.REG)['monthly']
    levels,quantities,inventory = {},{},{}
    for t in DATES:
        r = reports[t]
        if t in early:
            z = original[t]
            source = base/'排产时点_20261220/库存口径/原件'/z['file']
            require(float(r['stock_mysteel'])==float(early[t]['mysteel']),'Early inventory')
        else:
            z = extension[t]
            source = night/'调查扩展A/原件'/z['file']
        require(r['sha256']==digest(source)==z['sha256'] and
                r['source_url']==z['url'] and r['published']==z['seen_label'] and
                r['published'][:7]>t,'Stated observation and posting')
        # Extract the dated stock statement, independent of the label in the source register.
        text = re.sub(r'<[^>]+>|\s+', '',source.read_text(encoding='utf8'))
        match = re.findall(r'(\d{4})年(\d{1,2})月，中国(?:冶炼)?厂家碳酸锂月度库存量为(\d+)吨',text)
        require(len(set(match))==1,'Article quantity')
        y,m,total = map(int,match[0])
        require(f'{y}-{m:02}'==t and total==float(r['stock_mysteel']),'Stock period')
        inventory[t] = total
        if t in late:
            require(end[t]==r and float(late[t]['q'])==sum(float(late[t][k]) for k in
                    ('sc','mica','salt')),'Production and survey extension')
        if t in early and t in late:
            require(early[t]['day']==late[t]['day'] and all(float(early[t][k])==float(late[t][k])
                    for k in ('spot','close','settle','q','cpi')),'Overlap levels')
        levels[t] = early[t] if t in early else late[t]
        quantities[t] = float(levels[t]['q'])
    return levels,quantities,inventory


def price_panels(base,night,v):
    levels,qty,stock = real_quantities(base,night)
    prices = load_table(night/'报价时点E',rm.qc.OUT,'links.csv')
    links = {(r['month'],int(r['key']),r['quote']):r for r in prices
             if r['kind']=='rank' and r['month'] in DATES[1:] and int(r['key'])<=14}
    require(len(links)==28*21,'All observed months')
    # Use the source day set and the matching LC contract, not a rolling price series.
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    raw,days,_ = rm.ls.late.sources(home)
    cal = {t:[k for k in days if k[:7]==t] for t in DATES}
    workbook = base.parents[1]/'IC-DSGE/data/【东吴电新数据库】锂电池材料价格周报-20260612.xlsx'
    spot = rm.ls.late.spot_book(workbook)
    cpi = {t:float(levels[t]['cpi']) for t in DATES}
    codes = dict(zip(DATES,['LC'+t[2:].replace('-','') for t in months('2024-06','2026-03')],
                     strict=True))
    for t,z in levels.items():
        day = cal[t][9]
        require(day==z['day'] and codes[t]==z['contract'] and float(z['spot'])==spot[day] and
                float(z['close'])==float(raw[codes[t],day]['c']) and
                float(z['settle'])==float(raw[codes[t],day]['s']),'Tenth day')
    fields = {}
    for rank in range(1,15):
        for quote,col in [('close','c'),('settlement','s')]:
            key = f'{rank}_{quote}'
            panel,flags = [],[]
            for p,t in zip(DATES,DATES[1:]):
                a,b = cal[p][rank-1],cal[t][rank-1]
                row = links.pop((t,rank,quote))
                require(row['current']==b and row['previous']==a and row['contract']==codes[t],
                        'Ordered same-session keys')
                x,y = raw[codes[t],a],raw[codes[t],b]
                ok = all(float(u['l'])<=float(u['s'])<=float(u['h']) for u in (x,y))
                require(str(ok)==row['range_ok'],'Settlement range')
                if not ok:
                    flags.append(t)
                near([float(row[k]) for k in ('spot','old_spot','future','old_future','inflation')],
                     [log(spot[b]),log(spot[a]),log(float(y[col])),log(float(x[col])),log(cpi[t]/cpi[p])])
                panel.append([log((spot[b]/cpi[t])/(spot[a]/cpi[p])),log(qty[t]/qty[p]),
                              log(stock[t]/stock[p]),log(float(y[col])/spot[b])])
            require(flags==(['2025-08','2025-09'] if rank==7 else []) and
                    v['flags'][key]==len(flags),'Retain flagged links')
            fields[key] = panel
    require(not links,'Unexpected market rows')
    return fields


def verify_market(v,folder,fields):
    def check_range(meta,values):
        mat = np.array(values)
        near(mat.min(0),meta['low'])
        near(mat.max(0),meta['high'])
        if 'positive' in meta:
            near((mat>0).sum(0),meta['positive'])
        return mat
    raw = rows(folder/'clocks.csv',v['local_sha256']['clocks.csv'])
    table = {(r['period'],r['clock']):[float(r[k]) for k in LABELS] for r in raw}
    require(len(table)==len(raw)==84,'Every period/clock pair')
    summary = v['market']
    original,relaxed,primary = [],[],[]
    for name,dates in CHANGES.items():
        indices = [DATES.index(t)-1 for t in dates]
        block = {}
        for key,panel in fields.items():
            m = moments(panel,indices)
            near(m,table.pop((name,key)))
            block[key] = m
            if name=='full':
                original.append(m)
                relaxed.append(m)
                for drop in DATES:
                    w = moments(panel,omit(drop))
                    relaxed.append(w)
                    if key=='10_close':
                        primary.append(w)
        require(summary[name]['n']==len(indices),'Window length')
        near(summary[name]['primary'],block['10_close'])
        check_range(summary[name],list(block.values()))
    require(not table and len(relaxed)==summary['relaxed']['n']==644,'All calendar and endpoint cases')
    clean = [moments(x,range(21)) for tag,x in fields.items() if tag.split('_')[0]!='7']
    require(len(clean)==summary['without7']['n']==26,'Separate calendar diagnostic')
    check_range(summary['without7'],clean)
    check_range(v['omit'],primary)
    expanded = check_range(summary['relaxed'],relaxed)
    return np.array(original),expanded


def simulation(night,folder,v,original,expanded):
    # At most thirty small archive blocks, without loading a policy or invoking a solver.
    path = night/'交互A/ratio_paths/s4_separate'
    archive = read(VERIFY/'lc_evidence_joint_comparison_ratio_20261225.json')
    designs = mapped(archive['cases'],'design')
    require(set(designs)==set(GROUPS),'All three cohorts')
    raw = rows(folder/'matched.csv',v['local_sha256']['matched.csv'])
    table = {(r['group'],int(r['t']),int(r['path'])):[float(r[k]) for k in LABELS] for r in raw}
    require(len(raw)==len(table)==192,'Exactly one row per window')
    predicted = []
    for name in GROUPS:
        c = designs[name]
        root = path/name
        audit = root/'audit.json'
        require(digest(audit)==c['archive'] and c['s']==4 and c['label']=='separate'
                and c['points']==1920 and c['paths']==16,'Signed simulation archive')
        rec = read(audit)
        require(rec['meta']['design']==name and rec['meta']['policy']==c['policy'] and
                [r['time'] for r in rec['blocks']]==list(range(0,120,12)),'Source windows')
        packets = []
        for r in rec['blocks']:
            source = root/f"t{r['time']}.npz"
            require(digest(source)==r['sha'],'Frozen block')
            with np.load(source,allow_pickle=False) as z:
                require(z['passed'].shape==(12,16) and z['passed'].all() and r['failures']==0,
                        'No skipped failures')
                stock = (z['inv']+z['physical'])/2
                packets.append(np.stack([z['spot'],z['q'],stock,z['forward']],axis=-1))
        full = np.concatenate(packets)
        require(full.shape==(120,16,4) and np.isfinite(full).all() and (full>0).all(),'Levels')
        for j in range(16):
            # Difference the entire path first. The spread belongs to the right endpoint.
            p,q,i,f = full[:,j].T
            h = np.log(full[1:,j,:3]/full[:-1,j,:3])
            panel = np.column_stack([h,np.log(f[1:]/p[1:])])
            for t in STARTS:
                result = moments(panel,range(t,t+21))
                near(result,table.pop((name,t,j)))
                predicted.append(result)
    m = v['sim']
    require(not table and len(predicted)==m['n']==192,'Complete path support')
    data = np.array(predicted)
    near([data.min(0),data.max(0),np.median(data,axis=0)],[m[k] for k in ('minimum','maximum','median')])
    same = np.sign(data)==np.sign(v['market']['full']['primary'])
    hits = (data>=expanded.min(0))&(data<=expanded.max(0))
    near(same.sum(0),m['same_sign'])
    near(hits.sum(0),m['within'])
    require(m['joint_sign']==sum(all(x[:4]) for x in same) and
            m['joint']==sum(all(x[:4]) for x in hits) and
            m['dispersion']==sum(all(x[7:]) for x in hits),'Joint coverage')
    for j,col in enumerate(original.T):
        count = None if max(col)==min(col) else sum(min(col)<=x<=max(col) for x in data[:,j])
        require(count==m['calendar_only'][j],'Calendar-only support '+LABELS[j])


def local(base,night):
    folder = night/'公告市场C'
    result = rm.validate(read(folder/'audit.json'))
    require(result==read(rm.OUT),'Published summary')
    data = price_panels(base,night,result)
    baseline,expanded = verify_market(result,folder,data)
    simulation(night,folder,result,baseline,expanded)
    print('Verified 22 monthly stocks, 588 price links, 84 calendar periods, 644 sensitivities, '
          '192 archived simulation windows and every contemporaneous partial correlation.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
