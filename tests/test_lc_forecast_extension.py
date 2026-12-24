"""Portable invariants plus an independent replay from the dated HTML archive."""
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import re
import sys
import unittest

from scripts.lc_evidence import forecast_extension as fx
from scripts.lc_evidence.record import digest, mapped, read, require, rows


class ForecastExtension(unittest.TestCase):

    def test_certificate(self):
        info = fx.validate(read(fx.OUT))
        self.assertEqual(len(info['target']),10)
        self.assertEqual(sum(info['counts'].values()),26)
        self.assertEqual(info['actual_in_month'],['2025-12','2026-01','2026-03'])
        self.assertEqual(info['pre_month'],['2026-01','2026-02','2026-04'])
        self.assertEqual(info['posting_dates']['2025-09'][0],'2025-09-04 17:04')
        self.assertEqual(info['posting_dates']['2026-06'][1],'2026-07-05 00:11')

    def test_mutations(self):
        for key,value in [('selected',{'2025-08':'202508c'}),('plan_incompatible',[]),
                          ('posting_dates',{}),('overlap_disagreements',['2025-09']),
                          ('actual_incompatible',[]),('version_disagreements',['d2605'])]:
            with self.subTest(key=key),self.assertRaises((KeyError,ValueError)):
                fx.validate({**read(fx.OUT),key:value})

    def test_synthetic_inputs(self):
        actual = '2001年12月调研产量为2.00万吨，环比上涨0.20%'
        plan = '2002年1月调研国内排产为1.9万吨，环比下降5.0%'
        obs = fx.decode(actual+plan)
        self.assertEqual(obs['plan_half_t']/obs['actual_half_t'],10)
        self.assertEqual(obs['planned_pct'],Decimal('-5'))
        self.assertEqual(obs['plan_month'],'2002-01')
        for bad in (actual,plan+actual,actual+actual,actual+plan+plan,
                    actual+plan.replace('1月','2月'),actual+plan.replace('国内排产','预计')):
            with self.assertRaises(ValueError):
                fx.decode(bad)

    def test_rounding(self):
        self.assertTrue(fx.compatible(1000,1,900,5,-10,.05))
        self.assertFalse(fx.compatible(1000,1,900,5,10,.05))
        with self.assertRaises(ValueError):
            fx.compatible(1,2,900,5,-10,.05)

    def test_later_revision_not_used(self):
        def sample(t):
            return dict(month=t,series='survey',reported=t+'-28 16:30',
                        **dict.fromkeys(fx.FIELDS,1))
        early = [sample(t) for t in fx.LEVELS]
        t = fx.LEVELS[2]
        later = dict(early[2],reported=t+'-28 17:30',planned_t=2)
        chosen,versions,_ = fx.vintages([later]+early)
        self.assertEqual(chosen[t]['planned_t'],1)
        self.assertEqual([v['difference'] for v in versions if not v['selected']],['planned_t'])
        with self.assertRaises(ValueError):
            fx.vintages([dict(later,reported=early[2]['reported'])]+early)


def independent(meta,path):
    from lxml import html
    require(digest(path)==meta['sha256'],'Raw fingerprint')
    tree = html.fromstring(path.read_bytes())
    raw = tree.text_content()
    require(meta['reported'] in ' '.join(raw.split()),'Time in article')
    text = ''.join(''.join(p.text_content() for p in tree.xpath(
        '//*[@id="article-content" or @id="text"]//p')).split())
    day = date.fromisoformat(meta['month']+'-01')
    next_day = (day+timedelta(days=32)).replace(day=1)
    out = dict(month=meta['month'],plan_month=next_day.isoformat()[:7])
    for d,desc,q,r in ((day,'调研产量','actual','actual'),
                       (next_day,'(?:调研国内排产|排产)','planned','plan')):
        label = f'{d.year}年{d.month}月'
        found = re.findall(label+'(?:国内碳酸锂)?'+desc+r'为([\d.]+)万吨，环比(.{2})([\d.]+)%',text)
        require(len(found)==1,'Unique printed pair')
        qty,verb,pct = found[0]
        sign = {'上涨':1,'增长':1,'上升':1,'下降':-1,'下跌':-1}[verb]
        out[q+'_t'] = F(qty)*10000
        out[q+'_pct'] = sign*F(pct)
        out[r+'_half_t'] = F(5000,10**len(qty.split('.')[1]))
        out[r+'_half_pp'] = F(1,2*10**len(pct.split('.')[1]))
    return out


def local(base,src,out):
    info = fx.validate(read(fx.OUT))
    require(info==read(out/'audit.json'),'Certificate')
    tables = [rows(out/f,info['local_sha256'][f]) for f in fx.TABLES]
    panel,archive,bridge = tables
    reg = read(fx.REG)['articles']
    groups = {}
    old = base/'生产决策_20261220/Mysteel'
    require(set(mapped(archive,'code'))==set(reg),'Complete release inventory')
    for release in archive:
        key = release['code']
        entry = reg[key]
        folder = src if entry['archive']=='extension' else old/'原件'
        values = independent(entry,folder/entry['file'])
        require(all(release[k]==entry[k] for k in ('month','sha256','source_url','reported','series'))
                and values['plan_month']==release['plan_month'] and
                all(values[k]==F(release[k]) for k in fx.FIELDS),'Independent quantities '+key)
        groups.setdefault(release['month'],[]).append(release)
    selected = {}
    for t,g in groups.items():
        earliest = min(g,key=lambda x:x['reported'])
        require([x for x in g if x['selected']=='True']==[earliest] and
                earliest['code']==info['selected'][t] and all(not x['difference'] for x in g)
                and all(all(F(x[k])==F(earliest[k]) for k in fx.FIELDS) for x in g),'First report '+t)
        selected[t] = earliest
    require([x['month'] for x in panel]==info['coverage'],'Monthly continuity')
    for x in panel:
        t = x['month']
        p = (date.fromisoformat(t+'-01')-timedelta(days=1)).isoformat()[:7]
        for row,keys,prefix in ((selected[p],('planned_t','planned_pct','plan_half_t','plan_half_pp'),'plan'),
                                (selected[t],('actual_t','actual_pct','actual_half_t','actual_half_pp'),'actual')):
            require(all(F(x[k])==F(row[k]) for k in keys) and row['code']==x[prefix+'_code'],
                    'Ordered match '+t)
            cols = ('plan_reported','plan_url','plan_sha256') if prefix=='plan' else (
                'reported','source_url','sha256')
            require([x[k] for k in cols]==[row[k] for k in ('reported','source_url','sha256')],
                    'Source chain '+t)
            q,change,h,rh = [F(x[k]) for k in keys]
            prior,ph = F(x['prior_t']),F(x['prior_half_t'])
            require(prior==F(selected[p]['actual_t']) and ph==F(selected[p]['actual_half_t']),
                    'Lag level '+t)
            low,high = 100*((q-h)/(prior+ph)-1),100*((q+h)/(prior-ph)-1)
            match = (change+rh>=low and change-rh<=high)
            flag = 'plan_rate_compatible' if prefix=='plan' else 'level_rate_compatible'
            released = 'plan_incompatible' if prefix=='plan' else 'actual_incompatible'
            require(x[flag]==str(match) and match==(t not in info[released]),'Range '+t)
    previous = mapped(rows(old/'monthly.csv',read(fx.OLD)['private_sha256']['monthly.csv']),'month')
    require([x['month'] for x in bridge]==info['bridge'],'Bridge months')
    for record,x in zip(bridge,panel[:2],strict=True):
        prior = previous[x['month']]
        require(all(F(prior[k])==F(x[k]) for k in ['prior_t',*fx.FIELDS]) and
                (record['old_reported'],record['old_plan'])==(prior['reported'],prior['plan_reported']) and
                (record['new_reported'],record['new_plan'])==(x['reported'],x['plan_reported']),'Bridge')
    print(f'Validated {len(archive)} releases, {len(panel)} monthly pairs, {len(bridge)} overlaps.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
