"""Portable checks plus an explicit private-file reconstruction of the dated panel."""
from math import log
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_market as em
from scripts.lc_evidence.record import close, mapped, months, read, require, rows


class Market(unittest.TestCase):
    def test_release_chain(self):
        steel = {'2024-01':dict(stock_mysteel=7,published='2024-02-20 09:00'),
                 '2024-02':dict(stock_mysteel=9,published='2024-03-11 09:45'),
                 '2024-03':dict(stock_mysteel=8,published='2024-03-09 11:00')}
        delta = em.src.stock_changes(steel)
        self.assertEqual(delta['2024-03']['published'],'2024-03-11 09:45')
        with self.assertRaises(ValueError):
            em.src.asof(delta,'2024-03-11')
        self.assertAlmostEqual(em.src.asof(delta,'2024-03-12')['di'],log(8/9))

    def test_short_or_degenerate_control(self):
        with self.assertRaises(ValueError):
            em.correlation([1,3,2,5],[2,4,1,6],[[3,5,8,2]])
        x = np.arange(7)
        with self.assertRaises(ValueError):
            em.correlation(x,x*x,[x,x])
        with self.assertRaises(ValueError):
            em.correlation(x,x*x,[x])
        self.assertAlmostEqual(em.correlation(x*x,-x*x+3*x,[x]),-1.)

    def test_omission_does_not_move_page(self):
        table = [dict(month='2024-06',pre_day_month='2024-04'),
                 dict(month='2024-07',pre_day_month='2024-05',open_month='2024-04')]
        self.assertEqual(em.dependencies(table,1,'open_di'),{'2024-03','2024-04','2024-06','2024-07'})
        self.assertEqual(em.dependencies(table,1,'pre_day_change'),
                         {'2024-04','2024-05','2024-06','2024-07'})

    def test_archive_and_seen_blocks(self):
        v = em.validate(read(em.OUT))
        self.assertEqual(v['units'],[26,348,380,3080])
        self.assertEqual(v['chronology']['10']['prior']['lag'],16)
        self.assertEqual(v['chronology']['10']['followup']['lag'],3)
        self.assertEqual(v['chronology']['7']['prior']['settle_flags'],1)
        self.assertEqual(v['chronology']['7']['prior']['link_flags'],2)
        self.assertTrue(all('expost' not in x for x in v['profile']['followup'].values()))
        self.assertTrue(all(r['expost']['span'][0]<0<r['expost']['span'][1]
                            for r in v['profile']['prior'].values()))


def source_values(base,night,market,book):
    from scripts.lc_evidence import output_scope as os
    rm = em.src.rm
    def signed(module,path):
        return rows(path,read(module.OUT)['local_sha256'][path.name])
    x = signed(rm.qc,night/'报价时点E/links.csv')
    links = {(int(r['key']),r['month'],r['quote']):r for r in x if r['kind']=='rank'}
    cpi = mapped(rows(em.src.quote.lo.CHAIN),'month')
    steel = signed(rm.se,night/'调查扩展A/月度/articles.csv')
    steel += signed(em.src.rf.plant,night/'调查延续A/月度/late.csv')[1:]
    smm = mapped(signed(rm.se,night/'调查扩展A/月度/weekly_last.csv'),'month')
    _,_,_,rates,_ = os.load(base,night)
    first = mapped(os.costs.panel(base),'month')['2024-05']
    route = np.vstack([[float(first[k+'_t']) for k in ('sc','mica','salt','recycle')],rates])
    _,_,_,_,prices = em.src.quote.inputs(base,book)
    by_rank = {}
    for rank in range(1,15):
        v = [r for r in market if int(r['rank'])==rank]
        end = '2026-06' if rank<=10 else '2026-02'
        require([r['month'] for r in v]==months('2024-05',end),'Aligned months')
        by_rank[rank] = v
        for j,r in enumerate(v):
            t = r['month']
            require(r['block']==('prior' if j<22 else 'followup') and
                    t==steel[j+4]['month']==r['day'][:7] and
                    r['contract']=='LC'+str(np.datetime64(t,'M')+1)[2:].replace('-',''),'Calendar')
            require([float(r[k]) for k in ('sc','mica','salt','recycle')]==list(route[j]) and
                    float(r['q'])==sum(route[j,:3]),'Three-route ledger')
            bar = prices[r['contract'],r['day']]
            require([int(r[k]) for k in ('close','settle')]==[int(float(bar[k])) for k in 'cs'] and
                    (r['settle_in_range']=='True')==(float(bar['l'])<=float(bar['s'])<=float(bar['h'])),
                    'Contract quotes')
            for label,dest in [('close','basis'),('settlement','basis_settle')]:
                key = 'settle' if label=='settlement' else label
                close(float(r[dest]),log(float(r[key]))-log(float(r['spot'])),1.e-12)
                record = links[rank,t if j else v[1]['month'],label]
                close(log(float(r['spot'])),float(record['spot' if j else 'old_spot']),1.e-12)
                if j:
                    close(log(float(r[key])),float(record['future']),1.e-12)
                    require(r['link_in_range']==record['range_ok'],'Link flag')
            close(float(r['cpi']),float(cpi[t]['cpi_chain_2020_01']),2.e-10)
            orig = steel[j+4]
            require(orig['published']==r['published'] and orig['source_url']==r['stock_url']
                    and orig['sha256']==r['stock_sha256'] and float(orig['stock_mysteel'])==float(r['mysteel']),
                    'Stock pages')
            if t in smm:
                require(r['smm_label']==smm[t]['date'] and r['smm']==smm[t]['stock_smm'],'SMM month')
                if j:
                    close(float(r['smm_di']),log(float(r['smm'])/float(v[j-1]['smm'])),1.e-12)
            else:
                require(not (r['smm'] or r['smm_di'] or r['smm_label']),'No chart fill')
            for name,cutoff in [('open',t+'-01'),('pre_day',r['day']),('lag',None)]:
                k = j+3
                if cutoff:
                    while steel[k]['published'][:10]>=cutoff or steel[k-1]['published'][:10]>=cutoff:
                        k -= 1
                        require(k>0,'Prior disclosure')
                    require(steel[k]['month']==r[name+'_month'] and
                            float(steel[k]['stock_mysteel'])==float(r[name+'_mysteel']),'Latest')
                stamp = max(steel[k-1]['published'],steel[k]['published'])
                require(stamp==r[name+'_published'],'Time')
                close(float(r[name+'_di']),log(float(steel[k]['stock_mysteel'])/
                                              float(steel[k-1]['stock_mysteel'])),1.e-12)
            require((r['lag_before_day']=='True')==(r['lag_published'][:10]<r['day']),'Availability')
            if j:
                for f,target in [('spot','dp_nominal'),('q','dq'),('mysteel','di'),
                                 ('pre_day_mysteel','pre_day_change')]:
                    close(float(r[target]),log(float(r[f]))-log(float(v[j-1][f])),1.e-12)
                close(float(r['dp']),float(r['dp_nominal'])-log(float(r['cpi'])/float(v[j-1]['cpi'])),1.e-12)
            else:
                require(all(not r[f] for f in ('dp_nominal','dq','di','dp','pre_day_change')),
                        'No artificial first difference')
    return by_rank


def verify_statistic(line,table):
    k,block = line['stock'],line['block']
    ix = {'prior':range(1,22),'lead_check':range(1,21),'source_check':range(1,17),
          'followup':range(22,26)}[block]
    omit = line['omit']
    vectors = []
    for j in ix:
        row,prev = table[j],table[j-1]
        if omit:
            hit = [prev['month'],row['month']]
            if k=='pre_day_change':
                hit.extend([prev['pre_day_month'],row['pre_day_month']])
            elif k!='di':
                m = prev['month'] if k=='lag_di' else row[k[:-3]+'_month']
                hit.extend([m,str(np.datetime64(m,'M')-1)])
            if omit in hit:
                continue
        x = table[j+1]['di'] if k=='lead_di' else row[k]
        quote = row['basis' if line['quote']=='close' else 'basis_settle']
        vectors.append([x,quote,row['dp_nominal'],row['dp'],row['dq']])
    a = np.asarray(vectors,dtype=float)
    require(len(a)==int(line['n']),'Support count')
    for control,cols in [('simple',[]),('nominal',[2]),('expost',[3,4])]:
        if len(a)==4 and cols:
            require(not line[control],'Four changes excluded from partial')
            continue
        X = np.column_stack([np.ones(len(a)),a[:,cols]])
        e = a[:,:2]-X@np.linalg.lstsq(X,a[:,:2],rcond=None)[0]
        close(float(line[control]),float(np.corrcoef(e.T)[0,1]),1.e-12)


def local(base,book,out):
    report = em.validate(read(em.OUT))
    archive = read(out/'audit.json')
    if archive != report:
        # Before adding the exact-rank guard the four data files and all statistics were identical.
        previous = dict(report['sha256_lf'])
        previous['scripts/lc_evidence/emp_market.py'] = ('bd20df253dec727621dda3ad733b3c65'
                                                         'fcfd2c6ee3cbbc846be5b0aba0c52dee')
        require(archive==dict(report,sha256_lf=previous),'Original or rank-guard archive only')
    tables = {k:rows(out/k,h) for k,h in report['local_sha256'].items()}
    allr = tables['clocks.csv']
    grouped = source_values(base,base/'改期与市场_20261225',allr,book)
    require(grouped[10]==tables['monthly.csv'] and len(allr)==348,'Main file')
    for row in tables['moments.csv']+tables['omissions.csv']:
        verify_statistic(row,grouped[int(row['rank'])])
    print('Rechecked 348 dated levels, 380 measurements and 3080 omission records.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
