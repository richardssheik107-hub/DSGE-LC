"""Portable checks and an optional independent archive-to-CSV reconstruction."""
import gzip
import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
from scripts.lc_evidence import storage_scale as s
from scripts.lc_evidence.record import digest, read, require, rows


class TestStorageScale(unittest.TestCase):
    def test_derivative_and_zero(self):
        c = read(s.OUT)['model']
        z = np.array([.125, .25, .375])
        def values(x):
            return s.ledger(c, .25, x, .5, .3)
        r = values(z)
        h = 1.e-5
        for key, derivative in [('phi','A'), ('G','H')]:
            np.testing.assert_allclose((values(z+h)[key]-values(z-h)[key])/(2*h), r[derivative],
                                       atol=1.e-10, rtol=0.)
        self.assertEqual(r['phi'][1], 0.)
        self.assertEqual(r['average'][1], 0.)
        self.assertGreater(r['G'][1], 0.)
        self.assertEqual(r['phi'][0], r['phi'][-1])
        self.assertEqual(r['A'][0], -r['A'][-1])
        with self.assertRaises(ValueError):
            values(np.array([0.]))

    def test_no_adjustment(self):
        c = read(s.OUT)['model']
        left = s.ledger(c,.23,.15,.75,.3)
        right = s.ledger(dict(c,factor=0.),.23,.15,.75,.3)
        self.assertEqual(left['G'],right['G'])
        self.assertEqual(left['H'],right['H'])
        self.assertEqual(right['phi'],0.)

    def test_public_and_archive_scope(self):
        v=s.validate(read(s.OUT))
        co=v['model']
        self.assertAlmostEqual(v['anchor']['marginal_entry_threshold']*co['factor']*77100,25)
        self.assertEqual([v['pool'][k]['bad'] for k in ('early','late')],[0,12])
        self.assertTrue(all(x['carry'][0] > 150/77100 for x in v['pool'].values()))
        with self.assertRaises(ValueError):
            w=deepcopy(v)
            w['pool']['late']['bad']=0
            s.validate(w)


def independent(root, ref, out):
    """Check input PDF, every cached state, every charge and each aggregate quantile."""
    evidence=read(s.SRC)
    require(digest(ref)==evidence['sha256'] and ref.stat().st_size==evidence['bytes'],'Original')
    page=subprocess.check_output(['pdftotext','-layout','-f','22','-l','22','-enc','UTF-8',str(ref),'-'])
    line=''.join(page.decode('utf8').split())
    require(all(k in line for k in ('77100','5元/吨·天','入库费25元/吨','仓储期30天','995')), 'Fee quote')
    v=s.validate(read(s.OUT))
    require(v==read(out/'audit.json'),'Same summary')
    r=rows(out/'charges.csv',v['local_sha256']['charges.csv'])
    require(len(r)==4800,'Every date')
    den=v['model']['Q']
    num=v['model']['P']
    count=0
    sample={}
    for key,report in s.lm.sources().items():
        archive=root/('宽域检查'+key)/'nodes.jsonl.gz'
        require(digest(archive)==report['nodes'],'Original state archive')
        with gzip.open(archive,'rt',encoding='utf8') as inp:
            for raw in inp:
                if '"paths"' not in raw:
                    continue
                obj=json.loads(raw)
                t,j=obj['t'],obj['index']
                if t<20:
                    continue
                data=obj['result']
                current=data['current']
                old,I,P,Q=data['x'][18],current['inv'],current['spot'],current['q']
                row=r[count]
                count+=1
                failed=t in v['groups'][key]['failures'][j]
                require((row['group'],int(row['t']),int(row['path']),int(row['failed']))==
                        (key,t,j,int(failed)), 'Calendar/failure')
                d=I-old
                scale=d/den
                # Independent, normalized formulation, derivative in final good per physical unit.
                marginal=4*scale*num
                cost=2*scale**2*num*den
                g=I*(.02+.025*I)
                vals=dict(prior=old,inv=I,spot=P,q=Q,change=d,A=marginal,H=.02+.05*I,phi=cost,
                          G=g,target_move=abs(scale),marginal=abs(marginal/P),
                          average=cost/(P*abs(d)) if d else 0.,carry=(.02+.05*I)/P,
                          adjustment_per_output=cost/P/Q,storage_per_output=g/P/Q)
                require(all(np.isclose(val,float(row[k]),rtol=1.e-12,atol=1.e-17) for k,val in vals.items()),
                        'Row mismatch')
                period='early' if t<60 else 'late'
                for k in (key,'pool'):
                    sample.setdefault((k,period),[]).append(vals)
    require(count==len(r),'Cardinality')
    for (key,period),x in sample.items():
        rec=(v['pool'] if key=='pool' else v['groups'][key])[period]
        for col in ('movement','marginal','average','carry','adjustment_per_output','storage_per_output'):
            a=[y['target_move' if col=='movement' else col] for y in x]
            np.testing.assert_allclose(np.percentile(a,[0,50,95,100]),rec[col],rtol=1.e-12)
        require(sum(y['average']*77100>25 for y in x)==rec['average_gt_handling'] and
                sum(y['marginal']*77100>25 for y in x)==rec['marginal_gt_handling'] and
                sum(y['carry']*77100>150 for y in x)==rec['carry_gt_rent'], 'Illustrative rates')
        np.testing.assert_allclose(sum(a['phi'] for a in x)/sum(a['G'] for a in x),
                                   rec['total_cost_ratio'],rtol=1.e-12)
    print('verified source page, 4800 states and eight group-period summaries')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        independent(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
