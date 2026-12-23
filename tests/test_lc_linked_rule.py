"""Recount every recorded equation, including failures, before comparing any windows."""
import gzip
import json
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import paired_exit as pe
from scripts.lc_evidence.record import check_hashes, digest, read, require

lr = pe.lr
la, br, tr = lr.la, lr.br, lr.tr


def verify(module, record):
    check_hashes(record, module.FILES)
    assert record['plan'] == module.PLAN
    assert record['tape'] == np.random.default_rng(module.PLAN['seed']).integers(16,size=(16,60)).tolist()
    assert list(record['dated']) == [str(t) for t in range(3,60)]
    for t,a in record['dated'].items():
        assert a['n'] == 16 and 0 <= a['bad'] <= 16
        assert (a['bad'] == 0) == (a['peak'] <= 1.e-8 and a['cash'] <= 1.e-12 and a['slack'] > 0.)
        assert a['peak'] >= max(a['stock'],a['bonds'],a['futures'])
        assert a['bad'] >= record['first'].count(int(t))
    assert len(record['first']) == 16 and record['first'].count(None) == record['complete']
    assert record['complete'] <= record['exit'] <= 16
    assert (record['exit']==16) == all(record['dated'][str(t)]['bad']==0 for t in range(19,60))
    return record


def recount(module,folder):
    r=verify(module,read(folder/'audit.json'))
    source=folder.parent/'过渡复核2A' if module is la else folder
    require(r['nodes']==digest(folder/'nodes.jsonl.gz') and
            r['opening']==digest(source/'opening.npz'),'Frozen archive')
    groups={}
    first=[None]*16
    late=set()
    with gzip.open(folder/'nodes.jsonl.gz','rt',encoding='utf8') as stream:
        for line in stream:
            item=json.loads(line)
            t,j,a=item['t'],item['index'],item['result']
            rows=groups.setdefault((item['tag'],t),[])
            require(len(rows)==j,'Missing or duplicate ID')
            peak=max(map(abs,a['raw'].values()))
            require(a['peak']==peak and np.isfinite(peak),'Raw conditions')
            good=peak<=1.e-8 and a['settlement']<=1.e-12 and a['floor']>0.
            if not good:
                require(len(item['x'])==27 and np.isfinite(item['x']).all(),'Failed state')
                if item['tag']=='paths':
                    if first[j] is None:
                        first[j]=t
                    if t>=19:
                        late.add(j)
            rows.append(a)
    for (tag,t),rows in groups.items():
        expected=r['dated' if tag=='paths' else 'tree'][str(t)]
        require(br.stats(rows)==expected,'Aggregate mismatch')
    require(set(t for tag,t in groups if tag=='paths')==set(range(3,60)),'Path dates')
    if module is lr:
        require([len(groups['tree' if t<4 else 'sample',t]) for t in range(5)]==
                [1,16,256,4096,512],'Support')
    require(first==r['first'] and r['exit']==16-len(late),'First failures')
    return r


def local(home):
    baseline=recount(la,home/'前瞻2A')
    require(baseline['parent']==digest(home/'过渡复核2A/audit.json'),'Parent fingerprint')
    fresh=recount(lr,home/'连贯B')
    paired=recount(pe,home/'配对B')
    require(baseline==read(la.OUT) and fresh==read(lr.OUT) and paired==read(pe.OUT),'Public archive')
    fit=read(home/'回传B/fit.json')
    require(fresh['fit']==paired['fit']==digest(home/'回传B/fit.json') and
            fit['rule']==fresh['bridge']==digest(home/'回传B/bridge.npz'),'Linked rules')
    require(fresh['terminal']==paired['terminal']==digest(home/'远期A/fit.json'),'Terminal shift')
    tr.extra(home/'远期A')
    for name in ['配对B','连贯B']:
        with np.load(home/name/'opening.npz',allow_pickle=False) as d:
            q=d['layers']
            require(q.shape==(73,26) and np.isfinite(q).all(),'Opening tree')
    with np.load(home/'回传B/bridge.npz',allow_pickle=False) as d:
        for t in range(3,20):
            require(abs(d[f'{t}_P']).max()<1.e5,'Singular projection')
            if t<6:
                require(not np.any(d[f'{t}_P'][:,3*t:]),'Predetermined pipeline')
    print('Full archives, states, fits and dates match.')


class TestContinuation(unittest.TestCase):
    def test_lookahead(self):
        a=verify(la,read(la.OUT))
        self.assertEqual(len(bytes.fromhex(a['parent'])),32)
        self.assertEqual(a['opening'],read(br.OUT)['A']['opening'])
        self.assertEqual(a['fit'],read(br.OUT)['A']['fit'])
        self.assertEqual(sum(a['dated'][str(t)]['bad'] for t in range(3,20)),0)
        self.assertEqual(a['complete'],7)
        self.assertEqual(sum(r['bad'] for r in a['dated'].values()),81)

    def test_pair(self):
        fresh=verify(lr,read(lr.OUT))
        paired=verify(pe,read(pe.OUT))
        self.assertEqual(paired['tape'],read(la.OUT)['tape'])
        self.assertNotEqual(paired['tape'],fresh['tape'])
        for k in ('opening','bridge','terminal','fit','norm'):
            self.assertEqual(paired[k],fresh[k])
        for t,n in enumerate([1,16,256,4096,512]):
            self.assertEqual(fresh['tree'][str(t)]['n'],n)
        self.assertEqual(lr.PLAN['depth'],[min(max(t-4,0),3,20-t) for t in range(20)])


def replay(home):
    """Predetermined path zero, unpaired evaluation of child controls at every step."""
    from tests.test_lc_high_read import euler,near
    p=lr.Policy(home.parent,home/'过渡A',home/'远期A',home/'回传B')
    m=p.m
    for label in ['连贯','配对']:
        source=home/(label+'B')
        later=home/(label+'延伸B')
        with np.load(source/'opening.npz') as d:
            mat=np.split(d['layers'],[1,9])
        tape=[]
        rows={}
        for folder in (source,later):
            tape+=read(folder/'audit.json')['tape'][0]
            with gzip.open(folder/'nodes.jsonl.gz','rt',encoding='utf8') as stream:
                for line in stream:
                    a=json.loads(line)
                    if a['tag']=='paths' and a['index']==0:
                        rows[a['t']]=a['result']
        require(len(tape)==120 and len(rows)==117,'Horizon')
        x=p.x0.copy()
        ix=0
        for t,stage in enumerate(lr.br.jc.case('baseline',3)):
            v=lr.cn.ot.operating(m,x,mat[t][ix:ix+1],*stage)
            x=m.successors(x,v)[:,tape[t]]
            ix=ix*8+tape[t]//2
        for t in range(3,120):
            row=rows[t]
            if t>=20:
                near(x[0],row['x'],2.e-10)
            z=p.decide(t,x) if t<20 else p.stationary(x)
            branches=m.successors(x,z).reshape(16,m.ns)
            if t+1<20:
                child=p.decide(t+1,branches,pairs=False)
            else:
                y,h,_=p.stationary.adjusted(branches)
                child=lr.wp.operating(m,branches,lr.cn.c.encode(m,y,h))
            for k,value in euler(m,x,z,child).items():
                near(value[0],row['raw'][k],2.e-11)
            near(child['spot'].mean(),row['forecast'],2.e-11)
            near(z['forward'][0]-z['spot'][0],row['basis'],2.e-11)
            x=branches[tape[t]:tape[t]+1]
        print(label,'120-month first path matched including 117 full branch tests.')


if __name__=='__main__':
    if '--replay' in sys.argv:
        replay(Path(sys.argv[-1]))
    elif '--local' in sys.argv:
        local(Path(sys.argv[-1]))
    else:
        unittest.main()
