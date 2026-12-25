"""#405. Public mechanical checks and a separate local reconstruction of every paired score."""
import argparse
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import live_flat_end as src, live_flat_end_report as review
from scripts.lc_evidence.record import check_hashes, digest, read, require, rows


class TestFlatStock(unittest.TestCase):
    def test_loss_replacement_not_survival_target(self):
        m = SimpleNamespace(positive_anchor=np.full(24, 3.), qref=2.)
        inherited = np.array([0., .42, 1.7, -2.e-15])
        old = np.log(np.array([1.,2.,3.,4.])/3.)
        target = src.blend(m,old,inherited,1.)
        np.testing.assert_array_equal(target, inherited)
        np.testing.assert_allclose(target-.96*inherited,.04*inherited,rtol=0.,atol=1.e-14)
        np.testing.assert_allclose(src.blend(m,old,inherited,.25),
                                   .75*np.array([0.,0.,1.,2.])+.25*inherited)
        direction = src.blend(m,old,inherited+1.e-25j,1.).imag/1.e-25
        np.testing.assert_array_equal(direction,np.ones(4))

    def test_target_changes_one_coordinate_only(self):
        m = SimpleNamespace(positive_anchor=np.ones(24), qref=.7)
        x = np.zeros((4,27))
        x[:,18] = [0., .11, 1.2, 1.4]
        ref = np.arange(128,dtype=float).reshape(4,32)/100.
        fake = SimpleNamespace(m=m, flat=1., old_start=lambda x: ref.copy(),
                               old_residual=lambda x,v,c,b: ref.copy(), place=17)
        desired = src.boundary(fake,x)
        keep = np.arange(32)!=17
        np.testing.assert_array_equal(desired[:,keep],ref[:,keep])
        np.testing.assert_allclose(np.exp(desired[:,17])-.7,x[:,18],rtol=0.,atol=1.e-14)
        np.testing.assert_array_equal(src.equality(fake,x,desired,object()),ref)
        for scaled in (False,True):
            reported = src.equality(fake,x,desired,None,scaled)
            np.testing.assert_array_equal(reported[:,keep],ref[:,keep])
            np.testing.assert_allclose(reported[:,17],0.,rtol=0.,atol=1.e-14)
        perturbed = desired.copy()
        perturbed[:,17] += .02
        nonzero = src.equality(fake,x,perturbed,None,False)[:,17]
        np.testing.assert_allclose(nonzero,(x[:,18]+.7)*np.expm1(.02))

    def test_no_intermediate_acceptance(self):
        failed = dict(step='p000',weight=1.,passed=False)
        partial = dict(step='p001',weight=.25,passed=True,branches=9360,limit=1.e-13,
                       iterations=4,artifact='a',error=None)
        r = dict(depth=4,complete=True,attempts=[failed,partial])
        with self.assertRaises(ValueError):
            review.chronology(r)
        r['attempts'].extend([dict(partial,step='p002',weight=.75),
                              dict(partial,step='p003',weight=1.)])
        review.chronology(r)
        r['attempts'][1]['weight'] = .5
        with self.assertRaises(ValueError):
            review.chronology(r)

    def test_certificate(self):
        r = review.validate(read(review.OUT))
        self.assertEqual(len(r['cases']),8)
        self.assertEqual(r['depth'],4)
        after = copy.deepcopy(r)
        after['cases'][0]['original']['scores']['both']['joint'] += .001
        with self.assertRaises(ValueError):
            review.validate(after)
        bad = copy.deepcopy(r)
        bad['cases'].pop()
        with self.assertRaises(ValueError):
            review.validate(bad)
        for case in r['cases']:
            for variant in ('original','flat'):
                if variant not in case:
                    continue
                for score in case[variant]['scores'].values():
                    self.assertEqual(score['n'],14)
                    self.assertEqual(score['support'],512)
                    self.assertTrue(0.<score['peak_weight']<=1.)
                self.assertEqual(sum(case[variant]['terminal'][k] for k in
                                     ('decrease','increase','flat')),4096)
            if case['complete']:
                self.assertLessEqual(case['audits'][-1]['inventory'],1.e-8)
                self.assertEqual(case['audits'][-1]['leaves'],8192)

    def test_published_contrasts(self):
        # Regression records only. No candidate is selected by these signs.
        result = read(review.OUT)
        self.assertEqual(result['n'],448)
        for case in result['cases']:
            self.assertTrue(case['complete'])
            high = case['tag']=='april_primary'
            a,b = case['original'],case['flat']
            for key in ('physical','inv'):
                for level in ('root','h3'):
                    change = case['differences'][key][level]
                    self.assertLess(change['old'],0.)
                    self.assertLess(change['new'],0.)
                    self.assertEqual(change['shift']>0.,high)
                if high:
                    for r in (a,b):
                        self.assertEqual(r['h3'][key]['vs_inherited']['decrease'],512)
            for role in ('prior','both'):
                self.assertGreater(b['scores'][role]['joint'],a['scores'][role]['joint'])
            old,new = a['scores']['both'],b['scores']['both']
            self.assertLess(new['rmse'][0],old['rmse'][0])
            self.assertGreater(new['rmse'][3],old['rmse'][3])
            self.assertEqual(new['cover']['rmse']<old['cover']['rmse'],high)
            d = ((np.array(new['rmse'])**2-np.array(old['rmse'])**2)/
                 (4.*np.array(result['bench'])**2))
            self.assertAlmostEqual(d.sum(),new['joint']**2-old['joint']**2,places=12)
            if high:
                self.assertLess(abs(d[:3].sum()),.017)
                self.assertGreater(d[3],.55)


def recompute(t, v, truth, sd):
    """Compute dynamic paths from post-decision states. Scores never use the terminal choices."""
    x = t.state(v)
    g = [t.allocation(a,b) for a,b in zip(x[:4],v[:4],strict=True)]
    value = np.column_stack([*[np.log(g[3][k])-np.repeat(np.log(g[2][k]),8)
                               for k in ('spot','q','physical')],
                              np.log(g[3]['forward'])-np.log(g[3]['spot'])])
    history = []
    for j in range(1,4):
        y = x[j][:,:2] - np.repeat(x[j-1][:,:2],8,axis=0)*[.8,.75]
        history.append(np.repeat(y,8**(3-j),axis=0))
    diff = (truth['signals'][:,None]-np.stack(history,axis=1)[None])/sd
    dist = diff[:,:,2,0]**2+(diff[:,:,:,1]**2).sum(2)
    w = np.exp(-.5*(dist-dist.min(1)[:,None]))
    weights = {'prior': np.full_like(w,1./512), 'both':w/w.sum(1)[:,None]}
    return value,weights,g,x


def local(study, dest, scoring):
    certificate = review.validate(read(review.OUT))
    require(read(scoring/'audit.json')==certificate, 'Private and aggregate record')
    for path,expected in certificate['local_sha256'].items():
        require(digest(scoring/path)==expected, 'Dated observations')
    panel = rows(scoring/'history.csv')
    aligned = [z for z in panel if z['aligned']=='1']
    require(len(panel)==certificate['n']==14*len(aligned) and aligned==rows(scoring/'june.csv')
            and all(z['start']=='2024-06' and z['end']=='2024-08' for z in aligned), 'One aligned start')
    actual,sd = review.replay.inputs(study)
    truth = actual[3]
    y = truth['actual']
    denom = np.mean(y**2,axis=0)
    np.testing.assert_allclose(np.sqrt(denom),certificate['bench'],atol=1.e-13,rtol=0.)
    legacy = None
    if review.replay.OUT.is_file():
        official = review.replay.validate(read(review.replay.OUT))
        np.testing.assert_allclose(official['bench']['3'],certificate['bench'],atol=1.e-13,rtol=0.)
        legacy = {(r['depth'],r['mode'],r['term'],r['tag']):r for r in official['trials']}
    for case in certificate['cases']:
        d,mode,term,tag = (case[k] for k in ('depth','mode','term','tag'))
        t,x,v,archive = src.source(study,mode,term,d,tag)
        require(archive==case['parent'], 'Paired original')
        if legacy is not None:
            previous = legacy[d,mode,term,tag]
            require(previous['solution']==archive and previous['root']==case['original']['root'],
                    'Same #398 inheritance and first decision')
            for ref in previous['scores']:
                if ref['h']==3:
                    here = case['original']['scores'][ref['role']]
                    require(ref=={key:here[key] for key in ref}, 'Unchanged source scores in #398')
        initial = x[0].copy()
        home = src.folder(dest,mode,term,d,tag)
        require(digest(home/'result.json')==case['summary'], 'Local continuation history')
        for label in ('original','flat'):
            if label not in case:
                continue
            if label=='flat':
                src.attach(t)
                last = case['attempts'][-1]
                folder = home/last['step']
                record = read(folder/'audit.json')
                check_hashes(record,src.FILES)
                x,v = src.reload(t,folder,record)
                np.testing.assert_array_equal(x[0],initial)
                np.testing.assert_allclose(x[-1][:,18],np.repeat(
                    t.m.positive_anchor[17]*np.exp(v[-2][:,17])-t.m.qref,8),rtol=0.,atol=1.e-11)
                np.testing.assert_allclose(t.m.positive_anchor[17]*np.exp(v[-1][:,17])-t.m.qref,
                                           x[-1][:,18],rtol=0.,atol=1.e-8)
                for j in range(0,len(v[-1]),256):
                    ix = slice(j,j+256)
                    saved = v[-1][ix]
                    current = x[-1][ix].copy()
                    price = t.m.positive_anchor[4]*np.exp(saved[:,4])
                    current[:,12:14] += (current[:,14:16]-t.h[:2])*(price-current[:,16])[:,None]
                    target,baseline = t.start(current),t.old_start(current)
                    keep = np.arange(t.nu)!=17
                    np.testing.assert_array_equal(target[:,keep],baseline[:,keep])
                    np.testing.assert_allclose(saved[:,0],baseline[:,0],atol=1.e-8,rtol=0.)
            values,weights,g,states = recompute(t,v,truth,sd)
            checked = case[label]
            root = checked['root']
            np.testing.assert_allclose([root['free_change'],root['gross_change']],
                [g[0]['inv'][0]/t.m.c0.q-states[0][0,18]/t.m.c0.q,
                 g[0]['physical'][0]/t.m.c0.q-t.opening],rtol=0.,atol=1.e-12)
            for role,w in weights.items():
                fit = w@values
                score = checked['scores'][role]
                mse = ((fit-y)**2).mean(0)
                np.testing.assert_allclose(np.sqrt(mse),score['rmse'],atol=1.e-11,rtol=0.)
                np.testing.assert_allclose(np.sqrt(np.mean(mse/denom)),score['joint'],atol=1.e-11,rtol=0.)
                np.testing.assert_allclose(np.sqrt(np.mean((mse/denom)[[0,2,3]])),score['without_q'],
                                           atol=1.e-11,rtol=0.)
                columns = review.replay.P['variable']
                selected = [a for a in panel if (a['mode'],a['term'],a['tag'],a['boundary'],a['role'])==
                            (mode,term,tag,label,role)]
                require(len(selected)==14,'Original support')
                np.testing.assert_allclose(fit,[[float(z[k]) for k in columns] for z in selected],
                                           rtol=0.,atol=1.e-11)
        print(mode,term,tag,'rechecked',case['complete'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('study','dest','scoring'):
        cli.add_argument('--'+k,type=Path,required=True)
    args = cli.parse_args()
    local(args.study,args.dest,args.scoring)
