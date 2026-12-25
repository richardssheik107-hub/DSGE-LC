"""Reconcile the two information sets at a common t=1 event, without solving.

--local ENTRY_REPLAY NOTICE SUMMARY reads all archived nodes. If the sibling
section 296 controls are available they also identify the full t=0 hedge and
the 26-dimensional placebo gap. The t=3 decisions are not separately stored.
"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_notice_read as nr
from scripts.lc_evidence.record import digest, fingerprints, read, require, rows
from tests import test_lc_sc_entry_read as prior


EVENTS = dict(base='base',slots='later',cap='later_cap',joint='later_joint')
FIELDS,DIFF,SIGNS = prior.FIELDS,prior.DIFF,prior.SIGNS
near = prior.near


def public(v):
    nr.validate(v)
    old = prior.public(read(nr.sn.er.OUT))
    p = v['plan']['design']
    require(p['source']==296 and p['cases']==EVENTS and p['dates']==[1,2] and
            p['iterations']==[8,5] and v['plan']['placebo']==1.e-8 and
            v['plan']['level']==DIFF and [m['sign'] for m in v['records']]==SIGNS,'Calendar')
    hashes = [r[k] for r in v['records'] for k in ('archive','solution')]
    require(len(set(hashes))==16 and list(v['local_sha256'])==['levels.csv'] and
            all(len(bytes.fromhex(h))==32 for h in [*hashes,v['local_sha256']['levels.csv']])
            and all(0<=m[k]<=1.e-8 for m in v['records'] for k in ('policy_gap','placebo')),
            'Distinct archives and valid placebo norms')
    for tag,announcement in EVENTS.items():
        require(prior.CAL[announcement][0]==prior.ZERO and
                nr.sn.news(tag)==[prior.CAL[announcement][1]],'Same physical date')
        for t in (1,2):
            s = v['audit'][tag][t-1]
            capped = t==1 and tag in ('cap','joint')
            require(s['n']==16**(t+1) and s['hits']==s['n']*capped and s['failed']==0 and
                    s['floor']>0. and 0<=s['settlement']<=min(s['peak'],1.e-12)
                    and s['peak']<=1.e-8,'All archived nodes and cap hits')
            surprise = v['impact'][tag][t-1]
            news = v['news'][tag][t-1]
            placebo = v['news']['base'][t-1]
            require(set(surprise)==set(news)==set(FIELDS),'Outcomes')
            for k in FIELDS:
                a,b,c = surprise[k][0],news[k][0],placebo[k][0]
                if tag=='base':
                    require(surprise[k]==[0.,0.,0.] and max(map(abs,news[k]))<1.e-8,'Placebo')
                    continue
                # Express announced/control through the re-solved no-event control.
                ref = old['changes'][announcement+'-base'][t][k][0]
                if k in DIFF:
                    error = a+b-c-ref
                else:
                    error = (1+a/100.)*(1+b/100.)-(1+c/100.)*(1+ref/100.)
                require(abs(error)<2.e-13,'Section 296 timing bridge')
            for view in ('impact','news'):
                z = v[view][tag][t-1]
                require(abs(z['before'][0]+z['arrivals'][0]-z['use'][0]-z['reserve'][0])
                        <2.e-14,'Feed flow in level differences')
                if t==2:
                    near(z['before'],v[view][tag][0]['reserve'])
            if t==1:
                require(surprise['before']==[0.,0.,0.],'No surprise at date zero')
                if tag!='base':
                    near(news['before'],old['changes'][announcement+'-base'][0]['reserve'])
                    require(news['before'][1]>0. and news['own_sc'][1]>0. and news['spot'][2]<0.,
                            'Archived advance reserve and own output by starting pair')
    return v


def blocks(path,times):
    with np.load(path,allow_pickle=False) as z:
        require(set(int(k[1]) for k in z.files)==set(times),'Only specified decision dates')
        return [{k[3:]:z[k] for k in z.files if k.startswith(f't{t}_')} for t in times]


def summaries(data,start,event,stored):
    result = []
    for t,(z,s) in enumerate(zip(data,stored,strict=True),start):
        cap = event[1] if t==1 else None
        d = prior.node(z,t,cap)
        require(all(d[k]==s[k] for k in d if k!='mean') and set(s['mean'])==set(FIELDS),
                'Residual columns, maxima, constraints, flags')
        near([d['mean'][k] for k in FIELDS],[s['mean'][k] for k in FIELDS],1.e-14)
        # Keep full precision for the sub-1e-15 placebo, after the independent sum check.
        d['mean'] = {k:float(z[k].mean()) for k in FIELDS}
        require(d['mean']==s['mean'],'Stored means')
        result.append(d)
    return result


def read_original(archive,sign,ref):
    folder = archive/str(sign)
    certificate = folder/'audit.json'
    require(digest(certificate)==ref['hashes'][SIGNS.index(sign)],'Section 296 pair')
    rec = read(certificate)
    src = archive.parent/'投运A'/str(sign)
    if src.exists():
        solve = read(src/'solve.json')
        require(rec['meta']['solution']==digest(src/'solve.json') and
                solve['meta']==rec['meta']['input'],'Section 296 original decisions')
    saved = {}
    base_v = None
    for tag,old in EVENTS.items():
        path = folder/(old+'.npz')
        s = rec['cases'][old]
        require(digest(path)==s['sha'],'Section 296 replay')
        data = blocks(path,(0,1,2))
        if src.exists():
            file = src/(old+'.npz')
            log = file.with_suffix('.json')
            record = read(log)
            require(digest(log)==solve['records'][old] and record['meta']==solve['meta']
                    and record['tag']==old and digest(file)==record['sha'],'Original hedge controls')
            with np.load(file,allow_pickle=False) as h:
                prior.check_tree(data,h['now'],h['next_month'],sign,old)
                if tag=='base':
                    base_v = h['next_month']
        # Under advance notice, each t=0 forecast must use its own t=1 distribution.
        z,nxt = data[:2]
        near(z['forecast'],nxt['spot'].reshape(2,16).mean(1))
        near(z['forecast']-z['premium'],z['forward'])
        near(nxt['state'][:,16],np.repeat(z['forward'],16))
        near(nxt['before'],np.repeat(z['reserve'],16))
        if tag!='base':
            base = saved['base'][0]
            np.testing.assert_array_equal(z['state'],base[0]['state'])
            for t in (1,2):
                np.testing.assert_array_equal(data[t]['state'][:,:4],base[t]['state'][:,:4])
            require(np.any(nxt['state'][:,14:16]!=base[1]['state'][:,14:16]),
                    'Advance notice can change positions before the event')
        saved[tag] = data,summaries(data,0,prior.CAL[old][1],s['result'])
    return saved,base_v


def check_surprise(data,controls,base,event):
    z,nxt = data
    x = z['state']
    # Exact match includes inherited positions, old forward, bonds and both ore accounts.
    np.testing.assert_array_equal(x,base[1]['state'])
    np.testing.assert_array_equal(controls['origin'],x[:16:2])
    ids = np.tile(np.repeat(np.arange(8),2),2)
    mask = np.arange(27)!=3
    np.testing.assert_array_equal(x[:,mask],controls['origin'][ids][:,mask])
    require(controls['decision'].shape==(8,26) and np.isfinite(controls['decision']).all(),
            'Eight noncollateral responses')
    choices = controls['decision'][ids]
    toll = prior.physical(z)
    prior.physical(nxt)
    prior.decision(z,nxt,choices,event,toll)
    # Mark to market on the date-0 holdings, not on positions chosen after the shock.
    old_h = x[:,14:16]
    change = z['spot']-x[:,16]
    marked = np.column_stack([old_h,-old_h.sum(1)])*change[:,None]
    near(marked.sum(1),np.zeros(len(x)))
    old0 = base[0]
    expected = np.repeat(old0['forecast'],16)
    near(expected-x[:,16],np.repeat(old0['premium'],16))
    surprise = (z['spot']-expected).reshape(2,16).mean(1)
    if event==prior.ZERO:
        near(surprise,np.zeros(2))
        for t,d in enumerate(data,1):
            for k in ['state',*FIELDS]:
                near(d[k],base[t][k],1.e-8)
    else:
        require(np.max(abs(surprise))>1.e-8,'Unforeseen realization was not in the t=0 forecast')
    positions = (choices[:,24:]+prior.HEDGE)
    near(nxt['state'][:,14:16],np.repeat(positions,16,axis=0))
    near(nxt['before'],np.repeat(z['reserve'],16))


def compare(x,y,field):
    # The ratio of pooled levels is generally different from a mean of ratios.
    a,b = np.append(x,np.mean(x)),np.append(y,np.mean(y))
    delta = a-b
    if field not in DIFF:
        require(np.all(b>0.),'Positive denominators')
        delta *= 100./b
    return [delta[-1],min(delta[:-1]),max(delta[:-1])]


def local(archive,folder,out):
    v = public(read(nr.OUT))
    ref = read(nr.sn.er.OUT)
    require(read(out/'audit.json')==v,'Local certificate')
    source_hash = fingerprints(nr.sn.FILES)
    all_stats,levels = {},{}
    linked = 0
    for summary in v['records']:
        sign = summary['sign']
        prior_case,base_v = read_original(archive,sign,ref)
        dest = folder/str(sign)
        audit,sol = read(dest/'audit.json'),read(dest/'solve.json')
        meta = audit['meta']
        require(summary['solution']==digest(dest/'solve.json') and
                summary['archive']==digest(dest/'audit.json') and list(audit['records'])==list(EVENTS)
                and list(sol['records'])==list(EVENTS) and meta==sol['meta']==dict(
                    sha256_lf=source_hash,sign=sign,plan=v['plan']['design'],
                    source=ref['hashes'][sign//2],**ref['tail']),'One frozen tail and matched origins')
        for tag,ann in EVENTS.items():
            f,g = dest/(tag+'.npz'),dest/(tag+'_check.npz')
            record,cert = read(f.with_suffix('.json')),read(g.with_suffix('.json'))
            require(digest(f)==record['sha'] and digest(g)==cert['sha'] and
                    digest(f.with_suffix('.json'))==sol['records'][tag]==cert['input'] and
                    digest(g.with_suffix('.json'))==audit['records'][tag] and
                    record['meta']==cert['meta']==meta and record['tag']==cert['tag']==tag,
                    'All surprise records')
            data = blocks(g,(1,2))
            with np.load(f,allow_pickle=False) as controls:
                check_surprise(data,controls,prior_case['base'][0],prior.CAL[ann][1])
                if base_v is not None:
                    require(abs(controls['decision']-base_v).max()==record['max_delta'],'Control gap')
                    linked += 1
            measured = summaries(data,1,prior.CAL[ann][1],cert['result'])
            expected = prior_case[tag][1][1:]
            if tag=='base':
                placebo = max(abs(x['mean'][k]-y['mean'][k]) for x,y in zip(measured,expected,strict=True)
                              for k in FIELDS)
                require(summary['placebo']==placebo and summary['policy_gap']==record['max_delta'],
                        'No-event placebo')
            for t,(s,p) in enumerate(zip(measured,expected,strict=True),1):
                all_stats[tag,t,sign] = s
                for k in FIELDS:
                    levels[tag,t,k,sign] = (s['mean'][k],p['mean'][k],all_stats['base',t,sign]['mean'][k])
    for tag in EVENTS:
        for t in (1,2):
            stats = [all_stats[tag,t,i] for i in SIGNS]
            totals = {k:sum(s[k] for s in stats) for k in ('failed','hits','n')}
            totals.update(peak=max(s['peak'] for s in stats),floor=min(s['floor'] for s in stats),
                          settlement=max(s['cash'] for s in stats))
            require(totals==v['audit'][tag][t-1],'Every parent, no exclusions')
            for k in FIELDS:
                surprise,announced,base = np.array([levels[tag,t,k,i] for i in SIGNS]).T
                near(compare(surprise,base,k),v['impact'][tag][t-1][k])
                near(compare(announced,surprise,k),v['news'][tag][t-1][k])
    seen = set()
    for r in rows(out/'levels.csv',v['local_sha256']['levels.csv']):
        key = r['tag'],int(r['month']),r['key'],int(r['sign'])
        require(key not in seen and key in levels,'Unique keyed observation')
        seen.add(key)
        require(tuple(float(r[k]) for k in ('surprise','prior','base'))==levels[key],'CSV levels')
    require(seen==set(levels),'Full conditional panel')
    print('Reconciled',sum(s['n'] for s in all_stats.values()),'surprise nodes,',len(seen),
          'CSV rows,',4*2*2*len(FIELDS),'contrast triples,',linked,'control links to section 296.')


class NoticeRead(unittest.TestCase):
    def test_portable(self):
        public(read(nr.OUT))

    def test_directions(self):
        v = read(nr.OUT)
        self.assertGreater(v['news']['cap'][0]['own_sc'][1],0.)
        self.assertLess(v['news']['cap'][0]['q'][2],0.)
        self.assertGreater(v['impact']['joint'][0]['q'][0],0.)
        self.assertLess(v['impact']['joint'][1]['q'][0],0.)

    def test_inconsistent_timelines(self):
        original = read(nr.OUT)
        for key in ('premature','carry','hits','placebo','price'):
            x = deepcopy(original)
            if key=='premature':
                x['impact']['cap'][0]['before'] = [1.e-5]*3
            elif key=='carry':
                x['news']['joint'][1]['before'] = [1.e-5]*3
            elif key=='hits':
                x['audit']['slots'][0]['hits'] = 1
            elif key=='placebo':
                x['records'][0]['policy_gap'] = -1.
            else:
                x['news']['slots'][0]['spot'][0] += 1.e-7
            with self.assertRaises((ValueError,AssertionError)):
                public(x)

    def test_contrast_units(self):
        near(compare([3.,6.],[2.,6.],'q'),[12.5,0.,50.])
        near(compare([3.,6.],[2.,6.],'before'),[.5,0.,1.])


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
