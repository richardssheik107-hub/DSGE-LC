"""Read the expanded-rule paths, test every input ledger and reopen the complete inventory grid."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_endowments as end
from .record import (VERIFY,check_hashes,fingerprints,finish,private_directory,read,require,write_json)

sp = end.sp
OUT = VERIFY/'lc_evidence_sc_repeat_20261225.json'
FILES = [*end.FILES,Path(__file__).resolve()]
PLAN = dict(labels=sp.PLAN['labels'],designs=sp.PLAN['designs'],history=sp.jc.paths.DESIGNS,
            stress=end.PLAN,thresholds=[1.e-8,1.e-12,0.],
            scope='Three replacements. Same sign tapes as 256, same grid as 269. Not a new holdout. '
                  'training field in history identifies the 283 archive, not individual training rows.')


def inputs(m,z):
    """Rebuild two material balances, all six output cells and acquisition costs."""
    cash = 0.
    gap = []
    def check(x,y):
        gap.append(float(abs(x-y).max()))
    check(z['q'],z['q_sc']+z['q_mica']+z['q_salt'])
    for i,k in enumerate(('sc','mica','salt')):
        own,toll,hours = (z[n+'_'+k] for n in ('own','toll','a'))
        check(z['q_'+k],own+toll)
        check(own,m.other[i]*hours*z['rate_'+k])
        require(np.all((own>0)&(toll>0)&(own<m.other[i]*hours*m.usable)
                       &(toll<m.ded*m.mix[i]*hours*m.usable)),'Line slacks')
        if i==2:
            continue
        b,t,u,I,rho = (z[n+'_'+k] for n in ('opening','arrivals','use','reserve','pressure'))
        check(own,u*m.feed0[i])
        check(b+t-u,I)
        check(b[:,1:],I[:,:-1])
        check(rho,m.kR*(m.ore if i==0 and hasattr(m,'ore') else 1.)*(t-1.))
        cash += .5*((t-1.)*rho+m.kB*I**2)*m.feed0[i]
        require(min(float(t.min()),float(u.min()),float((1.+I).min()))>0.,'Stocks')
    check(cash,z['raw_cost'])
    require(max(gap)<1.e-12,'Input discrepancy')
    return max(gap)


def check_stats(s):
    n,T,_ = PLAN['history'][s['design']]
    require(s['points']==n*T and s['paths']==n and 0<=s['complete']<=n and
            0<=s['failures']<=s['points'] and (s['failures']==0)==(s['complete']==n)
            and s['balance']<1.e-12,'All points')
    limits(s,'failures')


def limits(s,key):
    ok = s['peak']<=1.e-8 and s['floor']>0 and s.get('settlement',s.get('cash'))<=1.e-12
    require((s[key]==0)==ok,'Tolerance')


def histories(folder):
    ref = sp.ws.validate(read(sp.ws.OUT))
    models,flags = [],[]
    for l in PLAN['labels']:
        old = next(c for c in ref['cases'] if c['label']==l)
        m = sp.rp.jp.ja.Joint(dict(s=4,label=l))
        for d in PLAN['designs']:
            h,z,fail = sp.unpack(folder,l,d)
            require(h['training']==old['prior'] and h['policy']==old['policy']
                    and h['correction']==old['file'],'Original rules')
            h['balance'] = inputs(m,z)
            check_stats(h)
            models.append(h)
            flags.extend(fail)
    return models,flags


def validate(v):
    check_hashes(v,FILES)
    pairs = [(l,d) for l in PLAN['labels'] for d in PLAN['designs']]
    require(v['plan']==PLAN and [(i['label'],i['design']) for i in v['paths']]==pairs and
            [i['label'] for i in v['stress']]==PLAN['labels'],'All cases')
    src = sp.ws.validate(read(sp.ws.OUT))['cases']
    for h in v['paths']:
        check_stats(h)
        c = next(c for c in src if c['label']==h['label'])
        require(h['policy']==c['policy'] and h['correction']==c['file'] and h['training']==c['prior'],
                'History candidate')
    for s in v['stress']:
        c = next(c for c in src if c['label']==s['label'])
        require(s['policy']==c['policy'] and s['correction']==c['file'] and
                s['states']==20480 and s['after']==s['new']+s['remained']==sum(s['by_arm'])
                and 0<=s['remained']<=s['before']==end.old_group(s['label'])['failed']
                and len(s['by_arm'])==8 and all(0<=i<=2560 for i in s['by_arm']),'Reference grid')
        limits(s,'after')
    return v


def run(folder,source,stress,out):
    private_directory(out)
    models,flags = histories(folder)
    summary = [end.summarize(source,stress,l) for l in PLAN['labels']]
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),paths=models,stress=summary))
    tables = {'paths.csv':models,'grid.csv':summary}
    if flags:
        tables['failures.csv'] = flags
    return finish(out,v,tables)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('folder','source','stress','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.folder,a.source,a.stress,a.out)
    if a.publish:
        write_json(OUT,v)
