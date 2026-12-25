"""Read the historical joint windows and reconstruct technology output on the earlier policies."""
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import market_overlap as mo, sc_growth as growth, sc_repeat as sr, sc_rule as rule
from .record import ROOT,mapped,read,require,rows

DOC = ROOT/'references/lc_evidence_sc_market_20261225.json'
PLAN = read(DOC)
mc,rm = mo.mc,mo.rm
rs = growth.rs
FILES = list(dict.fromkeys([*mo.FILES,mo.OUT,*growth.FILES,growth.OUT,*sr.FILES,*rule.FILES,DOC,
                            Path(__file__).resolve()]))


def targets(base,night,archive):
    """All quotation clocks are held fixed as the production definition changes."""
    original = mo.targets(base,night)
    data,_ = rm.instruments(base,night/'后期核验A',night/'报价时点E',night/'调查扩展A/月度')
    dates = rm.PLAN['months']
    days = np.array([monthrange(*map(int,t.split('-')))[1] for t in dates])
    chart = mapped(rows(archive/'monthly.csv',read(growth.CAP)['local_sha256']['monthly.csv']),'month')
    d = np.array([float(chart[t]['primary']) for t in dates])
    s = np.array([np.mean([float(chart[t]['sc_'+k]) for k in ('low','high')]) for t in dates])
    panel = mapped(rs.os.costs.panel(base),'month')
    _,_,_,other,_ = rs.os.load(base,night)
    raw = np.vstack([[float(panel[dates[0]][k+'_t']) for k in rs.PLAN['routes']],other[:21,:3]])
    require(raw.shape==(22,3) and min(s.min(),raw.min())>0,'Original levels')
    j = np.arange(21)
    indices = [j]+[j[(j!=k)&(j+1!=k)] for k in range(22)]
    results = {}
    for output,qty,cap in [('primary',raw.sum(1),d),('sc',raw[:,0],s)]:
        for view,norm in [('monthly',1.),('daily',days),('load',cap)]:
            values = []
            for z in data.values():
                a = z.copy()
                np.testing.assert_allclose(a[:,1],np.diff(np.log(raw.sum(1))),rtol=0.,atol=1.e-12)
                a[:,1] = np.diff(np.log(qty/norm))
                values.append([rm.statistics(a,x) for x in indices])
            grid = np.array(values)
            require(grid.shape==(28,23,11),'All 644 historical vectors')
            results[output,view] = grid
    np.testing.assert_allclose(results['primary','monthly'],original,rtol=0.,atol=1.e-12)
    return results,list(data).index(rm.PLAN['primary'])


def recover(m,z):
    """Recover output cells uniquely from activity, lagged deliveries and the ore balance.

    At an interior optimum rho_i = k_i * (use_i - 1 + delta buffer_i).
    Substitute in the three equal-cost equations and sum own tonnes. No
    history-specific fitted parameter. The last state without a successor
    is unused by every window, so that no closing value needs to be filled.
    """
    x = z['state']
    now,nxt = x[:,:-1],x[:,1:]
    T = m.tau*((1-m.e)*now[:,:,19]+m.e/m.loss*nxt[:,:,19])
    capacity = now[:,:,6]+now[:,:,9:11]@m.p.ramp_weights
    cap = nxt[:,:,20:23]*m.other
    k = m.kR*np.array([getattr(m,'ore',1.),1.,0.])
    increase = np.zeros_like(cap)
    increase[:,:,:2] = nxt[:,:,25:27]-now[:,:,25:27]
    dm = m.p.m_bar*np.expm1(now[:,:,1:2])
    slopes = m.slopes+k*cap/np.r_[m.feed0,1.]
    credit = m.slopes*m.r0-dm*m.expo+k*(1.-increase)
    w = cap/slopes
    common = (z['q'][:,:-1]-T-(w*credit).sum(2))/w.sum(2)
    own = w*(credit+common[:,:,None])
    route = own+T[:,:,None]*m.mix
    check = float(abs(z['q'][:,:-1]-route.sum(2)).max())
    if 'q_sc' in z:
        check = max(check,*[float(abs(route[:,:,i]-z['q_'+label][:,:-1]).max())
                            for i,label in enumerate(rs.PLAN['routes'])])
    require(check<1.e-12 and min(cap.min(),own.min(),capacity.min())>0.,'Route recovery')
    return route,capacity,check


def model_windows(z,m,d):
    r,K,err = recover(m,z)
    def windows(a):
        batches = [a[:,t:t+22] for t in mc.PLAN['starts'][d]]
        require(all(b.shape[1]==22 for b in batches),'Coverage')
        return np.concatenate(batches)
    q,cap,s = windows(z['q']),windows(K),windows(r[:,:,0])
    p,f,I,H = [windows(z[k]) for k in ('spot','forward','inv','physical')]
    bad = ~windows(z['passed']).all(1)
    def diff(x):
        return np.diff(np.log(x),axis=1)
    dp,b = diff(p),np.log(f[:,1:]/p[:,1:])
    results = {}
    for weight in PLAN['stock']:
        di = diff(I+weight*(H-I))
        for key,Q in [('primary',q),('sc',s)]:
            for view,X in [('monthly',Q),('load',Q/cap)]:
                panels = np.stack([dp,diff(X),di,b],axis=2)
                results[key,view,weight] = np.stack([rm.statistics(x) for x in panels])
            results[key,'daily',weight] = results[key,'monthly',weight]
    return results,bad,err


def frozen(folder,expanded,supply,group,label,d):
    if group=='supply':
        info,z,_ = rule.unpack(supply,label,d)
        m = rule.ss.Supply(rule.ss.spec(label))
    elif group=='expanded':
        info,z,_ = sr.sp.unpack(expanded,label,d)
        m = rule.ss.ja.Joint(dict(s=4,label=label))
    else:
        require(group in ('reference1','reference4'),'Reference')
        s = int(group[-1])
        info,z,_ = mc.jc.unpack(folder,s,label,d,'ratio')
        k = mc.rj.CASES.index(('ratio',s,label,d))
        require(info['archive']==read(mc.rj.OUT)['cases'][k]['archive'],'Matching archives')
        m = rule.ss.ja.Joint(dict(s=s,label=label))
    return info,z,m
