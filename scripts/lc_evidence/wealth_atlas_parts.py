"""Algebraic attribution on already active chart outputs, conditional on the realized rule."""
import json

import numpy as np

from . import wealth_atlas as atlas
from .record import require


def parts(prices,current,future,w,v,beta,gamma):
    """An identity at actual settlements, not an alternative policy or simulation.

    Each column is one chart. Rows of future and v enumerate the actual
    child states. No inactive chart is extrapolated outside its own support.
    """
    total = current@w
    mu = beta*(current/future)**gamma
    old = beta*(total/(future@w))**gamma
    new = beta*(total/np.sum(future*v,axis=1))**gamma
    chart = (prices-mu.mean(0))@w
    mixing = np.mean(mu@w-old)
    motion = np.mean(old-new)
    return np.array([chart,mixing,motion])


def components(m,rule,x,side):
    a = rule(x)
    y = m.successors(x,a)[0]
    b = rule(y)
    states = np.vstack([x,y])
    columns = [0,1 if side>0 else 2]
    weights = atlas.shares(atlas.scores(m,states))[:,columns]
    require(np.min(weights)>0 and np.max(abs(weights.sum(1)-1))<1.e-13,'Shared support')
    spot = np.r_[a['spot'],b['spot']]
    levels = []
    for j in columns:
        p = rule.policies[j]
        z,start = atlas.blend.mapping(p.m,states)
        h0 = p.base[14:16]
        old = states[:,16,None]
        settlement = h0*(p.base[16]-old)+(states[:,14:16]-h0)*(spot[:,None]-old)
        z[:,11:13] = start+settlement/p.widths[12:14]
        levels.append((1+p.evaluate(z)[:,[6,8]])*p.positive_anchor[[6,8]])
    q,c = np.stack(levels,axis=1).transpose(2,0,1)
    gap = max(abs(np.sum(c*weights,axis=1)-np.r_[a['consumption'][:,1],b['consumption'][:,1]]))
    gap = max(gap,abs(q[0]@weights[0]-a['bond_price'][0]))
    errors = parts(q[0],c[0],c[1:],weights[0],weights[1:],m.p.beta,m.p.gamma[1])
    return dict(chart=float(errors[0]),mixing=float(errors[1]),motion=float(errors[2]),
                gap=float(gap),share=float(weights[0,1]),next_share=float(weights[1,1]))


def summarize(m,rule,states,rows,now,after):
    require(np.all(after==after[:,:1]),'One inherited wealth per household')
    same = now==after[:,0]
    residual = np.array([json.loads(r['raw'])['E35.bond_euler_WID[1]'] for r in rows])
    result = {}
    for key,mask in [('central',same&(now==0)),('single',same&(abs(now)==2)),
                     ('overlap',same&(abs(now)==1)),('switch',~same)]:
        absolute = abs(residual[mask])
        result[key] = dict(count=int(mask.sum()),peak=float(np.max(absolute,initial=0.)),
                           failed=int(np.sum(absolute>atlas.runs.PLAN['limit'])))
        if key=='overlap' and np.any(mask):
            i = np.flatnonzero(mask)[np.argmax(absolute)]
            r = rows[i]
            z = components(m,rule,states[i:i+1],now[i])
            result[key]['detail'] = dict(z,t=r['t'],path=r['path'],signed=float(residual[i]))
    return result
