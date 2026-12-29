"""#815. Same units for the two equilibrium outcomes along a common history."""
from pathlib import Path

import numpy as np

from . import dispatch_sequence_rows as rows
from .record import require

FILES = [*rows.FILES,Path(__file__).resolve()]
MORE = ('mine_start','mine_receipt','mine_use','mine_end','mine_deviation','mine_pressure',
        'held','reserve','q_sc','q_mica','q_salt','order_dated','shadow_parent','bill',
        'stock_change','old_order','E_next_p','P','F','premium')
FIELDS = (*rows.FIELDS,*MORE)
DIFF = ('mine_start','mine_receipt','mine_use','mine_end','mine_deviation','mine_pressure',
        'held','reserve','q_sc','q_mica','q_salt','toll_sc','own_sc','plan','q','orders',
        'gate','picked','flex','physical','free','prev_physical','stock_change','P','F','premium')


def physical(t,X,V,j):
    m = t.m
    nodes = [t.allocation(X[k],V[k]) for k in range(j-1,j+3)]
    data = []
    for i in range(2):
        a,b,c = nodes[i:i+3]
        x = X[i+j]
        z = rows._row(m,x[:,:27],a,b)
        rows._lines(m,b)
        for name in ('raw_start','raw_buy','raw_use','raw_end'):
            require(b[name].shape==(len(x),2),'Separate own feedstocks')
        start,buy,use,end = [b[k][:,0] for k in ('raw_start','raw_buy','raw_use','raw_end')]
        price = c['spot'].reshape(len(x),8).mean(1)
        reserve = m.e*b['due_next']/m.loss
        booked = V[i+j-1].shape[1]==33
        require(booked==('posted_sc' in a),'Order recorded at the parent')
        if booked:
            rows.same(a['posted_sc']-V[i+j-1][:,32])
        prescheduled = np.repeat(a['posted_sc'],8) if 'posted_sc' in a else buy.copy()
        lag = np.repeat(a['raw_rho'][:,0],8)
        new = (1.+start,buy,use,1.+end,end,b['raw_rho'][:,0],b['held'],reserve,
               b['q_sc'],b['q_mica'],b['q_salt'],prescheduled,lag,b['raw_cost'],
               z['physical']-z['prev_physical'],np.repeat(a['c'],8),price,b['spot'],
               b['forward'],price-b['forward'])
        z.update(dict(zip(MORE,new,strict=True)))
        rows.same(prescheduled-buy,start+buy-use-end,
                  start-np.repeat(a['raw_end'][:,0],8),use*m.feed0[0]-z['own_sc'],
                  z['free']+z['held']+reserve-z['physical'],
                  z['q']-z['gate']-(1.-m.loss)*z['prev_physical']-z['stock_change'])
        require(min(float(np.min(q)) for q in (buy,use,start+1.,end+1.))>0.,'Physical feed units')
        data.append(z)
    a,b = data
    rows.same(np.repeat(a['mine_end'],8)-b['mine_start'],np.repeat(a['orders'],8)-b['old_order'])
    return {k:np.column_stack((np.repeat(a[k],8),b[k])) for k in FIELDS}


def compare(old,new):
    changes = {key:new[key]-old[key] for key in DIFF}
    rows.same(changes['gate']-changes['flex']-changes['picked'],
              changes['stock_change']-changes['q']+changes['gate']+.01*changes['prev_physical'],
              changes['mine_end']-changes['mine_start']-changes['mine_receipt']+changes['mine_use'],
              changes['physical']-changes['free']-changes['held']-changes['reserve'],
              changes['q_sc']-changes['own_sc']-changes['toll_sc'])
    out = {}
    for key,delta in changes.items():
        out[key] = dict(mean=delta.mean(0).tolist(),absolute=abs(delta).mean(0).tolist())
    for k,z in (('old',old),('new',new)):
        levels = z['mine_end']
        out[k] = dict(minimum=levels.min(0).tolist(),deviation=z['mine_deviation'].mean(0).tolist(),
                      receipt=z['mine_receipt'].mean(0).tolist(),use=z['mine_use'].mean(0).tolist(),
                      mean=levels.mean(0).tolist(),
                      stock_gain=(z['stock_change']>1.e-10).mean(0).tolist())
    return out


def pooled(details):
    """Keep signed effects and mean absolute effects. Minima are over the whole pilot."""
    return {key:{k:(np.min if k=='minimum' else np.mean)([z[key][k] for z in details],axis=0).tolist()
                 for k in details[0][key]} for key in details[0]}
