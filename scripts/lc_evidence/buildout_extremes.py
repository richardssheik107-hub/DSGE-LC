"""Exploratory sharp bounds on monotone cohort profiles. No dated plant output is supplied."""

import numpy as np
from .buildout import CFG, EXIT, TOL, gap, project_matrix, check_residual
from .record import close, require


def room(months, q, u, first, end, half, d):
    """Capacity net of the smallest surviving earlier fleet and all subsequent upper limits."""
    s = 1-d
    t = np.arange(len(months))
    lo = q*100/(u+half)/s**t
    hi = q*100/(u-half)/s**t
    low_from_left = np.maximum.accumulate(lo)
    high_from_right = np.minimum.accumulate(hi[::-1])[::-1]
    require(np.all(high_from_right >= low_from_left), "Residual fleet incompatible even before project")
    a,b=months.index(first),months.index(end)
    require(0<a<b,"Service timing")
    # In date-zero units the new project is a monotone function times s**(-a).
    return (high_from_right[a:b+1]-low_from_left[a-1:b])*12*(s**a)


def threshold(f,lower,upper):
    if f(lower) >= 0:
        return lower
    require(f(upper)>=0,"Insufficient diagnostic bracket")
    for _ in range(48):
        mid=(lower+upper)/2
        if f(mid)>=0:
            upper=mid
        else:
            lower=mid
    return upper


def build(route):
    dates=[r["month"] for r in route]
    q=np.array([int(x["sc_t"]) for x in route])
    u=np.array([int(x["sc_pct"]) for x in route])
    size=20000
    rows,details=[],[]
    for start in CFG["anjufirst"]:
        for end in sorted(m for g in CFG["fullsets"].values() for m in g):
            n=gap(start,end)
            for key,d in EXIT.items():
                blocks=[]
                for half in (.5,.75,1.):
                    cut=room(dates,q,u,start,end,half,d)
                    step=dates[dates.index(start):dates.index(end)+1]
                    low=q*100/(u+half)
                    high=q*100/(u-half)
                    P=project_matrix(dates,start,end,d)/12
                    for v,month in enumerate(step):
                        # Vertices of the closed order simplex. These are limiting paths, not data.
                        g=np.r_[np.zeros(v),np.ones(n-v)]
                        # Recompute directly for a unit nominal plant before scaling it.
                        full=P@np.r_[g,1.]
                        i,j=np.triu_indices(len(dates),1)
                        f=(1-d)**(j-i)
                        increase=full[j]-f*full[i]
                        active=increase>1e-10
                        ratio=(high[j]-f*low[i])[active]/increase[active]
                        close(float(cut[v]),min(float(np.min(ratio)),min(high[full>0]/full[full>0])),1e-6)
                        require(check_residual(P*cut[v],g,low,high,d)<TOL,"Closed limit residual")
                        require(check_residual(P*(cut[v]+1),g,low,high,d)>0,"Nonbinding limit")
                        details.append(dict(first=start,full=end,exit=key,half_pp=half,step=month,
                                            max_annual_t=float(cut[v]),blocked=bool(cut[v]<size-TOL)))
                    blocks.append(int(np.count_nonzero(cut<size-TOL)))
                base=room(dates,q,u,start,end,.5,d)
                support=lambda h:min(room(dates,q,u,start,end,h,d))-size
                least=threshold(support,.5,1.5)
                j=int(np.argmin(base))
                rows.append(dict(first=start,full=end,exit=key,steps=n+1,blocked_half=blocks[0],
                                 blocked_three_quarters=blocks[1],blocked_one=blocks[2],
                                 tightest=step[j],guaranteed_t=float(base[j]),
                                 minimum_half_pp=float(least)))
    summary=[]
    for start in CFG["anjufirst"]:
        # Every allowed maturity month includes the same binding month. Test before collapsing.
        for key in EXIT:
            sub=[r for r in rows if r["first"]==start and r["exit"]==key]
            require(len(sub)==5, "Five dates")
            values={k:sub[0][k] for k in sub[0] if k not in ("full","steps")}
            require(all(all(z[k]==v for k,v in values.items()) for z in sub),"Different binding dates")
            summary.append(values)
    return dict(exploratory=True,capacity_t=size,conditional_limits=summary,
                closure_only=True,estimated_weights=False),{"阶跃极限检验.csv":details,"爬坡精度边界.csv":rows}
