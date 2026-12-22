"""Recompute all archived full and omitted panels with standard library statistics."""
import argparse
from math import log
from pathlib import Path
from statistics import correlation, stdev

from .record import VERIFY, read, require, rows


def recompute(data,unit,kind,price):
    seq = {'growth':[],'premium':[],'forward':[]}
    for r in data:
        def value(k,t):
            p = float(r[k])
            return p if unit=='nominal' else p/float(r['cpi_'+t])
        a = value('previous','before')
        b = value('current','now')
        c = value('target','after')
        f = value(price,'after' if unit=='realized_cpi' else 'now')
        for tag,t,h in [('growth',b,a),('premium',f,b),('forward',c,b)]:
            seq[tag].append((t-h)/h if kind=='simple' else log(t)-log(h))
    return [(k,seq[x],seq[y]) for k,x,y in [
        ('now','growth','premium'),('next','premium','forward'),('serial','growth','forward')]]


def check(folder):
    j = read(folder/'audit.json')
    require(j==read(VERIFY/'lc_evidence_expiry_clock_20261222.json'),'Archive match')
    levels = rows(folder/'levels.csv',j['local_sha256']['levels.csv'])
    obs = rows(folder/'omissions.csv',j['local_sha256']['omissions.csv'])
    cols = ['sample','clock','units','change','price','pair','omitted']
    indexed = {tuple(r[k] for k in cols):r for r in obs}
    require(len(obs)==len(indexed),'Repeated origin')
    gap = []
    def difference(row,x,y):
        a,b = stdev(x),stdev(y)
        vals = [(a,'sd_x'),(b,'sd_y'),(b/a,'ratio'),(correlation(x,y),'corr')]
        gap.extend(abs(v-float(row[k])) for v,k in vals)
    for sample,cal in j['results'].items():
        n = {'chain':20,'extended':21}[sample]
        for clock,units in cal.items():
            z = [r for r in levels if r['clock']==clock][-n:]
            for u,methods in units.items():
                for kind,quotes in methods.items():
                    for price,pairs in quotes.items():
                        for label,a,b in recompute(z,u,kind,price):
                            difference(pairs[label],a,b)
                            for i,r in enumerate(z):
                                row = indexed.pop((sample,clock,u,kind,price,label,r['month']))
                                difference(row,a[:i]+a[i+1:],b[:i]+b[i+1:])
    require(not indexed and max(gap)<1.e-10 and len(gap)==43344,'Independent clock recomputation')
    return dict(omissions=len(obs),checks=len(gap),maximum_error=max(gap))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--folder',type=Path,required=True)
    print(check(cli.parse_args().folder))
