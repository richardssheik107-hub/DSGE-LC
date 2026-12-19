"""R7C-S. Fit one offline expansion around R7C on legacy synthetic states only."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
from . import switch_nodes as sn
from .record import HERE, digest, read, write_json, private_directory, require, fingerprints

w = sn.w
rational = w.rational
SPEC = HERE/'switch_scope.json'
PLAN = read(SPEC)
FILES = [*sn.FILES,SPEC,Path(__file__).resolve()]
OLD = 128*18+180*2
P,Q,R = np.array(list(combinations_with_replacement(range(12),3))).T


def cubic(z,det):
    y = np.column_stack([z[:,:10],1-det[:,1:]])
    products = y[:,P]*y[:,Q]*y[:,R]
    return products / det.prod(axis=1,keepdims=True)**6


class Switch(w.Candidate):
    def __init__(self,m,coef):
        super().__init__(m,w.unroll(coef[:OLD]))
        self.extra = coef[OLD:].copy()
        self.extra.setflags(write=False)

    def evaluate(self,z,only_price=False):
        if only_price:
            return super().evaluate(z,True)
        output = rational.evaluate_table(z,self.tables[0],7)
        levels = 1+output[:,rational.OWNERS]
        require(np.min(levels)>0,'Nonpositive consumption denominator')
        d = levels.prod(axis=1,keepdims=True)
        for j,u in enumerate(rational.POWERS,1):
            output += rational.evaluate_table(z,self.tables[j],7-2*j)/d**u
        shift = w.basis(z,levels) @ self.weights[:128]
        shift[:,[8,10]] += w.enrich(z,levels) @ self.weights[128:,[8,10]]
        shift[:,8] += cubic(z,levels) @ self.extra
        return output + self.offset/d**7 + shift


def design(lin):
    raw,d,z,det = lin
    y = cubic(z.reshape(-1,14),det.reshape(-1,3)).reshape(len(z),9,-1)
    return np.column_stack([w.matrix(lin),(d[:,:,:,8] @ y).reshape(len(raw)*18,-1)])


def fit(lin,ridge):
    n = len(lin[0])
    a = np.empty((18*n,OLD+len(P)))
    for i in range(0,n,128):
        a[i*18:(i+128)*18] = design(tuple(v[i:i+128] for v in lin))
    norm = np.sqrt(np.einsum('ij,ij->j',a,a))
    norm[:128*18].reshape(-1,18)[:,16:] *= 1e5
    require((norm>0).all(),'Empty columns')
    a /= norm
    gram = a.T@a
    gram.flat[::len(gram)+1] += ridge
    chol = cho_factor(gram)

    def solve(raw):
        v = cho_solve(chol,-(a.T@raw.ravel()))
        return v/norm,float(abs(raw+(a@v).reshape(raw.shape)).max())
    return solve


def freeze(base,cache,out,ridge=1e-10,steps=3):
    out = private_directory(out)
    hashes = fingerprints(FILES)
    src,pol,_ = sn.locations(base)
    m = w.original(src,pol)
    (x,*lin),groups = sn.load(cache)
    require(sum(groups.values())==len(x)==3502,'Unexpected development panel')
    raw = lin[0]
    print(groups,flush=True)
    solve = fit(lin,ridge)
    coef = np.zeros(OLD+len(P))
    log = []
    for _ in range(steps):
        delta,linear = solve(raw)
        coef += delta
        print('Linear residual',linear,flush=True)
        new = w.reduced(Switch(m,coef),x)
        log.append(dict(start=float(abs(raw).max()),linear=linear,actual=float(abs(new).max()),
                        peak_coefficient=float(abs(coef).max())))
        print(log[-1],flush=True)
        raw = new
    require(hashes==fingerprints(FILES) and np.isfinite(raw).all(),'Source or finite check failed')
    with (out/'weights.npy').open('xb') as f:
        np.save(f,coef,allow_pickle=False)
    info = dict(sha256_lf=hashes,cache=digest(cache/'index.json'),parent=digest(pol/'policy.json'),
                weights=digest(out/'weights.npy'),scope=digest(SPEC),groups=groups,steps=log,
                ridge=ridge,numpy=np.__version__,scipy=scipy.__version__,
                no_online_fit=True,economic_changes=False)
    write_json(out/'freeze.json',info)
    return info


def load(base,folder):
    src,pol,_ = sn.locations(base)
    info = read(folder/'freeze.json')
    require(info['parent']==digest(pol/'policy.json') and info['sha256_lf']==fingerprints(FILES)
            and digest(folder/'weights.npy')==info['weights'],'Changed solver or weights')
    coef = np.load(folder/'weights.npy',allow_pickle=False)
    require(coef.shape==(OLD+len(P),) and np.isfinite(coef).all(),'Weights')
    return Switch(w.original(src,pol),coef),info


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','cache','out'):
        cli.add_argument('--'+arg,type=Path,required=True)
    a = cli.parse_args()
    freeze(a.base,a.cache,a.out)
