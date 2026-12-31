"""Fit a compact RGB residual model from paired images or independent analytic targets."""
import json,sys
import numpy as np
from PIL import Image
rng=np.random.default_rng(5060)
def pair(i):
    x,y=[np.asarray(Image.open(f'pairs/{v}{i}.png'),dtype=float)[:,:,:3]/255 for v in ['off','on']]
    p=np.pad(x,((1,1),(1,1),(0,0)),mode='edge')
    blur=(p[:-2,1:-1]+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:])/4
    return np.concatenate([x,(x-blur)*3],axis=2).reshape(-1,6),(y-x).reshape(-1,3)
def fit(X,Y):
    w=rng.standard_normal((6,64))
    b=-(X[rng.integers(len(X),size=64)]*w.T).sum(1)+rng.normal(0,.05,64)
    h=np.maximum(X@w+b,0)
    o=np.linalg.solve(h.T@h+np.eye(64)*.3,h.T@Y)
    return dict(w=w.T.tolist(),b=b.tolist(),o=o.tolist())
if '--public' in sys.argv:
    x=rng.uniform(size=(40000,3))
    edge=rng.normal(0,.15,x.shape)
    y=x+.16*(x-.5)*4*x*(1-x)+.10*edge+[.025,.006,-.014]
    json.dump(fit(np.hstack([x,edge]),y-x),open('example.json','w'))
else:
    # Exclude scene three entirely and reserve angles six and seven for evaluation.
    def samples(i):
        return [a[::17].copy() for a in pair(i)]
    X,Y=[np.vstack(z) for z in zip(*(samples(s*8+j) for s in range(3) for j in range(6)))]
    json.dump(fit(X,Y),open('local.json','w'))
