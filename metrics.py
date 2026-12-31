import json,numpy as np
from PIL import Image
def stats(v):
    x=np.sort(v)
    return [round(float(x[int(np.ceil(len(x)*p))-1]),2) for p in (.5,.95,1)]+[int(sum(x>=20))]
rows=[]
for r in json.load(open('teacher.json'))['results']:
    s=r['id']
    l=[]
    for j in (6,7):
        a,b,c=[np.asarray(Image.open(f'pairs/{v}{s*8+j}.png'),dtype=float)[:,:,:3] for v in ('off','on','student')]
        assert min(x.std() for x in (a,b,c))>4
        l.append([np.abs(a-b).mean(),np.abs(c-b).mean(),np.abs(a-b).mean(axis=2).max()])
    rows.append(dict(id=s,wall=stats([f['wall'] for f in r['frames']]),gpu=stats([f['gpu'] for f in r['frames']]),mae=np.mean(l,axis=0)[:2].round(3).tolist()))
print(rows)
for w in [512,1280,1920]:
    print(w,stats([x for r in json.load(open('compact.json')) if r['width']==w for x in r['samples']]))
json.dump(rows,open('comparison.json','w'),indent=2)
