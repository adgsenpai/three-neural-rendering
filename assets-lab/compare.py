"""python3 compare.py OBJECT    Test views only. Compares each texture set, drawn without the network, with the live network."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, binary_erosion
obj, S = sys.argv[1], 512; H = Path(__file__).resolve().parent; W = H/'work'/obj; (H/'results').mkdir(exist_ok=True)
pic = lambda n: np.fromfile(W/n, np.uint8).reshape(S, S, 4)[::-1, :, :3]/255.
add = lambda n, k: np.fromfile(W/f'{n}.{k}', np.float16).reshape(S, S, 4)[::-1, :, :3].astype(float)
mask = lambda n: binary_erosion(np.fromfile(W/f'{n}.geo', np.float32).reshape(S, S, 4)[::-1, :, 0] > .5, iterations=2)
def fine(a, m): w = gaussian_filter(m.astype(float), 2.5)+1e-6; return (a-np.stack([gaussian_filter(a[..., c]*m, 2.5) for c in range(3)], -1)/w[..., None])
views = [(v, l) for v in range(12) for l in range(4)]; out = {}
def score(sets, kind):
    res, rows = {}, {s: [] for s in sets}
    for v, l in views:
        n = f't{v}l{l}'; m = mask(n); ys, xs = np.nonzero(m); box = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]; o = pic(n+'.pic'); live = np.clip(o+add(n, kind), 0, 1)[box]; o = o[box]; m = m[box]; fl = fine(live, m)[m]
        for s in sets: a = o if s == 'original' else pic(f'{n}-{s}.pic')[box]; fa = fine(a, m)[m]; rows[s].append((l, ((a-live)[m]**2).mean(), ((fa-fl)**2).mean(), 0, (fa**2).mean()/(fl**2).mean()))
    for s in sets:
        r = np.array(rows[s]); pick = lambda q: dict(rmse=round(float(np.sqrt(r[q, 1].mean())), 4), psnr=round(float(-10*np.log10(r[q, 1].mean())), 2), fine_rmse=round(float(np.sqrt(r[q, 2].mean())), 4), e=float(r[q, 1].mean()), f=float(r[q, 2].mean()))
        res[s] = {'known_lights': pick(r[:, 0] < 3), 'new_light': pick(r[:, 0] == 3), 'all': pick(r[:, 0] >= 0), 'sharpness_vs_live': round(float(np.sqrt(r[:, 4].mean())), 3)}
    for s in res:
        for g in ('known_lights', 'new_light', 'all'): q = res[s][g]; b = res['original'][g]; q['share_of_change_recovered'] = round(1-q['e']/b['e'], 3); q['share_of_fine_change_recovered'] = round(1-q['f']/b['f'], 3)
    for s in res:
        for g in ('known_lights', 'new_light', 'all'): res[s][g].pop('e'); res[s][g].pop('f')
    return res
have = lambda s: (W/f't11l3-{s}.pic').exists()
out['film_change'] = score(['original']+[s for s in ('plain', 'gain', 'onelight', 'mean', 'robust', 'relit', 'grain') if have(s)], 'local')
if have('raw_robust'): out['full_output'] = score(['original', 'raw_gain', 'raw_robust'], 'raw')
if (W/'look3.raw').exists():   # the same view, run twice with a different number of looks: is the grain at least repeatable?
    n = 't1l0'; m = mask(n); a, b = (fine(add(f'look{k}', 'local'), m)[m].ravel() for k in (3, 8)); out['grain_agreement_same_view_two_runs'] = round(float(np.corrcoef(a, b)[0, 1]), 3); print('same view twice, grain agreement', out['grain_agreement_same_view_two_runs'])
out['bake'] = json.loads((W/'bake.json').read_text()); (H/'results'/f'{obj}.json').write_text(json.dumps(out, indent=1))
for k in ('film_change', 'full_output'):
    for s, r in out.get(k, {}).items(): print(f"{k:12s}{s:11s} sharp {r['sharpness_vs_live']:.2f} | "+' | '.join(f"{g[:5]} psnr {r[g]['psnr']:5.2f} rec {r[g]['share_of_change_recovered']:+.2f} fine {r[g]['share_of_fine_change_recovered']:+.2f}" for g in ('known_lights', 'new_light', 'all')))
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
def sheet(rows, heads, name, box=None, zoom=1):
    cells = []
    for r in rows: cells.append(np.hstack([np.asarray(Image.fromarray((np.clip(a if box is None else a[box[1]:box[3], box[0]:box[2]], 0, 1)*255).astype(np.uint8)).resize((S*zoom, S*zoom) if box is None else (S, S), Image.LANCZOS)) for a in r]))
    im = Image.fromarray(np.vstack(cells)); c = Image.new('RGB', (im.width, im.height+32), (18, 18, 20)); c.paste(im, (0, 32)); d = ImageDraw.Draw(c); w = im.width//len(heads); [d.text((i*w+10, 4), h, font=font, fill=(235, 235, 235)) for i, h in enumerate(heads)]; c.save(H/'results'/name, quality=88)
def row(v, l, s='robust', kind='local'):
    n = f't{v}l{l}'; o = pic(n+'.pic'); live = np.clip(o+add(n, kind), 0, 1); a = pic(f'{n}-{s}.pic'); m = mask(n)[..., None]; return [o, a, live, .5+3*(live-o)*m, .5+3*(live-a)*m]
heads = ['Original', 'Baked, network off', 'Live network', 'Change wanted x3', 'Still missing x3']
sheet([row(v, l) for v, l in ((0, 0), (4, 3), (9, 1))], heads, f'{obj}-views.jpg')
sheet([[r[i] for r in (row(1, l) for l in range(4))] for i in range(3)], ['Light 1', 'Light 2', 'Light 3', 'Light 4, never baked'], f'{obj}-light.jpg')
m = mask('t0l0'); ys, xs = np.nonzero(m); cx, cy = (int(xs.mean()), int(ys.min()+.3*(ys.max()-ys.min()))); x0, y0 = np.clip(cx-90, 0, S-180), np.clip(cy-90, 0, S-180); B = (x0, y0, x0+180, y0+180); sheet([row(0, 0), row(0, 3)], heads, f'{obj}-close.jpg', B)
if have('grain'): sheet([[r[0], r[1], row(0, l, 'grain')[1], r[2]] for l in (0, 3) for r in [row(0, l)]], ['Original', 'Baked: what views agree on', 'Baked + grain of one view', 'Live network'], f'{obj}-grain.jpg', B)
if have('raw_robust'): sheet([row(v, l, 'raw_robust', 'raw') for v, l in ((0, 0), (4, 3))], heads, f'{obj}-full-output.jpg')
tex = lambda n: np.asarray(Image.open(W/f'{n}.png').convert('RGB').resize((S, S), Image.LANCZOS))/255.
sheet([[tex(n) for n in ('plain_map', 'robust_map', 'change', 'uncertainty')]], ['Original colour map', 'Baked colour map', 'Agreed change, grey = none', 'Disagreement, bright = high'], f'{obj}-textures.jpg')
