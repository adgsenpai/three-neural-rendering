"""python3 bake.py OBJECT    Turns the network's change in many pictures into one texture, and measures what could not be baked.

Diffuse light cancels: where a pixel shows albedo*light + shine, (after - shine) / (before - shine) is the change of albedo alone,
whatever the light was. Each texel collects that ratio from every view and light that sees it. What they agree on goes into the
texture. What differs per light or per view is measured and left out."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
obj, N, S = sys.argv[1], 1024, 512; W = Path(__file__).resolve().parent/'work'/obj
img = lambda n, t, s=S: np.fromfile(W/n, t).reshape(s, s, 4)
dec = lambda c: np.where(c <= .04045, c/12.92, ((np.maximum(c, 0)+.055)/1.055)**2.4); enc = lambda c: np.where(c <= .0031308, c*12.92, 1.055*np.maximum(c, 1e-9)**(1/2.4)-.055)
Y = np.array([.2126, .7152, .0722], np.float32)
uv = {k: img('uv.'+k, np.float32, N) for k in ('pos', 'nor', 'tan', 'bit', 'use')}; used = (uv['use'][..., 0] == 1); idx = np.flatnonzero(used.ravel()); P = uv['pos'].reshape(-1, 4)[idx, :3]; G = uv['nor'].reshape(-1, 4)[idx, :3]; T = len(idx)
albedo = dec(img('uv.albedo', np.uint8, N).reshape(-1, 4)[idx, :3]/255.).astype(np.float32); meta = json.loads((W/'train.json').read_text()); names = sorted(meta, key=lambda n: (meta[n]['light'], meta[n]['view'])); K = len(names); V = K//3
def project(vp, pts):
    q = pts @ np.array(vp, np.float32).reshape(4, 4).T[:, :3].T + np.array(vp, np.float32).reshape(4, 4).T[:, 3]; return (q[:, 0]/q[:, 3]*.5+.5)*S-.5, (q[:, 1]/q[:, 3]*.5+.5)*S-.5, q[:, 3]
def sample(a, x, y): return np.stack([map_coordinates(a[..., k], (y, x), order=1, mode='nearest') for k in range(a.shape[2])], 1)
ratios = {m: np.lib.format.open_memmap(W/f'ratio_{m}.npy', 'w+', np.float16, (K, T, 3)) for m in ('local', 'raw')}; weight = np.lib.format.open_memmap(W/'weight.npy', 'w+', np.float16, (K, T)); 
shade = np.zeros((3, T)); count = np.zeros((3, T))
for i, n in enumerate(names):
    m = meta[n]; x, y, z = project(m['vp'], P); geo = img(n+'.geo', np.float32); spec = img(n+'.spec', np.float16)[..., :3].astype(np.float32); pic = img(n+'.pic', np.uint8)[..., :3]/255.; before = dec(pic)-spec
    xi, yi = np.clip(x.round().astype(int), 0, S-1), np.clip(y.round().astype(int), 0, S-1); inside = (x > 4) & (x < S-5) & (y > 4) & (y < S-5)
    # Seen: on the object, nothing in front, and away from the outline.
    obj_in = geo[..., 0].copy(); edge = distance_transform_edt(obj_in > .5); near = np.abs(geo[yi, xi, 1]-z) < .012
    eye = np.array(m['eye'], np.float32)-P; cos = (G*eye).sum(1)/np.linalg.norm(eye, axis=1); ok = inside & near & (edge[yi, xi] > 1.5) & (cos > .2)
    w = np.where(ok, cos**2*(4.1/z)**2, 0); b = sample(before, x, y); w *= np.clip(b @ Y/.02, 0, 1)*(pic[yi, xi].max(1) < .97)   # no information in black or clipped pixels
    for k in ratios:
        after = dec(np.clip(pic+img(f'{n}.{k}', np.float16)[..., :3], 0, 1))-spec; ratios[k][i] = np.clip(sample(after, x, y)/np.maximum(b, .004), .02, 8)
    weight[i] = w; shade[m['light']] += np.where(w > 0, b @ Y/np.maximum(albedo @ Y, .01), 0); count[m['light']] += w > 0
    if i % 24 == 0: print(n, 'texels seen', round(float((w > 0).mean()), 3), flush=True)
def wmedian(v, w, axis=0):
    o = np.argsort(v, axis); c = np.cumsum(np.take_along_axis(w, o, axis), axis); k = (c >= c[-1:]/2).argmax(axis); return np.take_along_axis(np.take_along_axis(v, o, axis), k[None], axis)[0]
report = {'views': V, 'lights': 3, 'texels': T, 'unseen': 0.}
def fill(values, good):   # back to a picture; gaps and borders take the nearest good texel
    a = np.zeros((N*N, values.shape[1]), np.float32); a[idx] = values; g = np.zeros(N*N, bool); g[idx] = good; near = distance_transform_edt(~g.reshape(N, N), return_distances=False, return_indices=True); return a.reshape(N, N, -1)[tuple(near)]
up = lambda c: np.exp(np.stack([np.asarray(Image.fromarray(c[..., k].astype(np.float32)).resize((2*N, 2*N), Image.BILINEAR)) for k in range(3)], -1))
save = lambda a, n: Image.fromarray((np.clip(a, 0, 1)*255+.5).astype(np.uint8)).save(W/n)
for kind in ('local', 'raw'):
    med = np.ones((T, 3), np.float32); mean = med.copy(); per = np.zeros((3, T, 3), np.float32); pw = np.zeros((3, T), np.float32); unc = np.zeros(T, np.float32); parts = np.zeros((T, 4), np.float32); single = med.copy()
    for s in range(0, T, 40000):
        e = slice(s, s+40000); w = weight[:, e].astype(np.float32); r = np.log(np.maximum(ratios[kind][:, e].astype(np.float32), .02)); lum = r @ Y; n = (w > 0).sum(0)
        # Two rounds: take the median, then drop samples more than 3 robust deviations away from it and average the rest.
        m = np.stack([wmedian(r[..., c], w) for c in range(3)], -1); d = np.abs(r-m) @ Y; mad = wmedian(d, w)+.01; keep = w*(d < 3*1.48*mad); tot = keep.sum(0)+1e-9
        med[e] = (r*keep[..., None]).sum(0)/tot[:, None]; mean[e] = np.log((np.exp(r)*w[..., None]).sum(0)/(w.sum(0)+1e-9)[:, None]+1e-9); unc[e] = 1.48*mad
        one = w[:V]; single[e] = np.log((np.exp(r[:V])*one[..., None]).sum(0)/(one.sum(0)+1e-9)[:, None]+1e-9)
        L = keep.reshape(3, V, -1); R = (r*keep[..., None]).reshape(3, V, -1, 3); pw[:, e] = L.sum(1); per[:, e] = R.sum(1)/(L.sum(1)+1e-9)[..., None]
        # Where does the change come from? Split its energy, per texel: shared / light / view.
        q = lum; g = (q*w).sum(0)/(w.sum(0)+1e-9); pl = (q*w).reshape(3, V, -1).sum(1)/(w.reshape(3, V, -1).sum(1)+1e-9); wl = w.reshape(3, V, -1).sum(1)/(w.sum(0)+1e-9); parts[e, 0] = g; parts[e, 1] = (wl*(pl-g)**2).sum(0); parts[e, 2] = ((q-np.repeat(pl, V, 0).reshape(3, -1, pl.shape[1]).reshape(K, -1))**2*w).sum(0)/(w.sum(0)+1e-9); parts[e, 3] = n
    good = (parts[:, 3] >= 6); base = float((parts[good, 0]).mean()); E = [base**2, float(((parts[good, 0]-base)**2).mean()), float(parts[good, 1].mean()), float(parts[good, 2].mean())]; E = [v/sum(E) for v in E]
    report[kind] = {'same_gain_everywhere': round(E[0], 3), 'fixed_per_texel': round(E[1], 3), 'depends_on_light': round(E[2], 3), 'depends_on_view': round(E[3], 3), 'median_uncertainty_log': round(float(np.median(unc[good])), 3), 'mean_gain': np.exp(med[good].mean(0)).round(3).tolist()}; report['unseen'] = round(float(1-good.mean()), 3)
    tag = '' if kind == 'local' else 'raw_'
    # Where views disagree, trust the change less and fall back to the neighbourhood's.
    smooth = fill(med, good); smooth = np.stack([gaussian_filter(smooth[..., c], 12) for c in range(3)], -1); conf = 1/(1+(fill(unc[:, None], good)/.35)**4); full = fill(med, good); final = smooth+(full-smooth)*conf; A = dec(img('uv.albedo2', np.uint8, 2*N)[..., :3]/255.).astype(np.float32)   # the 1K change is laid over the original 2K map
    save(enc(A*up(final)), tag+'robust_map.png'); save(enc(A*np.exp(med[good].mean(0))), tag+'gain_map.png')
    if kind == 'local':
        save(enc(A), 'plain_map.png'); save(enc(A*up(fill(mean, good))), 'mean_map.png'); u = fill(unc[:, None], good)[..., 0]; save(u/.5, 'uncertainty.png'); save(.5+final, 'change.png')
        one = (weight[:V] > 0).sum(0) >= 2; save(enc(A*up(fill(single, one))), 'onelight_map.png')
        # Lit-and-shadow test: can what differs between the lights be explained by a small tilt of the surface? Least squares on
        # log brightness per light = log gain + log of the sun term for a tilted normal, linearised, held back towards no tilt.
        uw = json.loads((W/'unwrap.json').read_text()); nm = img('uv.normal', np.uint8, N).reshape(-1, 4)[idx, :3]/127.5-1; sc = uw['scale']; norm = lambda a: a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
        t = norm(uv['tan'].reshape(-1, 4)[idx, :3]); bt = norm(uv['bit'].reshape(-1, 4)[idx, :3]); ns = norm(t*nm[:, :1]*sc[0]+bt*nm[:, 1:2]*sc[1]+G*nm[:, 2:])
        H, B = np.zeros((T, 3, 3)), np.zeros((T, 3)); suns = []; report['ambient_over_sun'] = []
        for l in range(3):
            sd = np.array(uw['suns'][l]['dir'], np.float32); x, y, z = project(uw['suns'][l]['vp'], P); z = ((np.array(uw['suns'][l]['eye'], np.float32)-P)*sd).sum(1); g = img(f'uv.sun{l}', np.float32); lit = (np.abs(g[np.clip(y.round().astype(int), 0, S-1), np.clip(x.round().astype(int), 0, S-1), 1]-z) < .03); nl = np.maximum((ns*sd).sum(1), 0)*lit
            light = shade[l]/np.maximum(count[l], 1); have = (count[l] > 0) & ((albedo @ Y) > .03); dark = np.median(light[have & (nl == 0)]); amb = dark/max(np.median((light[have & (nl > .5)]-dark)/nl[have & (nl > .5)]), 1e-3); report['ambient_over_sun'].append(round(float(amb), 3)); suns.append(nl)
            D = amb+nl; row = np.stack([np.ones(T), (t @ sd)*(nl > 0)/D, (bt @ sd)*(nl > 0)/D], 1); c = pw[l]/(pw.sum(0)+1e-9); H += c[:, None, None]*row[:, :, None]*row[:, None, :]; B += c[:, None]*row*(per[l] @ Y)[:, None]
        H += np.diag([1e-4, .15, .15]); q = np.linalg.solve(H, B[..., None])[..., 0]; tilt = np.clip(q[:, 1:], -.35, .35); ok = good & ((pw > 0).sum(0) == 3)
        base = nm/np.maximum(nm[:, 2:], .2); out = norm(np.concatenate([base[:, :2]+tilt*np.array(sc), np.ones((T, 1))], 1)); out = np.where(ok[:, None], out, norm(nm)); save(fill(out, np.ones(T, bool))*.5+.5, 'relit_normal.png')
        chroma = med-(med @ Y)[:, None]; gain = np.where(ok, q[:, 0], med @ Y); save(enc(A*up(fill(chroma+gain[:, None], good))), 'relit_map.png'); report['tilt_degrees_median'] = round(float(np.degrees(np.median(np.linalg.norm(tilt[ok], axis=1)))), 2)
        # Are shadows baked in? A clean change must not follow the sun: correlation with the first sun's shading.
        c = lambda a: round(float(np.corrcoef(a[good & one] @ Y, suns[0][good & one])[0, 1]), 3); report['follows_sun_1'] = {'one_light': c(single), 'three_lights_robust': c(med)}
        # Is the fine grain the same from view to view? High-pass the change in texture space and correlate pairs of views, same light.
        def grain(i, light_free=None):
            r = np.log(np.maximum(ratios['local'][i].astype(np.float32), .02)) @ Y; ok = weight[i] > .1; a = np.zeros(N*N, np.float32); g = a.copy(); a[idx] = np.where(ok, r, 0); g[idx] = ok; a, g = a.reshape(N, N), g.reshape(N, N); return (a-gaussian_filter(a, 4)/(gaussian_filter(g, 4)+1e-6)).ravel()[idx], ok & (gaussian_filter(g, 4).ravel()[idx] > .9)
        pairs = []
        for i in range(0, V, 4):
            for j in range(i+1, V):
                if ((weight[i] > .1) & (weight[j] > .1)).mean() > .1: a, oa = grain(i); q, oq = grain(j); both = oa & oq; pairs.append(np.corrcoef(a[both], q[both])[0, 1]); break
        report['grain_agreement_between_views'] = round(float(np.median(pairs)), 3) if pairs else None
        # Look instead of match: agreed change for the broad part, grain copied from the one view that sees each texel best.
        best = weight[:].argmax(0); g = np.zeros(T, np.float32)
        for i in np.unique(best): a, oa = grain(i); q = (best == i) & oa; g[q] = a[q]
        save(enc(A*up(final+np.clip(fill(g[:, None], good), -.5, .5))), 'grain_map.png')
(W/'bake.json').write_text(json.dumps(report, indent=1)); print(json.dumps(report, indent=1))
