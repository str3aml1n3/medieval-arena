"""Builds the archer and the wizard from their drawings (art/<who>), as glTF.

Run:  python tools/build_cast.py archer      (numpy scipy numba Pillow xatlas fast-simplification opencv-python-headless; 2 min)
Writes models/<who>.glb, textures/<who>-color, -normal, -metal.jpg (clothes) and <who>-skin-color, -normal, -metal.jpg (head,
hands, hair).

Clothes and hair were measured off the drawings (cast_shape.py), the head is pulled onto them (cast_head.py), the hands are
bent round a handle (cast_hand.py). Here the drawings' folds and locks are pressed into the shape, the shape is thinned,
unwrapped, painted by projecting the drawings back on, and tied to the same joints as the hero (see build_hero.py for what
travels in the file): each point knows its garment, so a robe hangs between the legs, and _SWING says how much it swings.
"""
import json, math, os, pathlib, struct, sys, time
import numpy as np, cv2, xatlas, fast_simplification
from PIL import Image
from scipy import ndimage as nd, sparse
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cast_shape as cs, cast_head, cast_hand
from cast_shape import _fill, ease, turned

ROOT = pathlib.Path(__file__).resolve().parent.parent; WHO = sys.argv[1]; ART = ROOT / 'art' / WHO; T0 = time.time(); LIFT = .045
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
say = lambda *a: print('%5.0fs' % (time.time() - T0), *a, flush=True)
split = lambda q: np.concatenate([q[:, :3], q[:, [0, 2, 3]]]) if q.shape[1] == 4 else q
J_ = {'archer': dict(Shoulder=(.205, 1.43, -.036), Elbow=(.308, 1.185, -.044), Hand=(.378, .968, .010), Hip=(.095, .90, -.02), Knee=(.125, .485, -.025)),
      'wizard': dict(Shoulder=(.190, 1.42, -.015), Elbow=(.262, 1.165, .004), Hand=(.291, .925, .060), Hip=(.090, .90, -.01), Knee=(.120, .485, -.02))}[WHO]
J_ = {k: np.array(v) for k, v in J_.items()}
BUDGET = {'archer': dict(core=15000, arms=7000, drape=12000, collar=900, hair=11000), 'wizard': dict(core=14000, arms=6000, drape=8000, hat=3000, hair=17000)}[WHO]
SKIN = ('head', 'eye', 'hand', 'hair', 'beard', 'brow')         # these wear the second sheet
METAL = ('buckle', 'brooch', 'stud', 'hatbuckle'); HAND = {'archer': ((945, 1125), (560, 695)), 'wizard': ((1020, 1215), (465, 595))}[WHO]; LEATHER = ('jerkin', 'belt', 'sheath', 'handle', 'boot', 'cuff', 'foot', 'sole', 'bracer', 'pauldron', 'strap', 'bootstrap', 'hatband'); HAIR = ('hair', 'beard', 'brow')


def normals(v, t):
    f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); return unit(np.stack([sum(np.bincount(t[:, k], f[:, a], len(v)) for k in range(3)) for a in range(3)], 1))


def raster(v, t, view):
    """-> triangle, depth and weights of every pixel of a level view"""
    q = v @ view.T.T; return _fill(np.stack([(q[:, 0] + view.off + view.half) / view.px, (view.top - q[:, 1]) / view.px, q[:, 2]], 1).astype(np.float64), t.astype(np.int64), view.w, view.h)


class View:
    """one drawing, on its measured canvas"""
    def __init__(self, name, file, yaw, px, half, top, off=0, mirror=False):
        self.name, self.px, self.half, self.top, self.off, self.mirror, self.T = name, px, half, top, off, mirror, turned(yaw); self.im = np.asarray(Image.open(ART / file).convert('RGB'), np.float32) / 255; self.h, self.w = self.im.shape[:2]
        void = nd.binary_dilation(nd.binary_opening(self.im.max(-1) < .04, iterations=6), iterations=14); i = nd.distance_transform_edt(void, return_distances=False, return_indices=True); self.im = self.im[tuple(i)]; self.good = ~void if 'head' in file else np.ones((self.h, self.w), bool); self.good[:3] = self.good[-3:] = self.good[:, :3] = self.good[:, -3:] = False

    def see(self, v, t):
        """what of the shape stands where in this view"""
        v = v * [-1, 1, 1] if self.mirror else v; t = t[:, ::-1] if self.mirror else t; self.id, self.deep, _ = raster(v, t, self); here = self.id >= 0; self.here = here
        self.inside = np.where(self.good, nd.distance_transform_edt(here), 0).astype(np.float32); self.inside = np.minimum(self.inside, nd.distance_transform_edt(self.good)).astype(np.float32); D = np.where(here, self.deep, -.4); self.step = nd.maximum_filter(np.abs(D - nd.gaussian_filter(D, 2)), 5).astype(np.float32)

    def align(self, kind_of, shade):
        """finds out by how many pixels each line of the drawing lies beside the shape's, and moves the drawing there"""
        k = kind_of(self.id); guide = np.full((self.h, self.w, 3), np.median(self.im[:8, self.w // 3:self.w * 2 // 3].reshape(-1, 3), 0), np.float32)
        for n in np.unique(k[self.here]):
            m = (k == n) & self.here; core = m & (self.inside > 6) & self.good; guide[m] = np.median(self.im[core if core.sum() > 50 else m], 0)
        guide[self.here] *= (shade[self.here] if shade is not None else np.ones(self.here.sum()))[:, None]; g = lambda a: cv2.GaussianBlur(cv2.cvtColor(np.uint8(np.clip(a, 0, 1) * 255), cv2.COLOR_RGB2GRAY), (0, 0), 2.5)
        lim = .016 / self.px; dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); flow = cv2.GaussianBlur(np.clip(dis.calc(g(guide), g(np.where(self.good[..., None], self.im, guide)), None), -lim, lim), (0, 0), .009 / self.px); yy, xx = np.mgrid[:self.h, :self.w].astype(np.float32)
        flow *= (1 - cv2.GaussianBlur(nd.binary_dilation(k == kind_of.head, iterations=int(.006 / self.px)).astype(np.float32), (0, 0), .004 / self.px))[..., None]   # the head was pulled onto the drawing already
        self.im = cv2.remap(self.im, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def relief(self):
        mm = .001 / self.px; grey = np.log(np.maximum(self.im.mean(-1), .03)); self.bump = (nd.gaussian_filter(grey, 1.1 * mm) - nd.gaussian_filter(grey, 16 * mm)).astype(np.float32); fine = nd.gaussian_filter(grey, max(.5 * mm, .8)) - nd.gaussian_filter(grey, 7 * mm); r, g, b = np.moveaxis(self.im, -1, 0); lum = self.im.mean(-1); soft = lambda m, a: nd.gaussian_filter(nd.binary_dilation(m & self.good, iterations=int(a / self.px)).astype(np.float32), .002 / self.px); self.flesh = soft(nd.binary_opening((r > 1.28 * b) & (r > 1.12 * g) & (lum > (.40 if WHO == 'archer' else .36)), iterations=int(.004 / self.px)), .006); self.dark = soft(lum < .36, .004)
        if self.name in ('side', 'other'): y, x = HAND; self.flesh[y[0]:y[1], x[0]:x[1]] = 1        # the drawn hand hangs in front of the coat
        self.sy, self.sx = (a.astype(np.float32) / self.px for a in np.gradient(fine))

    def at(self, p, n):
        """-> where points p are in the drawing, and how well it shows them"""
        if self.mirror: p, n = p * [-1, 1, 1], n * [-1, 1, 1]
        q = p @ self.T.T; c, r = (q[:, 0] + self.off + self.half) / self.px, (self.top - q[:, 1]) / self.px; ok = (c > 3) & (c < self.w - 4) & (r > 3) & (r < self.h - 4); rc = [np.clip(r, 0, self.h - 1), np.clip(c, 0, self.w - 1)]
        self.rc = rc; d = nd.map_coordinates(self.deep, [np.round(rc[0]), np.round(rc[1])], order=0); facing = n @ self.T[2]; edge = self.pick(self.inside) * self.px
        return np.clip((facing - .10) / .9, 0, 1) ** 3 * (q[:, 2] > d - .008 - .02 * (1 - np.clip(facing, 0, 1))) * ok * (ease(edge, .004, .018) if 'head' in self.name and self.name[0] == 'f' else ease(edge, .0015, .010)) * (1 - .8 * ease(self.pick(self.step), .006, .03))

    def pick(self, a): return nd.map_coordinates(a, self.rc, order=1) if a.ndim == 2 else np.stack([nd.map_coordinates(a[..., k], self.rc, order=1) for k in range(3)], 1)
    def slope(self): s = -self.pick(self.sx)[:, None] * self.T[0] + self.pick(self.sy)[:, None] * self.T[1]; return s * [-1, 1, 1] if self.mirror else s


def drawings():
    yaw, off = (-np.pi / 2, 0) if WHO == 'archer' else (np.pi / 2, -.01); half, top, fix = (.21, 1.92, .00035) if WHO == 'archer' else (.25, 2.02, .00035); out = []
    for name, y, o, mir in (('front', 0, 0, False), ('side', yaw, off, False), ('other', yaw, off, True), ('back', np.pi, 0, False)):
        f = 'side' if name == 'other' else name; out.append(View(name, f + '.jpg', y, .0011, .66, 1870 * .0011, o, mir)); out.append(View(name + ' head', f + '-head.jpg', y, fix, half, top, o, mir))
    return out


# ------------------------------------------------------------------ the shape
def beard(v, q, views):
    """the archer's beard is short: his jaw stands out where the drawing is dark"""
    t = split(q); n = normals(v, t); f = next(a for a in views if a.name == 'front head'); s = next(a for a in views if a.name == 'side head'); d = 0
    for view, side in ((f, 0), (s, 1)):
        p, m = (v, n) if not side else (v * np.where(v[:, :1] > 0, [-1, 1, 1], [1, 1, 1]), n * np.where(v[:, :1] > 0, [-1, 1, 1], [1, 1, 1])); view.see(v, t); view.at(p, m); c = view.pick(nd.gaussian_filter(view.im, (5, 5, 0))); k = ease(-c.mean(1), -.34, -.22); d = d + k * (ease(np.abs(n[:, 0]), .45, .75) if side else 1 - ease(np.abs(n[:, 0]), .45, .75))
    y, z = v[:, 1], v[:, 2]; zone = ease(-y, -1.702, -1.690) * ease(z, .035, .055) * ease(y, 1.585, 1.61); lip = np.exp(-((y - 1.676) / .0055) ** 2 - (v[:, 0] / .027) ** 2); d = np.clip(d, 0, 1) * zone * (1 - lip) * (.0035 + .0075 * ease(-y, -1.668, -1.640))
    A = near(len(v), t); d = A @ (A @ d); v = v + n * d[:, None] + np.array([0, -1, .1]) * (d * .7 * ease(-y, -1.645, -1.62))[:, None]; return v, d


def near(n, t, share=.5):
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); a = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); a.data[:] = 1; return (1 - share) * sparse.identity(n) + share * sparse.diags(1 / np.maximum(np.asarray(a.sum(1)).ravel(), 1)) @ a


def shape(views):
    """-> the parts: name, thin mesh, fine mesh, garments"""
    cache = pathlib.Path(os.environ.get('CACHE', '/nonexistent')) / f'{WHO}-layers.npz'; parts = []
    if cache.exists() and cache.stat().st_mtime > (ROOT / 'tools/cast_shape.py').stat().st_mtime: z = np.load(cache); L = {k: [z[f'{k}_{a}'] for a in 'vqk'] for k in BUDGET}
    else:
        L = {k: s.mesh() for k, s in getattr(cs, WHO)().items()}
        if cache.parent.exists(): np.savez(cache, **{f'{k}_{a}': x for k, l in L.items() for a, x in zip('vqk', l)})
    say('clothes', {k: len(l[0]) for k, l in L.items()}); hv, hq, eyes = cast_head.head(WHO); bd = np.zeros(len(hv))
    if WHO == 'archer': hv, bd = beard(hv, hq, views)
    V, T, K, n = [], [], [], 0
    for v, q, k in [*L.values(), (hv, hq, np.full(len(hv), 'head'))]: V.append(v); T.append(split(q) + n); K.append(k); n += len(v)
    V, T, K = np.concatenate(V), np.concatenate(T), np.concatenate(K); names, Ki = np.unique(K, return_inverse=True); N = normals(V, T); light = .62 + .45 * np.clip(N @ unit(np.array([0, .6, .2])) * .5 + .5, 0, 1)
    for w in views:
        kind_of = lambda i: np.where(i >= 0, Ki[T[np.maximum(i, 0), 0]], -1); kind_of.head = list(names).index('head'); w.see(V, T); w.align(kind_of, light[T[np.maximum(w.id, 0), 0]]); w.relief()
    # press the drawings' folds and locks into the clothes
    deep = np.select([np.isin(K, HAIR), np.isin(K, ('head', 'neck', 'brow')), np.isin(K, LEATHER), np.isin(K, METAL)], [.0036, 0, .0016, .001], .0042); D, W = np.zeros(len(V)), np.full(len(V), 1e-6)
    for w in views:
        s = w.at(V, N) ** 1.5 * (1.5 if 'head' in w.name else 1); D += s * np.clip(w.pick(w.bump), -.7, .5); W += s
    D = D / W * ease(W, .0, .15) * deep; V = V + N * D[:, None]; n = 0
    for name, (v, q, k) in L.items():
        m = len(v); fv = V[n:n + m]; t = split(q); tv, tt = fast_simplification.simplify(fv.astype(np.float32), t.astype(np.int32), target_count=BUDGET[name], agg=4); tt = tt.astype(np.int32); _, i = cKDTree(fv).query(tv)
        e = np.sort(np.concatenate([tt[:, [0, 1]], tt[:, [1, 2]], tt[:, [2, 0]]]), 1); _, lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(tv),) * 2), directed=False); big = np.bincount(lab)[lab] > 40; tt = tt[big[tt].all(1)]; use, inv = np.unique(tt, return_inverse=True)
        if name in ('core', 'drape'):                            # what hangs free is one sheet, seen from both sides: a lining would show through as it flutters
            fn, c, kk = np.cross(tv[tt[:, 1]] - tv[tt[:, 0]], tv[tt[:, 2]] - tv[tt[:, 0]]), tv[tt].mean(1), k[i][tt[:, 0]]; fn = unit(fn.astype(float)); out = (fn[:, [0, 2]] * unit(c[:, [0, 2]] - [0, .01])).sum(1); low = .98 if WHO == 'wizard' else .96
            tt = tt[~(((kk == 'cape') & (WHO == 'archer') & (fn[:, 2] > .1) & (c[:, 1] < 1.38)) | (np.isin(kk, ('jerkin', 'robe', 'hem', 'stole')) & (c[:, 1] < low) & (out < -.1)))]; use, inv = np.unique(tt, return_inverse=True)
        parts.append(dict(name=name, v=tv[use].astype(float), t=inv.reshape(-1, 3), fv=fv, fn=normals(fv, t), fk=k, k=k[i][use])); n += m
    parts.append(dict(name='head', v=hv, t=split(hq), fv=hv, fn=normals(hv, split(hq)), fk=np.full(len(hv), 'head'), k=np.full(len(hv), 'head'), beard=bd))
    ev = np.concatenate([a for a, _ in eyes]); et = np.concatenate([split(eyes[0][1]), split(eyes[1][1]) + len(eyes[0][0])]); parts.append(dict(name='eye', v=ev, t=et, fv=ev, fn=normals(ev, et), fk=np.full(len(ev), 'eye'), k=np.full(len(ev), 'eye')))
    h, q = cast_hand.hand(WHO); t = split(q); parts.append(dict(name='hand', v=h, t=t, fv=h, fn=normals(h, t), fk=np.full(len(h), 'hand'), k=np.full(len(h), 'hand')))
    say('thinned', {p['name']: len(p['t']) for p in parts}); return parts


# ------------------------------------------------------------------ the sheets
def unwrap(parts, size, zoom):
    at = xatlas.Atlas()
    for p in parts: at.add_mesh((p['v'] * zoom.get(p['name'], 1)).astype(np.float32), p['t'].astype(np.uint32), normals(p['v'], p['t']).astype(np.float32))
    c = xatlas.ChartOptions(); c.max_iterations = 2; o = xatlas.PackOptions(); o.resolution = size; o.padding = 4; o.bilinear = True; at.generate(c, o); say('sheet', at.width, at.height, 'filled %.2f' % at.utilization, 'pages', at.atlas_count)
    for i, p in enumerate(parts): vm, f, uv = at[i]; p['vm'], p['f'], p['uv'] = vm.astype(int), f.astype(int), uv * [at.width / max(at.width, at.height), at.height / max(at.width, at.height)]


SKINNED = {'archer': (.66, .44, .34), 'wizard': (.68, .47, .38)}[WHO]


def wrong(k, c, p):
    """colours that cannot belong to this garment: the drawing shows something else there"""
    r, g, b = np.maximum(c, .01).T; lum = c.mean(1); is_ = lambda *a: np.isin(k, a); skin = (r > 1.28 * b) & (r > 1.12 * g); bad = np.zeros(len(c), bool); grey = np.abs(r - b) < .05
    if WHO == 'archer':
        bad |= is_('head') & ((g > r) | (lum > .30) & (r < 1.22 * b)); bad |= is_('hair') & ((lum > .44) | (r < 1.15 * b)); bad |= is_('mantle', 'hood', 'cape', 'hose') & ((r > g * 1.02) | (lum > .5)); bad |= is_('jerkin', 'belt', 'pauldron', 'boot', 'cuff', 'foot', 'sheath') & ((g > r * 1.0) | (r < 1.2 * b) | (lum > .40)); bad |= is_('mantle', 'hood', 'cape') & ((g < b * 1.2) | (lum > .42)); bad |= is_('strap', 'handle') & (lum > .4); bad |= is_('sleeve', 'shirt') & (lum < .30); bad |= is_('bracer') & ((lum > .42) | (g > r * 1.05) | (r > 1.75 * b)); bad |= is_('neck') & (~skin | (lum < .3)); bad |= is_('shirt') & ((r > 1.5 * b) | (g > r)); bad |= is_('sole') & (lum > .4)
    else:
        bad |= is_('head') & (lum < .12 + .14 * (p[:, 1] < 1.69)); bad |= is_('robe', 'hem', 'stole', 'sleeve', 'cuffband', 'cape', 'capeband', 'hood', 'brim', 'hat') & (r > b * np.where(is_('hem', 'stole', 'cuffband', 'capeband'), 1.0, .88)); bad |= is_('robe', 'sleeve', 'cape', 'hood', 'brim', 'hat') & (lum > .42); bad |= is_('hair', 'beard', 'brow') & ((b > 1.25 * r) | skin | (lum < .16)); bad |= is_('belt', 'strap', 'hatband') & ((r < 1.1 * b) | (lum > .5)); bad |= is_('boot', 'foot', 'sole', 'bootstrap', 'wrist', 'hose') & ((lum > .42) | skin)
    return bad


def coat(p, n, k, views):
    """-> colour, slope: every drawing that shows a point has its say, the one it faces the loudest"""
    names, ki = np.unique(k, return_inverse=True); C, S, W = np.zeros((len(p), 3)), np.zeros((len(p), 3)), np.zeros(len(p)); got = []
    face = np.isin(k, ('head', 'beard', 'brow')) & (np.abs(p[:, 0]) < .062)
    for v in views:
        head = 'head' in v.name; w = v.at(p, n) * np.where(np.isin(k, SKIN + ('neck', 'shirt')) | (p[:, 1] > 1.60), 6 if head else .05, np.where(np.isin(k, ('jerkin', 'robe', 'stole', 'belt', 'sleeve')), .01, .35) if head else 1.0); w = w * np.where(face & (v.name[:5] == 'front'), 5, 1)
        c = v.pick(v.im); w = w * np.where(wrong(k, c, p), .001, 1) * np.where(np.isin(k, SKIN + METAL + ('neck', 'shirt', 'hatband')), 1, 1 - v.pick(v.flesh) * (p[:, 1] < 1.06))
        if WHO == 'archer': w = w * (1 - .999 * v.pick(v.dark) * ease(p[:, 1], 1.770, 1.778) * (k == 'head'))     # his fringe is not on his brow
        else: w = w * np.where((k == 'head') & (np.abs(p[:, 0]) < .060), ease(c[:, 0] / np.maximum(c[:, 2], .01), 1.20, 1.55), 1)
        got.append((w, c, v.slope()))
    base = np.zeros((len(names), 3)); best = np.argmax([w for w, _, _ in got], 0); top = np.take_along_axis(np.stack([w for w, _, _ in got]), best[None], 0)[0]; bc = np.take_along_axis(np.stack([c for _, c, _ in got]), best[None, :, None], 0)[0]
    for i in range(len(names)): m = (ki == i) & (top > .05); base[i] = np.median(bc[m], 0) if m.sum() > 50 else SKINNED
    for w, c, s in got:
        for i in range(len(names)):                              # each drawing chose its own light: bring them together
            m = (ki == i) & (w > .05)
            if m.sum() > 400 and names[i] != 'head': c[ki == i] *= np.clip(base[i] / np.maximum(np.median(c[m], 0), .01), .6, 1.6)
        off = np.linalg.norm(np.log(np.maximum(c, .03)) - np.log(np.maximum(base[ki], .03)), axis=1); w = w * np.where(np.isin(k, ('head', 'hood', 'stole', 'hem', 'capeband', 'cuffband') + METAL), 1, 1 - .9 * ease(off, 1.1, 1.9)); w = w ** np.where(np.isin(k, HAIR), 4, 2.2); C += c * w[:, None]; S += s * w[:, None]; W += w
    sure = ease(W, .004, .06); C /= np.maximum(W, 1e-6)[:, None]; S /= np.maximum(W, 1e-6)[:, None]; rng = np.random.default_rng(1)
    for i in range(len(names)):                                  # what no drawing shows is like the nearest of the same stuff that one does
        m = np.flatnonzero((ki == i) & (sure < .999)); s = np.flatnonzero((ki == i) & (sure > .9))
        if not len(m): continue
        if len(s) < 60: C[m] = base[i]; continue
        lo = p[ki == i].min(0) - .06; cell = ((p[s] - lo) / .008).astype(int); sz = ((p[ki == i].max(0) + .06 - lo) / .008).astype(int) + 1; flat = np.ravel_multi_index(cell.T, sz); at_ = ((p[m] - lo) / .008 - .5).T; fill, left = np.zeros((len(m), 3)), np.ones(len(m))
        for sg in (1.2, 3, 7, 16):
            vol = [nd.map_coordinates(nd.gaussian_filter(np.bincount(flat, a, np.prod(sz)).reshape(sz).astype(float), sg), at_, order=1, mode='nearest') for a in (None, *C[s].T)]; g = np.minimum(1, vol[0] / (.02 * len(s) / max(len(np.unique(flat)), 1))) ; g = np.where(vol[0] > 1e-9, g, 0) * left; fill += g[:, None] * np.stack(vol[1:], 1) / np.maximum(vol[0], 1e-9)[:, None]; left = left - g
        C[m] = C[m] * sure[m, None] + (fill + left[:, None] * base[i]) * (1 - sure[m, None])
    if WHO == 'archer' and 'head' in names:                      # and his brow is one even piece, without the shadow of the drawn fringe
        y, ax = p[:, 1], np.abs(p[:, 0]); h = (k == 'head') & (n[:, 2] > 0) & (p[:, 2] > .04); mid = h & (y > 1.772) & (y < 1.80) & (ax < .022); q = np.maximum(ease(y, 1.790, 1.806), ease(ax, .026, .042)) * ease(y, 1.768, 1.780); q = np.where(h, np.maximum(q, ease(ax, .058, .068) * ease(y, 1.752, 1.765)), 0)[:, None]
        C = C * (1 - q) + np.median(C[mid], 0) * .96 * q; S *= 1 - q
    S *= sure[:, None]
    for i, nme in enumerate(names):                              # the drawn light, where it lies wider than 8 cm, goes: the game lights him
        m = ki == i
        if m.sum() < 2000 or nme in METAL: continue
        lum = np.maximum(C[m].mean(1), .01); cell = np.round((p[m] - p[m].min(0)) / .02).astype(int) + 8; sz = cell.max(0) + 9; vol = lambda a: nd.gaussian_filter(np.bincount(np.ravel_multi_index(cell.T, sz), a, np.prod(sz)).reshape(sz), 2)[tuple(cell.T)]; low = vol(lum) / vol(np.ones(m.sum()))
        C[m] *= (np.clip(np.median(lum) / low, .5, 2) ** (.25 if nme == 'head' else .55))[:, None]
    return C, S, dict(zip(names, base))


def hands(p, n):
    """the fist's skin: the drawn hands are open, so only their colour can be used; knuckles, creases and nails follow the shape"""
    h = next(a for a in PARTS if a['name'] == 'hand'); v, t = h['v'], h['t']; A = near(len(v), t); hollow = ((A @ v - v) * h['fn']).sum(1) / .0011
    for _ in range(2): hollow = A @ hollow
    d, i = cKDTree(v).query(p, k=6, workers=-1); w = 1 / (d + 5e-4); c = (hollow[i] * w).sum(1) / w.sum(1); ref = np.array(SKINNED); rng = np.random.default_rng(3); F = rng.normal(size=(60, 3)) * 1100; ph = rng.uniform(0, 6.28, 60); grain = np.zeros(len(p)); g3 = np.zeros((len(p), 3))
    for f, a in zip(F, ph): u = p @ f + a; grain += np.sin(u); g3 += np.cos(u)[:, None] * f
    grain /= 60 ** .5; patch = np.sin(p @ [130, 90, 70] + 1) * np.sin(p @ [-60, 110, 120]); C = ref * (1 + .045 * grain + .05 * patch)[:, None]; knob = ease(-c, .15, .8)[:, None]; C = C * (1 - knob * np.array([.0, .14, .14])) * (1 - ease(c, .1, .9)[:, None] * np.array([.22, .36, .38])); return C, g3 * (.9 if WHO == 'archer' else 1.4) / 60 ** .5 * .05


def eyes(p):
    col = {'archer': np.array([.27, .25, .19]), 'wizard': np.array([.33, .37, .41])}[WHO]; e = next(a for a in PARTS if a['name'] == 'eye')['v']; C = np.zeros((len(p), 3))
    for s in (1, -1):
        c = (e[e[:, 0] * s > 0].min(0) + e[e[:, 0] * s > 0].max(0)) / 2; m = p[:, 0] * s > 0; d = p[m] - c - [0, .0004, 0]; r = np.hypot(d[:, 0], d[:, 1]); a = np.arctan2(d[:, 1], d[:, 0]); white = np.array([.70, .64, .60]) * (1 - .35 * ease(r, .006, .0125))[:, None] * (1 - .30 * ease(d[:, 1], -.001, .006))[:, None]
        iris = col * (.75 + .35 * np.sin(a * 23) * np.sin(a * 9 + 1) + .5 * ease(-r, -.0052, -.0025))[:, None] * (1 - .75 * ease(r, .0045, .0058))[:, None] * (1 - .35 * ease(d[:, 1], 0, .005))[:, None]; k = ease(r, .0054, .0061)[:, None]; q = iris * (1 - k) + white * k; q *= ease(r, .0017, .0024)[:, None]; C[m] = np.where((d[:, 2] > 0)[:, None], q, white)
    return C


def paint(parts, name, size, views):
    """every pixel of a sheet: where it lies, which way the fine shape faces there, and so its colour"""
    P, N0, K, F, UV, n = [], [], [], [], [], 0; where = []
    for p in parts: P.append(p['v'][p['vm']]); N0.append(normals(p['v'], p['t'])[p['vm']]); F.append(p['f'] + n); UV.append(p['uv']); where.append(np.full(len(p['vm']), p['name'])); n += len(p['vm'])
    P, N0, F, UV, where = map(np.concatenate, (P, N0, F, UV, where)); q = np.column_stack([UV * size - .5, np.zeros(len(UV))]); I, _, B = _fill(q.astype(np.float64), F.astype(np.int64), size, size); on = I >= 0; T = F[I[on]]; b = B[on][..., None]; p = (P[T] * b).sum(1); ns = unit((N0[T] * b).sum(1)); part = where[T[:, 0]]; nf, k = np.zeros_like(p), np.zeros(len(p), '<U10')
    for a in parts:
        m = part == a['name']; d, i = cKDTree(a['fv']).query(p[m], k=4, workers=-1); w = 1 / (d + 2e-4); x = unit((a['fn'][i] * w[..., None]).sum(1)); nf[m] = np.where(((x * ns[m]).sum(1) > .15)[:, None], x, ns[m]); k[m] = a['fk'][i[:, 0]]
    say(name, 'pixels', len(p)); C, S = np.zeros((len(p), 3)), np.zeros((len(p), 3)); h, e = part == 'hand', part == 'eye'; b = ~h & ~e; soft = unit(nf[b] * .35 + ns[b] * .65)
    C[b], S[b], base = coat(p[b], soft, k[b], views); say('painted')
    if h.any(): C[h], S[h] = hands(p[h], nf[h])
    if e.any(): C[e] = eyes(p[e])
    m = np.isin(k, METAL); l = C[m].mean(1); C[m] = np.array([.47, .37, .20]) * np.clip(l / max(np.median(l), .01) if m.any() else l, .45, 1.5)[:, None]
    strong = np.select([np.isin(k, ('head', 'hand')), np.isin(k, HAIR), np.isin(k, LEATHER)], [.0012, .0016, .0016], .0019); nn = unit(nf + np.clip(S * strong[:, None], -.8, .8))
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]; u1, u2 = UV[F[:, 1]] - UV[F[:, 0]], UV[F[:, 2]] - UV[F[:, 0]]; det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; det = np.where(np.abs(det) < 1e-14, 1e-14, det)[:, None]; tu, tv = ((e1 * u2[:, 1:] - e2 * u1[:, 1:]) / det)[I[on]], ((e2 * u1[:, :1] - e1 * u2[:, :1]) / det)[I[on]]
    X, Y = unit(tu - ns * (tu * ns).sum(1, keepdims=True)), unit(tv - ns * (tv * ns).sum(1, keepdims=True)); tan = unit(np.stack([(nn * X).sum(1), (nn * Y).sum(1), np.maximum((nn * ns).sum(1), .2)], 1))
    rough = np.select([k == 'eye', k == 'hand', k == 'head', np.isin(k, HAIR), np.isin(k, METAL), np.isin(k, LEATHER)], [.12, .62, .60, .80, .48, .62], .94); metal = np.where(np.isin(k, METAL), .85, 0.); lum = C.mean(1); rough = np.clip(rough - .2 * np.clip(S[:, 1] * 0 + lum - np.median(lum), -.2, .3) * np.isin(k, LEATHER), .1, 1); fill = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)

    def save(what, a, q, s=size):
        im = np.zeros((size, size, 3), np.float32); im[on] = a; im = im[tuple(fill)]; im = np.uint8(np.clip(im * 255 + .5, 0, 255)); Image.fromarray(im).resize((s, s), Image.LANCZOS).save(ROOT / 'textures' / f'{name}-{what}.jpg', quality=q, subsampling=0 if what == 'normal' else 2)
    save('color', C, 88); save('normal', tan * .5 + .5, 84); save('metal', np.stack([np.zeros(len(p)), rough, metal], 1), 80, size // 2); return dict(P=P, N=N0, F=F, UV=UV, K=np.concatenate([a['k'][a['vm']] for a in parts]), part=where)


# ------------------------------------------------------------------ tied to the joints
JOINTS = ['Hips', 'Spine', 'Neck', 'ShoulderL', 'ElbowL', 'HandL', 'ShoulderR', 'ElbowR', 'HandR', 'HipL', 'KneeL', 'HipR', 'KneeR']
LEGS = ('hose', 'boot', 'cuff', 'foot', 'sole', 'bootstrap')
lean = lambda a, b: math.atan2(b[0] - a[0], a[1] - b[1])
UP, FORE = lean(J_['Shoulder'], J_['Elbow']), lean(J_['Elbow'], J_['Hand'])
def rz(t): c, s = math.cos(t), math.sin(t); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def straighten(p, k):
    """the drawn men stand with their feet wide apart: under the hem the legs come in"""
    m = np.isin(k, LEGS); y = p[:, 1]; at = {'archer': ([0, .12, .47, .78], [.066, .064, .026, 0]), 'wizard': ([0, .12, .40, .8], [.034, .034, .022, 0])}[WHO]; q = p.copy(); q[m, 0] -= np.sign(p[m, 0]) * np.interp(y[m], *at) * ease(np.abs(p[m, 0]), 0, .05)
    if WHO == 'wizard': q[m, 2] -= .028 * ease(-y[m], -.7, -.2)
    return q


def follow(g, k, F):
    """-> how much each point follows each joint, and how much it swings"""
    J = JOINTS.index; ax, y, z = np.abs(g[:, 0]), g[:, 1], g[:, 2]; W = np.zeros((len(g), 13)); is_ = lambda *a: np.isin(k, a); p = np.stack([ax, y, z], 1); line = lambda o, e: (p - o) @ unit(e - o); a, b, h = J_['Shoulder'], J_['Elbow'], J_['Hand']
    limb = is_('sleeve', 'bracer', 'wrist', 'cuffband', 'hand'); plate, over = is_('pauldron'), is_('mantle') | is_('cape', 'capeband') & ((WHO == 'wizard') | (y > 1.40)); coat = is_('jerkin', 'robe')
    arm = np.where(limb, ease(line(a, b), -.07, .07), np.where(plate, .55 + .35 * ease(ax, .2, .3), np.where(over, .62 * ease(ax, .15, .30) * ease(y, 1.36, 1.42), np.where(coat, .45 * ease(ax, .14, .20) * ease(y, 1.28, 1.40), 0)))); arm = np.where(is_('bracer', 'cuffband', 'wrist', 'hand'), 1, arm)
    leg = is_(*LEGS) * ease(-y, -.97, -.86); skirt = is_('jerkin', 'robe', 'hem', 'stole', 'sheath', 'strap') & (y < 1.02); part = ease(g[:, 0], -.10, .10); lift = .88 * ease(-y, -.95, -.66) * skirt + .30 * ease(-y, -1.0, -.6) * is_('cape') * (WHO == 'archer')
    skull = np.where(is_('head', 'eye'), ease(y, 1.50, 1.60), np.where(is_('hat', 'hatband', 'hatbuckle', 'brim', 'brow'), 1, np.where(is_('hair'), np.where(y > 1.60, 1, ease(y, 1.50, 1.64)), np.where(is_('beard'), .35 + .65 * ease(y, 1.36, 1.60), np.where(is_('neck'), ease(y, 1.48, 1.60), np.where(is_('hood'), .15 * ease(y, 1.50, 1.58), 0))))))
    fore, hand, shin = ease(line(b, h), -.05, .05), np.where(is_('hand'), ease(line(h, h + unit(h - b)), -.035, .005), 0), ease(-y, -J_['Knee'][1] - .05, -J_['Knee'][1] + .05); trail = .5 * ease(-y, -.52, -.25) * (WHO == 'wizard') + 0
    for s, on, share in (('L', g[:, 0] >= 0, part), ('R', g[:, 0] < 0, 1 - part)):
        W[:, J('Shoulder' + s)] = arm * (1 - fore * limb) * on; W[:, J('Elbow' + s)] = arm * fore * limb * (1 - hand) * on; W[:, J('Hand' + s)] = arm * fore * limb * hand * on; own = leg * on; W[:, J('Hip' + s)] = own * (1 - shin) + lift * share * (1 - trail); W[:, J('Knee' + s)] = own * shin + lift * share * trail
    rest = np.clip(1 - W.sum(1) - skull, 0, 1); up = np.where(is_('cape') & (WHO == 'archer'), ease(y, .62, 1.30), ease(y, .97, 1.10)); up = np.where(is_('belt', 'buckle', 'stud', 'sheath', 'handle'), .35, up); W[:, 0], W[:, 1], W[:, 2] = rest * (1 - up), rest * up, skull
    swing = np.where(skirt & is_('jerkin', 'robe', 'hem', 'stole'), ease(-y, -.85, -.25) * .9, 0); swing = np.where(is_('cape') & (WHO == 'archer'), ease(-y, -1.42, -.60) * 1.25, swing); swing = np.where(is_('beard'), ease(-y, -1.56, -1.32) * .5, swing); swing = np.where(is_('hair') & (WHO == 'wizard'), ease(-y, -1.66, -1.54) * .35, swing)
    _, one = np.unique(np.round(g / 1e-5).astype(np.int64), axis=0, return_inverse=True); one = one.ravel(); m = one.max() + 1; V, c = np.zeros((m, 14)), np.bincount(one).astype(float); np.add.at(V, one, np.c_[W, swing]); V /= c[:, None]; A = near(m, one[F]); keep = np.zeros(m, bool); keep[one[is_('hand', 'head', 'eye')]] = True   # points the sheet doubled stay together
    for _ in range(8): V = np.where(keep[:, None], V, A @ V)
    V = V[one]; W, swing = V[:, :13], V[:, 13]; i = np.argsort(-W, 1)[:, :3]; w = np.take_along_axis(W, i, 1); return i, w / w.sum(1, keepdims=True), swing


def shadows(p, n, F):
    """how open to the sky each point is, from 90 pictures taken all round"""
    g = (np.arange(90) + .5) / 90; th = np.arccos(1 - 1.55 * g); ph = np.pi * (1 + 5 ** .5) * np.arange(90); got, all_ = np.zeros(len(p)), np.full(len(p), 1e-6); px = .0045
    for d in np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], 1):
        r = unit(np.cross([0, 1, .01], d)); R = np.stack([r, np.cross(d, r), d]); q = p @ R.T; lo = q.min(0) - .02; s = np.ceil((q.max(0) - lo + .02)[:2] / px).astype(int); _, dep, _ = _fill(np.column_stack([(q[:, :2] - lo[:2]) / px, q[:, 2]]), F.astype(np.int64), int(s[0]), int(s[1])); c = np.clip(n @ d, 0, 1); z = dep[tuple(np.round((q[:, [1, 0]] + n @ R.T[:, [1, 0]] * .004 - lo[[1, 0]]) / px).astype(int).clip(0, s[::-1] - 1).T)]; got += c * (1 - ease(z - q[:, 2], .008, .02) * (1 - .6 * ease(z - q[:, 2], .12, .5))); all_ += c
    return .42 + .58 * np.minimum(1, got / all_ * 1.25)


class Glb:
    def __init__(self): self.bin = b''; self.j = dict(asset=dict(version='2.0', generator='build_cast.py'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], accessors=[], bufferViews=[], buffers=[], extensionsUsed=['KHR_mesh_quantization'], extensionsRequired=['KHR_mesh_quantization'])
    def acc(self, a, kind, norm=False, target=34962):
        ct = {'float32': 5126, 'uint8': 5121, 'int8': 5120, 'uint16': 5123, 'uint32': 5125}[a.dtype.name]; self.bin += b'\0' * (-len(self.bin) % 4); raw = a.tobytes(); self.j['bufferViews'].append(dict(buffer=0, byteOffset=len(self.bin), byteLength=len(raw), target=target) | ({'byteStride': a.strides[0]} if target == 34962 else {})); self.bin += raw
        d = dict(bufferView=len(self.j['bufferViews']) - 1, componentType=ct, count=len(a), type=kind) | ({'normalized': True} if norm else {})
        if kind == 'VEC3' and ct == 5126: d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
        self.j['accessors'].append(d); return len(self.j['accessors']) - 1
    def mesh(self, name, p, n, f, uv, i, w, swing, ao):
        b = lambda a, t, k: self.acc(np.ascontiguousarray(np.round(a).astype(t)), k, True); z = np.zeros((len(p), 1)); A = dict(POSITION=self.acc(p.astype(np.float32), 'VEC3'), NORMAL=b(np.c_[n * 127, z], np.int8, 'VEC3'), TEXCOORD_0=b(uv * 65535, np.uint16, 'VEC2'), COLOR_0=b(np.c_[ao * 255, ao * 255, ao * 255, z + 255], np.uint8, 'VEC4'), _WEIGHT=b(np.c_[w * 255, z], np.uint8, 'VEC4'), _SWING=b(np.c_[swing * 200, z, z, z], np.uint8, 'VEC4')); A['_JOINT'] = self.acc(np.c_[i, z].astype(np.uint8), 'VEC4')
        self.j['meshes'].append(dict(name=name, primitives=[dict(attributes=A, indices=self.acc(f.reshape(-1).astype(np.uint32), 'SCALAR', target=34963))])); return len(self.j['meshes']) - 1
    def node(self, name, parent=None, at=(0, 0, 0), **k):
        ex = {'extras': k.pop('extras')} if 'extras' in k else {}; self.j['nodes'].append(dict(name=name, translation=[round(float(a), 5) for a in at], **k, **ex)); i = len(self.j['nodes']) - 1; (self.j['scenes'][0]['nodes'] if parent is None else self.j['nodes'][parent].setdefault('children', [])).append(i); return i
    def save(self, path):
        self.j['buffers'] = [dict(byteLength=len(self.bin))]; js = json.dumps(self.j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); b = self.bin + b'\0' * (-len(self.bin) % 4); open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(b)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(b), 0x004E4942) + b)


def joints(G):
    """the same named joints as the hero's; `bind`: an arm joint's turn in the drawn pose, `grip`: where the fist holds"""
    root = G.node('Hero'); hips = G.node('Hips', root, (0, .98, 0)); spine = G.node('Spine', hips, (0, .1, 0)); neck = G.node('Neck', spine, (0, 1.545 + LIFT - 1.08, -.01)); G.node('Head', neck, (0, .085, 0)); S, E, H = J_['Shoulder'], J_['Elbow'], J_['Hand']; grip = np.r_[cast_hand.GRIP, 0]; r4 = lambda a: [round(float(x), 4) for x in a]
    for side, sx in (('L', 1), ('R', -1)):
        m = np.array([sx, 1, 1]); sh = G.node('Shoulder' + side, spine, S * m + [0, LIFT - 1.08, 0], extras=dict(bind=round(sx * UP, 5))); el = G.node('Elbow' + side, sh, rz(-UP) @ (E - S) * m, extras=dict(bind=round(sx * (FORE - UP), 5))); G.node('Hand' + side, el, rz(-FORE) @ (H - E) * m, extras=dict(grip=r4(grip * m)))
        hp = G.node('Hip' + side, hips, J_['Hip'] * m + [0, LIFT - .98, 0]); G.node('Knee' + side, hp, (J_['Knee'] - J_['Hip']) * m)
    return G.node('Body', root, (0, LIFT, 0))


VIEWS = drawings(); PARTS = shape(VIEWS); skin = [p for p in PARTS if p['name'] in ('head', 'eye', 'hand', 'hair')]; cloth = [p for p in PARTS if p['name'] not in ('head', 'eye', 'hand', 'hair')]
unwrap(cloth, 2048, {}); unwrap(skin, 2048, dict(head=1.9, hand=1.5, eye=1.6)); sheets = [(WHO, paint(cloth, WHO, 2048, VIEWS)), (WHO + '-skin', paint(skin, WHO + '-skin', 2048, VIEWS))]
for _, s in sheets:                                              # the one fist becomes two
    h = s['part'] == 'hand'
    if h.any():
        a = s['P'][h]; n = s['N'][h]; i = np.cumsum(h) - 1; f = i[s['F'][h[s['F'][:, 0]]]]; R = rz(FORE); m = np.array([-1, 1, 1]); P, N = a @ R.T + J_['Hand'], n @ R.T; k = len(s['P']); s['P'][h], s['N'][h] = P, N
        s['P'], s['N'], s['UV'], s['K'] = np.r_[s['P'], P * m], np.r_[s['N'], N * m], np.r_[s['UV'], s['UV'][h]], np.r_[s['K'], s['K'][h]]; s['F'] = np.r_[s['F'], f[:, ::-1] + k]
    s['P'] = straighten(s['P'], s['K'])
off = np.cumsum([0] + [len(s['P']) for _, s in sheets]); ao = shadows(np.concatenate([s['P'] for _, s in sheets]), np.concatenate([s['N'] for _, s in sheets]), np.concatenate([s['F'] + o for (_, s), o in zip(sheets, off)])); say('shadows')
G = Glb(); body = joints(G)
for (name, s), o in zip(sheets, off): i, w, sw = follow(s['P'], s['K'], s['F']); nme = 'Skin' if 'skin' in name else 'Clothes'; a = ao[o:o + len(s['P'])]; a = np.where(s['K'] == 'eye', .9, a); G.node(nme, body, mesh=G.mesh(nme, s['P'], s['N'], s['F'], s['UV'], i, w, sw, a))
G.save(ROOT / 'models' / f'{WHO}.glb'); say(WHO, sum(len(s['F']) for _, s in sheets), 'triangles', os.path.getsize(ROOT / 'models' / f'{WHO}.glb') // 1024, 'KB')
