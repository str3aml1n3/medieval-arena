"""Builds the goblin, the cave elf or the skeleton from its drawings (art/<who>): shape (foe_shape.py), relief, paint, joints.

Run:  python3 tools/build_foe.py goblin      (numpy scipy numba scikit-image Pillow matplotlib fast-simplification xatlas opencv-python-headless; 1 min)
Writes models/<who>.glb and textures/<who>-color, -normal and -rough.jpg (green = roughness, blue = metal).

1. the measured shape is meshed finely; 2. what the depth pictures show finer than a few centimetres, and the dark and light of the
drawings finer than that, is pressed into it; 3. it is thinned and unwrapped, and the drawings are projected back on it; 4. each
vertex gets up to three joints (_JOINT, numbered as in JOINTS, and _WEIGHT). `bind` on an arm's joint is its turn about Z in the
drawn pose, `grip` on a hand is where the fist holds something. The drawn hands are open; the fists are MakeHuman's (or bones).
"""
import os, sys
import numpy as np, cv2, xatlas, fast_simplification
from PIL import Image
from scipy import ndimage as nd, sparse
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import foe_shape as shape
from foe_shape import ease, Drawn, ART
from foe_sheets import SHEET, PX, ABOVE, HEAD, tiles
from ogre_views import raster, normals, unit
from glb import Glb
from matplotlib.path import Path as Lasso
HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); WHO = sys.argv[1]; QUICK = 'QUICK' in os.environ
S = shape.SHAPES[WHO](); MATS = list(S['mats']) + ['hand']; M = {k: i for i, k in enumerate(MATS)}; D0 = Drawn(WHO); TALL = SHEET[WHO][3]
JOINTS = ['Body', 'Chest', 'Head', 'ShoulderL', 'ElbowL', 'HandL', 'ShoulderR', 'ElbowR', 'HandR', 'HipL', 'KneeL', 'AnkleL', 'HipR', 'KneeR', 'AnkleR'] + S.get('more', []); J = {k: np.array(S['joints'][k], float) for k in JOINTS}
PARENT = dict(Chest='Body', Head='Chest', ShoulderL='Chest', ElbowL='ShoulderL', HandL='ElbowL', ShoulderR='Chest', ElbowR='ShoulderR', HandR='ElbowR', HipL='Body', KneeL='HipL', AnkleL='KneeL', HipR='Body', KneeR='HipR', AnkleR='KneeR') | S.get('parent', {})
TRIANGLES, ATLAS = S.get('triangles', 28000), 2048
turned = lambda yaw: np.array([[np.cos(yaw), 0, -np.sin(yaw)], [0, 1, 0], [np.sin(yaw), 0, np.cos(yaw)]])
VIEWS = {'front': 0, 'side': -np.pi / 2, 'back': np.pi}


def graph(n, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); A.data[:] = 1; return sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


# ------------------------------------------------------------------ shape, and the relief pressed into it
bv, bf, bm = shape.mesh(S['body'], *S['box'], S['step'] * (1.5 if QUICK else 1)); print('meshed', len(bf), flush=True)


def relief(v, f, mat):
    """how far each point has to move, seen from each side, so that the surface has what the depth and the shading of the drawings show"""
    n = normals(v, f); push, W = np.zeros(len(v)), np.full(len(v), 1e-3)
    for view, yaw in VIEWS.items():
        for mir in ((0, 1) if view == 'side' else (0,)):
            T = turned(yaw); px = PX[WHO] * 1.5; half = D0.half; h, w = int(D0.top / px) + 20, int(2 * half / px); flip = np.array([-1, 1, 1]) if mir else np.ones(3); q = (v * flip) @ T.T; Z, I, B = raster(np.stack([(q[:, 0] + half) / px, (D0.top - q[:, 1]) / px, q[:, 2]], 1).astype(np.float64), f, w, h); seen = I >= 0; part = np.where(seen, mat[f[np.maximum(I, 0), 0]], -1)
            X, Y = np.meshgrid(np.arange(w) * px - half, D0.top - np.arange(h) * px); at = lambda a, x0, y0, s, o=1: nd.map_coordinates(a, [(y0 + s / 2 - Y) / s * 512 - .5, (X - x0 + s / 2) / s * 512 - .5], order=o, mode='nearest')
            pic = lambda a, o: nd.map_coordinates(a, [(D0.top - Y) / PX[WHO], (X + half) / PX[WHO]], order=o, mode='nearest'); inside = pic(D0.mask[view].astype(np.float32), 1) > .6; ok = nd.binary_erosion(seen & inside, iterations=3); step = np.abs(Z - nd.median_filter(np.where(seen, Z, -1), 7)) > .012; ok &= ~nd.binary_dilation(step & seen, iterations=2)
            sheet = np.asarray(Image.open(ART / WHO / f'{view}-depth.png')).astype(np.float32); R, RW = np.zeros((h, w)), np.full((h, w), 1e-6)
            for k, (x0, y0, s) in enumerate(tiles(WHO)):
                a = sheet[:, 512 * k:512 * k + 512]
                if (a < 4).mean() > .5: continue                # the Horde hid this one
                if view == 'side' and k == 3 and WHO == 'goblin': x0 = x0 + .08
                d = at(nd.gaussian_filter(a, 2), x0, y0, s); edge = np.minimum(s / 2 - np.abs(X - x0), s / 2 - np.abs(Y - y0)); g = ok & (edge > .02)
                if g.sum() < 500: continue
                z, dd = Z[g], d[g]; keep = np.ones(len(z), bool)
                for _ in range(4): b, c0 = np.polyfit(dd[keep], z[keep], 1); r = z - b * dd - c0; keep = np.abs(r) < 2 * np.std(r[keep])
                b = np.clip(b, 0, .004 * s / .5); ww = ease(.0, .06, edge) * (6 if k == 3 else 1); r = b * d - Z; lo = lambda a: nd.gaussian_filter(a, S.get('wide', .028) / px); m = g.astype(float); r = np.where(g, r, 0); r = r - lo(r) / np.maximum(lo(m), .05); R += r * ww * g; RW += ww * g
            R = R / RW; grey = np.log(np.maximum(pic(np.asarray(Image.open(ART / WHO / f'{view}.jpg').convert('L')).astype(np.float32), 1), 12)); grey = np.where(inside, grey, 0); m = inside.astype(float); blur = lambda s: nd.gaussian_filter(grey, s / px) / np.maximum(nd.gaussian_filter(m, s / px), .05); bump = np.clip(blur(.0018) - blur(.014), -.8, .5) * S.get('press', .0045)
            lim = S.get('limit', .009); R = np.clip(R, -lim, lim) * ok + bump * ok; c, r_ = (q[:, 0] + half) / px, (D0.top - q[:, 1]) / px; pick = lambda a, o=1: nd.map_coordinates(a, [r_, c], order=o, mode='nearest'); face = ((n * flip) @ T.T)[:, 2]; vis = q[:, 2] > pick(np.where(seen, Z, -9), 0) - .008; k = np.clip(face, 0, 1) ** 2 * vis * pick(nd.gaussian_filter(ok.astype(float), 2))
            if view == 'side': k = k * (1 - covered(v * flip))
            push += pick(nd.gaussian_filter(R, 1)) * k * np.clip(face, .3, 1); W += k
    push = push / W * np.minimum(1, W / .3); A = graph(len(v), f)
    for _ in range(3): push = .5 * push + .5 * (A @ push)
    return v + n * (push * ~np.isin(mat, [M[k] for k in S.get('hard', ())]))[:, None]


def covered(p):
    """1 where the side drawing shows his hanging hand, which the model doesn't have there"""
    return Lasso(np.array(S['hidden']) / 100).contains_points(np.c_[p[:, 2], p[:, 1]]).astype(float) * (np.abs(p[:, 0]) < S['hidden_x'])


if not QUICK or 'RELIEF' in os.environ: bv = relief(bv, bf, bm).astype(np.float32); print('relief', flush=True)
parts = []                                                      # dict(v, f, mat): thin meshes to unwrap, each with the fine one its normals come from
HC = np.array(S['head'][:3]); _r = np.linspace(0, 4, 4000); _R = _r + S['head'][4] * S['head'][3] * (1 - np.exp(-(_r / S['head'][3]) ** 2)) ** .5     # the head is blown up while it is thinned and unwrapped, so it keeps more


def swell(p, a=_r, b=_R):
    d = p - HC; r = np.linalg.norm(d, axis=1, keepdims=True); return (HC + d / np.maximum(r, 1e-9) * np.interp(r, a, b)).astype(np.float32)


v, f = fast_simplification.simplify(swell(bv), bf, target_count=TRIANGLES, agg=3); v, f = swell(v, _R, _r), f.astype(np.int32); e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); _, lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2), directed=False); f = f[(np.bincount(lab)[lab] > 24)[f].all(1)]; use, f = np.unique(f, return_inverse=True); v, f = v[use], f.reshape(-1, 3).astype(np.int32)
parts.append(dict(v=v, f=f, n=normals(v, f), fv=bv, fn=normals(bv, bf), fm=bm, kind='body'))
turn = {}
for s_ in 'LR':
    for j, k in (('Shoulder', 'Elbow'), ('Elbow', 'Hand')): d = J[k + s_] - J[j + s_]; turn[j + s_] = float(np.arctan2(d[0], -d[1]))
for x in S.get('extra', ()): parts.append(dict(v=x['v'].astype(np.float32), f=x['f'].astype(np.int32), n=normals(x['v'], x['f']), fv=x['v'], fn=normals(x['v'], x['f']), fm=np.full(len(x['v']), M[x['mat']]), kind=x['kind']))
hv, hf, GRIP = S['fist'](); _c, _s = np.cos(turn['ElbowL']), np.sin(turn['ElbowL']); hv = (hv @ np.array([[_c, -_s, 0], [_s, _c, 0], [0, 0, 1]]).T + J['HandL']).astype(np.float32); parts.append(dict(v=hv, f=hf.astype(np.int32), n=normals(hv, hf), fv=hv, fn=normals(hv, hf), fm=np.full(len(hv), M['hand']), kind='hand')); print('triangles', [(p['kind'], len(p['f'])) for p in parts], flush=True)

# ------------------------------------------------------------------ one texture sheet
at = xatlas.Atlas()
for p in parts: at.add_mesh({'body': swell, 'hand': lambda a: a * 1.25, 'head': lambda a: a * 2.0}[p['kind']](p['v']).astype(np.float32), p['f'].astype(np.uint32), p['n'].astype(np.float32))
co = xatlas.ChartOptions(); co.max_iterations = 2; po = xatlas.PackOptions(); po.resolution = ATLAS; po.padding = 4; po.bilinear = True; at.generate(co, po); print('sheet', at.atlas_count, at.width, at.height, 'filled', round(at.utilization, 2), flush=True)
P, N0, UV, F, KIND, n0 = [], [], [], [], [], 0
for i, p in enumerate(parts): vm, ff, uv = at[i]; P.append(p['v'][vm]); N0.append(p['n'][vm]); UV.append(uv * [at.width, at.height] / max(at.width, at.height)); F.append(ff.astype(np.int32) + n0); KIND.append(np.full(len(vm), i)); n0 += len(vm)
P, N0, uv, faces, KIND = (np.concatenate(a) for a in (P, N0, UV, F, KIND))
_, I, B = raster(np.column_stack([uv * ATLAS - .5, np.zeros(len(uv))]).astype(np.float64), faces, ATLAS, ATLAS); m = I >= 0; T = faces[I[m]]; b = B[m][..., None]; p = (P[T] * b).sum(1); ns = unit((N0[T] * b).sum(1)); who_ = KIND[T[:, 0]]; n, mat = np.zeros_like(p), np.zeros(len(p), int)
for i, a in enumerate(parts):
    q = who_ == i; d, k = cKDTree(a['fv']).query(p[q], k=4, workers=-1); w = 1 / (d + 1e-4); n[q] = unit((a['fn'][k] * w[..., None]).sum(1)); mat[q] = a['fm'][k[:, 0]]
solid_v, solid_f, solid_m, solid_n = bv, bf, bm, normals(bv, bf)
for a in parts[1:]:
    if a['kind'] != 'hand': solid_f = np.vstack([solid_f, a['f'] + len(solid_v)]); solid_v = np.vstack([solid_v, a['v']]); solid_m = np.r_[solid_m, a['fm']]; solid_n = np.vstack([solid_n, a['n']])


# ------------------------------------------------------------------ paint
class Picture:
    """one drawing, straight on, moved by the few millimetres its lines lie beside the shape's"""
    def __init__(self, view, head=False, mirror=False):
        self.view, self.head, self.mirror = view, head, mirror; self.T = turned(VIEWS[view]); self.name = view + ('-head' if head else ''); im = np.asarray(Image.open(ART / WHO / f'{self.name}.jpg').convert('RGB')).astype(np.float32) / 255; self.h, self.w = im.shape[:2]; px0 = PX[WHO]; self.px = px0 / 2.4 if head else px0; self.top = D0.top; self.left = S['heads'][view] if head else -D0.half
        rows, cols = np.mgrid[:self.h, :self.w]; X, Y = self.left + cols * self.px, self.top - rows * self.px; mask = nd.map_coordinates(D0.mask[view].astype(np.float32), [(self.top - Y) / px0, (X + D0.half) / px0], order=1) > .7; mask &= im.max(-1) > .012 if head else True; mask = nd.binary_erosion(mask, iterations=int(.0022 / self.px)); mask[:3] = mask[-3:] = False; mask[:, :3] = mask[:, -3:] = False
        Q = (solid_v * ([-1, 1, 1] if mirror else 1)) @ self.T.T; self.Z, I, B = raster(np.stack([(Q[:, 0] - self.left) / self.px, (self.top - Q[:, 1]) / self.px, Q[:, 2]], 1).astype(np.float64), solid_f, self.w, self.h); self.seen = I >= 0; t = solid_f[np.maximum(I, 0)]; N = unit((solid_n[t] * ([-1, 1, 1] if mirror else 1) * B[..., None]).sum(2)) @ self.T.T; L = .55 + .5 * np.clip(N @ unit(np.array([-.2, .6, .8])), 0, 1)
        i = nd.distance_transform_edt(~mask, return_distances=False, return_indices=True); im = im[i[0], i[1]]                        # nothing of the grey ground is left to bleed in
        k = np.where(self.seen, solid_m[t[..., 0]], -1); g = lambda a: cv2.GaussianBlur(cv2.cvtColor(np.uint8(np.clip(a, 0, 1) * 255), cv2.COLOR_RGB2GRAY), (0, 0), .003 / self.px); inside = nd.distance_transform_edt(self.seen); guide = np.full(im.shape, .55, np.float32); pic = np.where(mask[..., None], im, .55)
        for i_ in np.unique(k[self.seen]): a = k == i_; c = a & (inside > 5) & mask; guide[a] = np.median(im[c if c.sum() > 50 else a], 0)
        guide[self.seen] *= L[self.seen][:, None]; lim = (.006 if head else .011) * TALL / 1.5; flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g(guide), g(pic), None); flow = cv2.GaussianBlur(np.clip(flow, -lim / self.px, lim / self.px), (0, 0), .010 / self.px); flow = flow * S.get('flow', 1)
        self.im = cv2.remap(im, (cols + flow[..., 0]).astype(np.float32), (rows + flow[..., 1]).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 1); near = nd.distance_transform_edt(nd.binary_dilation(mask, iterations=int(.006 / self.px))); self.inside = np.minimum(inside, near).astype(np.float32) * self.px
        deep = np.where(self.seen, self.Z, self.Z[self.seen].min()); self.jump = nd.maximum_filter(np.abs(deep - nd.gaussian_filter(deep, .003 / self.px)), int(.006 / self.px) | 1).astype(np.float32); grey = np.log(np.maximum(self.im.mean(2), .04)); mm = .001 / self.px; self.gy, self.gx = np.gradient(nd.gaussian_filter(grey, max(.5 * mm, .7)) - nd.gaussian_filter(grey, 8 * mm)); self.light = nd.gaussian_filter(np.where(self.seen, L, .9), 4).astype(np.float32)

    def show(self, p, n):
        if self.mirror: p, n = p * [-1, 1, 1], n * [-1, 1, 1]
        q = p @ self.T.T; c, r = (q[:, 0] - self.left) / self.px, (self.top - q[:, 1]) / self.px; at = [np.clip(r, 0, self.h - 1), np.clip(c, 0, self.w - 1)]; pick = lambda a: nd.map_coordinates(a.astype(np.float32), at, order=1); facing = n @ self.T[2]; zb = nd.map_coordinates(np.where(self.seen, self.Z, -9), [np.round(a) for a in at], order=0)
        w = np.clip((facing - .10) / .9, 0, 1) ** 3 * (q[:, 2] > zb - .006 - .014 * (1 - facing)) * (c > 3) * (c < self.w - 4) * (r > 2) * (r < self.h - 4) * ease(.0006, .006, pick(self.inside)) * (1 - .97 * ease(.004, .016, pick(self.jump)))
        if self.head: w = w * ease(0, .02, np.minimum.reduce([c, self.w - c, self.h - r]) * self.px)
        if self.view == 'side' and not self.head: w = w * (1 - covered(p))
        for view, lasso, which in S.get('skip', ()):
            if view == self.view: w = w * ~(Lasso(np.array(lasso) / 100).contains_points(np.c_[q[:, 0], q[:, 1]]) & which(p))
        C = np.stack([pick(self.im[..., k]) for k in range(3)], 1) / np.maximum(pick(self.light), .5)[:, None] ** .5 * .95; G = (-pick(self.gx)[:, None] * self.T[0] + pick(self.gy)[:, None] * self.T[1]) / self.px / 480; return C, G * [-1, 1, 1] if self.mirror else G, w


def wear(p, n, mat, pictures):
    """every drawing that shows a point has its say, the one it faces the loudest; what none shows is like the nearest of its kind"""
    got = []; y0, soft = TALL + ABOVE - HEAD[WHO] * .80, .03; top = ease(y0, y0 + soft, p[:, 1])
    for d in pictures:
        c, s, w = d.show(p, n); w = w * (8 * top if d.head else 1 - .97 * top)
        if d.view == 'front': w = w * (1 + 2.5 * ((n[:, 2] > .45) & (p[:, 2] > 0)))
        w = w * np.where(S['wrong'](mat, c, p, M), .003, 1); got.append((c, s, w ** 1.7))
    best = np.argmax([w for *_, w in got], 0); w1 = np.max([w for *_, w in got], 0); c1 = np.stack([c for c, *_ in got])[best, np.arange(len(p))]; base = np.array([np.median(c1[(mat == i) & (w1 > .05)], 0) if ((mat == i) & (w1 > .05)).sum() > 40 else [.3, .25, .2] for i in range(len(M))]); print({k: base[i].round(2).tolist() for k, i in M.items()}); C, G, W = np.zeros((len(p), 3)), np.zeros((len(p), 3)), np.zeros(len(p))
    for c, s, w in got: C += c * w[:, None]; G += s * w[:, None]; W += w
    sure = ease(1e-6, 3e-4, W); C /= np.maximum(W, 1e-9)[:, None]; G = G / np.maximum(W, 1e-9)[:, None] * ease(.0005, .02, W)[:, None]
    for i in range(len(M)):
        a, s = np.flatnonzero((mat == i) & (sure < .999)), np.flatnonzero((mat == i) & (sure > .9))
        if not len(a): continue
        if len(s) < 60: C[a] = base[i]; continue
        d, j = cKDTree(p[s[::5]]).query(p[a], k=min(16, len(s[::5])), workers=-1); w = 1 / (d + .006) ** 2; C[a] = C[a] * sure[a, None] + (C[s[::5]][j] * w[..., None]).sum(1) / w.sum(1)[:, None] * (1 - sure[a, None]) * (1 + .12 * shape.noise(p[a].astype(np.float32), 70)[:, None])
    for i in range(len(M)):                                     # the drawn light, where it lies wider than 10 cm, goes by half: the game lights it
        g = mat == i
        if g.sum() < 2000: continue
        lum = np.maximum(C[g].mean(1), .01); cell = np.round((p[g] - p.min(0)) / .025).astype(int) + 8; size = cell.max(0) + 9; vol = lambda a: nd.gaussian_filter(np.bincount(np.ravel_multi_index(cell.T, size), a, np.prod(size)).reshape(size), 2.5)[tuple(cell.T)]; C[g] *= (np.clip(np.median(lum) / (vol(lum) / vol(np.ones(g.sum()))), .5, 2) ** S.get('even', .3))[:, None]
    return C, G


def skin(p, n, patch):
    """the fists: a piece of the drawing (view, x, y, size in cm) laid on from three sides, darker in the creases"""
    view, x, y, s, tone = patch; px = PX[WHO]; im = np.asarray(Image.open(ART / WHO / f'{view}.jpg').convert('RGB')).astype(np.float32) / 255; r0, c0, k = int((D0.top - y / 100) / px), int((x / 100 + D0.half) / px), int(s / 100 / px); a = im[r0:r0 + k, c0:c0 + k]; a = a / np.stack([nd.gaussian_filter(a[..., i], k / 5) for i in range(3)], -1) * np.median(a.reshape(-1, 3), 0) * tone; a = np.concatenate([a, a[::-1]]); a = np.concatenate([a, a[:, ::-1]], 1)
    g = np.log(np.maximum(a.mean(2), .03)); gy, gx = np.gradient(nd.gaussian_filter(g, .8, mode='wrap') - nd.gaussian_filter(g, 8, mode='wrap')); C, G = np.zeros((len(p), 3)), np.zeros((len(p), 3)); W = np.abs(n) ** 4; W /= W.sum(1, keepdims=True); E = np.eye(3)
    for i, (u, v_) in enumerate(((2, 1), (0, 2), (0, 1))): at = [(-p[:, v_] / px) % (2 * k), (p[:, u] / px) % (2 * k)]; C += np.stack([nd.map_coordinates(a[..., j], at, order=1, mode='grid-wrap') for j in range(3)], 1) * W[:, i:i + 1]; G += (-nd.map_coordinates(gx, at, order=1, mode='grid-wrap')[:, None] * E[u] + nd.map_coordinates(gy, at, order=1, mode='grid-wrap')[:, None] * E[v_]) * W[:, i:i + 1] * 2
    A = graph(len(hv), hf); c = ((A @ hv - hv) * normals(hv, hf)).sum(1); c = A @ (A @ c) / .0011; d, j = cKDTree(hv).query(p, k=6, workers=-1); w = 1 / (d + 1e-3); c = (c[j] * w).sum(1) / w.sum(1); return C * (1 - ease(.1, .9, c)[:, None] * .5) * (1 + ease(.1, .8, -c)[:, None] * .14), G


pictures = [Picture('front'), Picture('side'), Picture('side', mirror=True), Picture('back'), Picture('front', True), Picture('side', True), Picture('side', True, True), Picture('back', True)]; print('pictures', flush=True)
colour, bumps = np.zeros((len(p), 3)), np.zeros((len(p), 3)); q = mat != M['hand']; colour[q], bumps[q] = wear(p[q], n[q], mat[q], pictures); colour[~q], bumps[~q] = skin(p[~q], n[~q], S['patch'])
if S.get('touch'): colour = S['touch'](colour, p, n, mat, M)
l = colour.mean(1, keepdims=True); colour = colour * (1 - np.exp(-S.get('bright', 1.75) * l)) / np.maximum(l, .01); colour = colour.mean(1, keepdims=True) * .14 + colour * .86      # drawn in soft light they come out dark under the arena's sun, and the game's grading makes colours stronger

# ------------------------------------------------------------------ normals, roughness, metal
e1, e2 = P[faces[:, 1]] - P[faces[:, 0]], P[faces[:, 2]] - P[faces[:, 0]]; u1, u2 = uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]; det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; det = np.where(np.abs(det) < 1e-14, 1e-14, det)[:, None]; tu, tv = (e1 * u2[:, 1:] - e2 * u1[:, 1:]) / det, (e2 * u1[:, :1] - e1 * u2[:, :1]) / det
nn = unit(n + np.clip(bumps * S.get('bumps', 1), -.9, .9)); tn, tb = tu[I[m]], tv[I[m]]; tx = unit(tn - ns * (tn * ns).sum(1, keepdims=True)); ty = unit(tb - ns * (tb * ns).sum(1, keepdims=True)); tan = unit(np.stack([(nn * tx).sum(1), (nn * ty).sum(1), np.maximum((nn * ns).sum(1), .12)], 1)); rough, metal = S['finish'](colour, mat, p, M)


def save(vals, size, name, quality):
    im = np.zeros((ATLAS, ATLAS, 3), np.float32); im[m] = vals; i = nd.distance_transform_edt(~m, return_distances=False, return_indices=True); im = im[i[0], i[1]]; Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)).resize((size, size), Image.LANCZOS).save(f'{HOME}/textures/{WHO}-{name}.jpg', quality=quality, subsampling=0 if name == 'normal' else 2)


save(colour, ATLAS, 'color', 86); save(tan * .5 + .5, 1024, 'normal', 86); save(np.stack([np.ones_like(rough), rough, metal], 1), 512, 'rough', 84)

# ------------------------------------------------------------------ joints


def evened(W, p, faces, free, rounds):
    _, one = np.unique(np.round(p / 1e-4).astype(int), axis=0, return_inverse=True); one = one.ravel(); n = one.max() + 1; A = graph(n, one[faces]); A = .5 * sparse.identity(n) + .5 * A; V = np.zeros((n, W.shape[1])); V[one] = W; fr = np.zeros(n); fr[one] = free; fr = fr[:, None]
    for _ in range(rounds): V = V * (1 - fr) + (A @ V) * fr
    return V[one]


def weights(p, mat, faces):
    k = {j: i for i, j in enumerate(JOINTS)}; W = np.zeros((len(p), len(JOINTS))); q = p.copy().astype(np.float32); q[:, 0] = np.abs(q[:, 0]); x, y, z = q.T; left = p[:, 0] > 0; is_ = lambda names: np.isin(mat, [M[a] for a in names]); L = S['limbs']; sh, el, wr = J['ShoulderL'], J['ElbowL'], J['HandL']; ua, fa = unit(el - sh), unit(wr - el); hip, kn, an = J['HipL'], J['KneeL'], J['AnkleL']; s = TALL / 1.8
    arm = ease(-.02 * s, .035 * s, L['trunk'](q) - L['arm'](q)) * ease(-.07 * s, .10 * s, (q - sh) @ ua); arm[y < S['arm_low']] = np.where(x > S['arm_x'], arm, 0)[y < S['arm_low']]; elb = ease(-.045 * s, .045 * s, (q - el) @ unit(ua + fa)) * (arm > .3); hand = ease(-.03 * s, .03 * s, (q - wr) @ fa) * (arm > .5); cloth = is_(S['kilt']); belt = is_(S.get('belt', ())); arm[cloth | belt] = 0
    y0, y1, lean = S['neck']; head = ease(y0, y1, y + lean * z) * (1 - arm); head[belt | cloth] = 0; leg = ease(hip[1] + .02 * s, hip[1] - .14 * s, y) * (arm < .01); leg[belt] = 0; leg = np.where(cloth, .85 * ease(hip[1] + .08 * s, kn[1] + .02 * s, y), leg); side = np.where(cloth, ease(-.11 * s, .11 * s, p[:, 0]), left); knee = ease(kn[1] + .05 * s, kn[1] - .05 * s, y) * ~cloth; ank = ease(an[1] + .04 * s, an[1] - .02 * s, y) * ~cloth; up = ease(J['Body'][1] + .03 * s, J['Chest'][1] + .06 * s, y)
    for a, on in (('L', 1), ('R', 0)):
        g = arm * (left == on); W[:, k['Shoulder' + a]] = g * (1 - elb); W[:, k['Elbow' + a]] = g * elb * (1 - hand); W[:, k['Hand' + a]] = g * elb * hand; l = leg * (side if on else 1 - side); W[:, k['Hip' + a]] = l * (1 - knee); W[:, k['Knee' + a]] = l * knee * (1 - ank); W[:, k['Ankle' + a]] = l * knee * ank
    rest = np.clip(1 - arm - leg - head, 0, 1); W[:, k['Head']] = head; W[:, k['Chest']] = rest * up; W[:, k['Body']] = rest * (1 - up); stiff = np.zeros(len(p))
    if S.get('fix'): W, stiff = S['fix'](W, p, mat, M, k)
    W = evened(W, p, faces, ease(.97, .85, head) * (1 - stiff) * ease(an[1] - .02, an[1] + .03, y), S.get('rounds', 10)); i = np.argsort(-W, 1)[:, :3]; w = np.take_along_axis(W, i, 1); return i.astype(np.uint8), w / w.sum(1, keepdims=True)


out = [np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3), int), np.zeros((0, 3), np.uint8), np.zeros((0, 3))]


def add(*a): a = list(a); a[3] = a[3] + len(out[0]); out[:] = [np.vstack([x, y]) for x, y in zip(out, a)]


for i, a in enumerate(parts):
    g = KIND == i; f = faces[g[faces[:, 0]]] - np.flatnonzero(g)[0]; p_, n_, u_ = P[g], N0[g], uv[g]
    if a['kind'] == 'hand':                                     # the one fist becomes two; up its stump it goes with the forearm
        for s_, mm in (('L', np.ones(3)), ('R', np.array([-1, 1, 1]))): w = np.zeros((len(p_), 3)); w[:, 0] = ease(.03, -.015, p_[:, 1] - J['HandL'][1]); w[:, 1] = 1 - w[:, 0]; add(p_ * mm, n_ * mm, u_, f if s_ == 'L' else f[:, ::-1], np.tile(np.array([JOINTS.index('Hand' + s_), JOINTS.index('Elbow' + s_), 0], np.uint8), (len(p_), 1)), w)
    elif a['kind'] == 'head': w = np.zeros((len(p_), 3)); y0, y1, lean = S['neck']; w[:, 0] = ease(y0, y1, p_[:, 1] + lean * p_[:, 2]); w[:, 1] = 1 - w[:, 0]; add(p_, n_, u_, f, np.tile(np.array([JOINTS.index('Head'), JOINTS.index('Chest'), 0], np.uint8), (len(p_), 1)), w)
    else: vm = a['fm'][cKDTree(a['fv']).query(p_, workers=-1)[1]]; ji, jw = weights(p_, vm, f); add(p_, n_, u_, f, ji, jw)


g = Glb(); ids = {}
for j in JOINTS:
    pa = PARENT.get(j); t = J[j] - (J[pa] if pa else 0); ex = {}
    if j in turn: ex['bind'] = round(turn[j] - turn.get(pa, 0), 4)
    if pa in turn: c_, s_ = np.cos(turn[pa]), np.sin(turn[pa]); t = np.array([t[0] * c_ + t[1] * s_, -t[0] * s_ + t[1] * c_, t[2]])
    if j[:4] == 'Hand': ex['grip'] = [round(float(GRIP[0] * (1 if j[-1] == 'L' else -1)), 4), round(float(GRIP[1]), 4), 0]
    ids[j] = g.node(j, ids.get(pa), translation=[round(float(x), 5) for x in t], **({'extras': ex} if ex else {}))
g.node('Skin', ids['Body'], mesh=g.mesh('Skin', out[0], out[1], out[3], out[2], out[4], out[5]))
if S.get('eyes'):
    x, y, z, r = S['eyes']; th, ph = np.meshgrid(np.linspace(0, np.pi, 10), np.linspace(0, 2 * np.pi, 18), indexing='ij'); d = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1).reshape(-1, 3); k = np.arange(9 * 18).reshape(9, 18)[:, :-1].reshape(-1); f = np.vstack([np.stack([k, k + 1, k + 18], 1), np.stack([k + 1, k + 19, k + 18], 1)])
    for name, rr, dz, sq in (('Eyes', r, 0, (1, 1, 1)),) + ((('Pupils', r * .36, r * .86, (.42, 1.5, .5)),) if S.get('pupils') else ()): q = [(d * rr * sq + np.array([s * x, y, z + dz]) - J['Head'], unit(d / np.array(sq))) for s in (1, -1)]; g.node(name, ids['Head'], mesh=g.mesh(name, np.vstack([a[0] for a in q]), np.vstack([a[1] for a in q]), np.vstack([f, f + len(d)])))
g.save(f'{HOME}/models/{WHO}.glb'); print(WHO, len(out[3]), 'triangles', os.path.getsize(f'{HOME}/models/{WHO}.glb'), [os.path.getsize(f'{HOME}/textures/{WHO}-{n}.jpg') for n in ('color', 'normal', 'rough')])
