"""Builds the ogre from his drawings (art/ogre): his shape (ogre_shape.py) thinned to a game mesh, wearing the drawings, tied to joints.

Run:  python3 tools/build_ogre.py      (numpy scipy numba scikit-image Pillow fast-simplification xatlas opencv-python-headless; 2 min)

Writes models/ogre.glb and textures/ogre-color, -normal and -rough.jpg (green = roughness, blue = metal). Each vertex follows
up to three joints (_JOINT numbers from JOINTS, and their _WEIGHT), which are plain named nodes as in the other models. `bind`
on an arm's joint is its turn about Z in the drawn pose; `grip` on HandR is where the fist holds the club. Root nodes: Body
(with Skin, Eyes and Pupils) and Club (grip at the origin, pointing along +Z). The drawn hands are open, so the fists are
MakeHuman's (cast_hand.py), made thick, in the skin of the drawn arm.
"""
import json, os, struct, sys
import numpy as np, cv2, xatlas, fast_simplification
from PIL import Image
from scipy import ndimage as nd, sparse
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogre_shape as shape, ogre_views as view, cast_hand
from ogre_views import unit
HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ART = HOME + '/art/ogre/'
TRIANGLES, HAND_TRIANGLES, CLUB_TRIANGLES, ATLAS = 52000, 3600, 5000, 2048
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); M = {k: i for i, k in enumerate(shape.MATS)}; HAND = len(M)


def fatter(p):
    """he was asked for big and fat: broader all over than he was drawn, and a good deal more belly, which hangs"""
    x, y, z = p.T; low = smooth(1.90, 1.68, y); wide = 1 + .14 * low * smooth(.05, .5, y); deep = 1 + .08 * low * smooth(.6, .9, y); k = np.exp(-((y - 1.13) / .23) ** 2) * smooth(.50, .36, np.abs(x)) * smooth(-.30, .12, z); belt = 1 - .45 * smooth(1.08, .96, y)
    return np.stack([x * (wide + .10 * k * belt), y - .035 * k * smooth(.1, .4, z) * smooth(.95, 1.1, y), z * (deep + .34 * k * belt * (z > 0))], 1)



# the middle line of his belly from the side, (height, how far forward): as it was drawn, standing out like a shelf, and as it has to hang
SHELF = np.array([(1.44, .348), (1.40, .384), (1.36, .425), (1.32, .470), (1.28, .515), (1.24, .557), (1.20, .592), (1.16, .615), (1.12, .619), (1.08, .612), (1.04, .575), (1.00, .474), (.97, .410)])
APRON = np.array([(1.44, .348), (1.36, .430), (1.28, .505), (1.20, .565), (1.12, .608), (1.04, .634), (.97, .636), (.91, .613), (.875, .570), (.872, .530), (.895, .503), (.94, .495), (.97, .470)])


def hang(p, skin):
    """his belly is heavy: it slides down and hangs over the belt like an apron, fullest low down"""
    x, y, z = p.T; along = lambda c: np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))] / np.hypot(*np.diff(c, axis=0).T).sum(); t = np.linspace(0, 1, 200); new = nd.gaussian_filter1d(np.stack([np.interp(t, along(APRON), APRON[:, k]) for k in (0, 1)], 1), 5, axis=0, mode='nearest')
    old = np.stack([np.interp(t, along(SHELF), SHELF[:, k]) for k in (0, 1)], 1); d = (new - old) * np.minimum(1, np.minimum(t, 1 - t) / .06)[:, None]; u = np.interp(-y, -old[:, 0], t); a = np.arctan2(x, np.maximum(z, 1e-3)); k = skin * smooth(1.50, .75, np.abs(a)) * (z > 0)
    up, out = (np.interp(u, t, d[:, i]) * k for i in (0, 1)); return np.stack([x + out * np.sin(a), y + up, z + out * np.cos(a)], 1)


DRAWN = shape.JOINTS; JOINTS = list(DRAWN); J = dict(zip(JOINTS, fatter(np.array([DRAWN[k] for k in JOINTS], float)))); PARENT = dict(Chest='Body', Belly='Body', Head='Chest', Jaw='Head', ShoulderL='Chest', ElbowL='ShoulderL', HandL='ElbowL', ShoulderR='Chest', ElbowR='ShoulderR', HandR='ElbowR', HipL='Body', KneeL='HipL', AnkleL='KneeL', HipR='Body', KneeR='HipR', AnkleR='KneeR')


# ------------------------------------------------------------------ shape
def no_eyes(p):
    d = shape.body(p); d[:, M['eye']] = 9; return d


bv, bf, bm = shape.mesh(no_eyes, *shape.BOX, float(os.environ.get('STEP', .0045))); cv, cf, cm = shape.mesh(shape.club, *shape.CLUB_BOX, .005)
tv, tf, _ = shape.mesh(shape.tusks, (-.16, 1.83, .22), (.16, 1.98, .36), .003); bf = np.vstack([bf, tf + len(bv)]); bm = np.r_[bm, np.full(len(tv), M['bone'])]; bv = np.vstack([bv, tv])
SIZE = 2.15                                                     # his hands against a man's: closed round a handle as thick as the club's
cast_hand.ROUND = .0205; cast_hand.GRIP = np.array([-.037, -.078]); hv, hq = cast_hand.hand('archer', flesh=.0115); hf = np.concatenate([hq[:, :3], hq[:, [0, 2, 3]]]).astype(np.int32); hv = (hv + view.normals(hv, hf) * .0032 * smooth(.03, -.01, hv[:, 1:2])) * SIZE
turn = {}                                                       # each arm bone's turn about Z in the drawn pose, against hanging straight down
for j, k in (('ShoulderL', 'ElbowL'), ('ElbowL', 'HandL'), ('ShoulderR', 'ElbowR'), ('ElbowR', 'HandR')): d = np.array(J[k]) - np.array(J[j]); turn[j] = float(np.arctan2(d[0], -d[1]))
_c, _s = np.cos(turn['ElbowL']), np.sin(turn['ElbowL']); hv = (hv @ np.array([[_c, -_s, 0], [_s, _c, 0], [0, 0, 1]]).T + J['HandL']).astype(np.float32)
HC = np.array([0, 1.98, .13])                                   # the head is blown up while he is thinned and unwrapped, so it keeps more triangles and more paint
_r = np.linspace(0, 4, 4000); _R = _r + .9 * .30 * (1 - np.exp(-(_r / .30) ** 2)) ** .5


def swell(p, a=_r, b=_R):
    d = p - HC; r = np.linalg.norm(d, axis=1, keepdims=True); return (HC + d / np.maximum(r, 1e-9) * np.interp(r, a, b)).astype(np.float32)


v, f = fast_simplification.simplify(swell(bv), bf, target_count=TRIANGLES, agg=3); v, f = swell(v, _R, _r), f.astype(np.int32)
e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); _, lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2), directed=False); f = f[(np.bincount(lab)[lab] > 30)[f].all(1)]; use, f = np.unique(f, return_inverse=True); v, f = v[use], f.reshape(-1, 3).astype(np.int32)
h_v, h_f = fast_simplification.simplify(hv, hf, target_count=HAND_TRIANGLES, agg=3) if len(hf) > HAND_TRIANGLES else (hv, hf); h_v, h_f = h_v.astype(np.float32), h_f.astype(np.int32)
c_v, c_f = fast_simplification.simplify(cv, cf, target_count=CLUB_TRIANGLES, agg=3); c_v = c_v.astype(np.float32); print('triangles', len(f), 2 * len(h_f), len(c_f), flush=True)

# ------------------------------------------------------------------ one texture sheet for both (the club's shells get their own corner)
OFF, OFH = np.array([0, 0, 50], np.float32), np.array([0, 0, 100], np.float32)
av, af = np.vstack([v, h_v + OFH, c_v + OFF]), np.vstack([f, h_f + len(v), c_f + len(v) + len(h_v)]).astype(np.uint32); nrm = np.vstack([view.normals(v, f), view.normals(h_v, h_f), view.normals(c_v, c_f)])
big = np.vstack([swell(v), (h_v - J['HandL']) * 1.15 + OFH, c_v + OFF]).astype(np.float32); at = xatlas.Atlas()
at.add_mesh(big, af); co = xatlas.ChartOptions(); co.max_iterations = 2; po = xatlas.PackOptions(); po.resolution = ATLAS; po.padding = 4; po.bilinear = True
at.generate(co, po); vmap, faces, uv = at[0]; print('sheets', at.atlas_count, 'size', at.width, at.height, 'filled', round(at.utilization, 2), flush=True); uv = uv * [at.width / max(at.width, at.height), at.height / max(at.width, at.height)]
faces = faces.astype(np.int32); P, N0 = av[vmap], nrm[vmap]; on_hand = (vmap >= len(v)) & (vmap < len(v) + len(h_v)); on_club = vmap >= len(v) + len(h_v); P[on_hand] -= OFH

# every texel: where it is, which way the fine shape faces there, which material
uvp = np.column_stack([uv * ATLAS - .5, np.zeros(len(uv))]).astype(np.float64)
_, I, B = view.raster(uvp, faces, ATLAS, ATLAS)
m = I >= 0; T = faces[I[m]]; b = B[m][..., None]
p = (P[T] * b).sum(1); ns = unit((N0[T] * b).sum(1)); club = on_club[T[:, 0]]; hand = on_hand[T[:, 0]]; p[club] -= OFF
fine_b, fine_c = view.normals(bv, bf), view.normals(cv, cf)


def fine(p, v, n, mat, k=4):
    d, i = cKDTree(v).query(p, k=k, workers=-1); w = 1 / (d + 1e-4); return unit((n[i] * w[..., None]).sum(1)), mat[i[:, 0]]


n = np.zeros_like(p); mat = np.zeros(len(p), int)
q = ~club & ~hand; n[q], mat[q] = fine(p[q], bv, fine_b, bm); n[hand] = fine(p[hand], hv, view.normals(hv, hf), np.zeros(len(hv), int))[0]; mat[hand] = HAND; n[club], mat[club] = fine(p[club], cv, fine_c, cm)


# ------------------------------------------------------------------ paint
class Drawing:
    """one of his drawings, straight on: `px` metres a pixel, its top row at 2.24 m, his middle in the middle"""
    def __init__(self, name, yaw, mirror=False):
        self.head = 'head' in name; self.px, self.half = (.0006, .32) if self.head else (.00125, .82); self.im = np.asarray(Image.open(ART + name + '.jpg').convert('RGB')).astype(np.float32) / 255; self.h, self.w = self.im.shape[:2]; self.name, self.mirror = name, mirror
        c, s = np.cos(yaw), np.sin(yaw); self.T = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]); self.good = ~nd.binary_dilation(self.im.max(-1) < .03, iterations=8) if self.head else np.ones((self.h, self.w), bool); self.good[:2] = self.good[-2:] = self.good[:, :2] = self.good[:, -2:] = False
        Q = bv @ self.T.T; self.Z, I, B = view.raster(np.stack([(Q[:, 0] + self.half) / self.px, (2.24 - Q[:, 1]) / self.px, Q[:, 2]], 1).astype(np.float64), bf, self.w, self.h); self.seen = I >= 0; t = bf[np.maximum(I, 0)]
        N = unit((fine_b[t] * B[..., None]).sum(2)) @ self.T.T; L = .55 + .5 * np.clip(N @ unit(np.array([-.25, .55, .8])), 0, 1); k = np.where(self.seen, bm[t[..., 0]], -1); g = lambda a: cv2.GaussianBlur(cv2.cvtColor(np.uint8(np.clip(a, 0, 1) * 255), cv2.COLOR_RGB2GRAY), (0, 0), 2.5)
        guide = np.full(self.im.shape, np.median(self.im[:60, :60].reshape(-1, 3), 0) if not self.head else .62, np.float32); inside = nd.distance_transform_edt(self.seen)
        for m_ in range(len(M)):                                # the shape in the drawing's own colours, to see by how much each line lies beside it
            a = k == m_; c_ = a & (inside > 5) & self.good; guide[a] = np.median(self.im[c_ if c_.sum() > 50 else a], 0) if a.any() else 0
        guide[self.seen] *= L[self.seen][:, None]; lim = (.014 if self.head else .022) / self.px; flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g(guide), g(np.where(self.good[..., None], self.im, guide)), None); flow = cv2.GaussianBlur(np.clip(flow, -lim, lim), (0, 0), .011 / self.px); yy, xx = np.mgrid[:self.h, :self.w].astype(np.float32)
        self.im = cv2.remap(self.im, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 1); self.inside = np.minimum(inside, nd.distance_transform_edt(self.good)).astype(np.float32) * self.px
        D = np.where(self.seen, self.Z, self.Z[self.seen].min()); self.jump = nd.maximum_filter(np.abs(D - nd.gaussian_filter(D, .004 / self.px)), int(.008 / self.px)).astype(np.float32); grey = np.log(np.maximum(self.im.mean(2), .03)); mm = .001 / self.px; self.gy, self.gx = np.gradient(nd.gaussian_filter(grey, .8) - nd.gaussian_filter(grey, 10 * mm)); self.light = nd.gaussian_filter(np.where(self.seen, L, .9), 4).astype(np.float32)

    def show(self, p, n):
        """-> colour, slope and how well this drawing shows each point"""
        if self.mirror: p, n = p * [-1, 1, 1], n * [-1, 1, 1]
        q = p @ self.T.T; c, r = (q[:, 0] + self.half) / self.px, (2.24 - q[:, 1]) / self.px; at = [np.clip(r, 0, self.h - 1), np.clip(c, 0, self.w - 1)]; pick = lambda a: nd.map_coordinates(a.astype(np.float32), at, order=1); facing = n @ self.T[2]; zb = nd.map_coordinates(np.where(self.seen, self.Z, -9), [np.round(a) for a in at], order=0)
        w = np.clip((facing - .10) / .9, 0, 1) ** 3 * (q[:, 2] > zb - .012 - .02 * (1 - facing)) * (c > 2) * (c < self.w - 3) * (r > 2) * (r < self.h - 3) * smooth(.002, .018 if self.name == 'side-head' else .010, pick(self.inside)) * (1 - .85 * smooth(.008, .035, pick(self.jump)))
        if self.name == 'side': w = w * (1 - (q[:, 1] > .53) * (q[:, 1] < .93) * (q[:, 0] > -.24) * (q[:, 0] < .11) * (p[:, 0] < .47))   # his drawn hand hangs there
        C = np.stack([pick(self.im[..., k]) for k in range(3)], 1) / np.maximum(pick(self.light), .5)[:, None] ** .55 * .95; S = (-pick(self.gx)[:, None] * self.T[0] + pick(self.gy)[:, None] * self.T[1]) / self.px / 420; return C, S * [-1, 1, 1] if self.mirror else S, w


def wear(p, n, mat):
    """every drawing that shows a point has its say, the one it faces the loudest; what none shows is like the nearest of its kind"""
    got = []; top = smooth(1.72, 1.80, p[:, 1]) * smooth(.30, .24, np.abs(p[:, 0])); S, C, W = np.zeros((len(p), 3)), np.zeros((len(p), 3)), np.zeros(len(p)); is_ = lambda *a: np.isin(mat, [M[k] for k in a])
    for d in DRAWINGS:
        c, s, w = d.show(p, n); w = w * (np.where(top > 0, .1 + 6 * top, .1 * is_('skin')) if d.head else 1 - .98 * top); r, g, b = np.maximum(c, .01).T; lum = c.mean(1); grey = (np.abs(r - b) < .05) & (lum > .42)
        if d.name == 'front-head': w = w * (1 + 3 * smooth(.14, .07, np.abs(p[:, 0])))
        by_tusk = is_('skin') & (np.abs(np.abs(p[:, 0]) - .102) < .034) & (p[:, 1] > 1.845) & (p[:, 1] < 1.985) & (p[:, 2] > .18)   # the drawn tusk is not on his cheek
        bad = is_('skin', 'fur', 'leather') & grey | by_tusk & (lum > .40) | is_('fur') & ((g > r * .90) | (lum > .62)) | is_('leather') & ((r < 1.12 * b) | (lum > .55)) | is_('iron') & (r > 1.6 * b) | is_('bone') & (lum < .33) | is_('bracer') & (lum > .5) & (np.abs(r - b) < .06); w = w * np.where(bad, .004, 1); got.append((c, s, w ** 1.6))
    best = np.argmax([w for *_, w in got], 0); w1 = np.max([w for *_, w in got], 0); c1 = np.stack([c for c, *_ in got])[best, np.arange(len(p))]; base = np.array([np.median(c1[(mat == i) & (w1 > .05)], 0) if ((mat == i) & (w1 > .05)).sum() > 40 else [.3, .25, .2] for i in range(len(M))]); print({k: base[i].round(2).tolist() for k, i in M.items()})
    for c, s, w in got:
        off = np.linalg.norm(np.log(np.maximum(c, .03)) - np.log(base[mat]), axis=1); w = w * np.where(is_('skin', 'bone', 'iron', 'mouth'), 1, 1 - .9 * smooth(1.3, 2.1, off)); C += c * w[:, None]; S += s * w[:, None]; W += w
    sure = smooth(1e-6, 4e-4, W); C /= np.maximum(W, 1e-7)[:, None]; S = S / np.maximum(W, 1e-7)[:, None] * smooth(.0005, .02, W)[:, None]
    for i in range(len(M)):
        m_, s_ = np.flatnonzero((mat == i) & (sure < .999)), np.flatnonzero((mat == i) & (sure > .9))
        if not len(m_): continue
        if len(s_) < 60: C[m_] = base[i]; continue
        d, j = cKDTree(p[s_[::7]]).query(p[m_], k=min(24, len(s_[::7])), workers=-1); w = 1 / (d + .01) ** 2; C[m_] = C[m_] * sure[m_, None] + (C[s_[::7]][j] * w[..., None]).sum(1) / w.sum(1)[:, None] * (1 - sure[m_, None])
    m_ = (mat == M['fur']) & (sure < .95); C[m_] *= (1 + (.30 * shape.noise((p[m_] * [1, .16, 1]).astype(np.float32), 95) + .18 * shape.noise((p[m_] * [1, .3, 1]).astype(np.float32), 31)) * (1 - sure[m_]))[:, None]   # strands, where the drawing has none to give
    for i in (M['skin'], M['fur'], M['leather']):               # the drawn light, where it lies wider than 10 cm, goes by half: the game lights him
        g = mat == i; lum = np.maximum(C[g].mean(1), .01); cell = np.round((p[g] - p.min(0)) / .025).astype(int) + 8; size = cell.max(0) + 9; vol = lambda a: nd.gaussian_filter(np.bincount(np.ravel_multi_index(cell.T, size), a, np.prod(size)).reshape(size), 2.5)[tuple(cell.T)]; C[g] *= (np.clip(np.median(lum) / (vol(lum) / vol(np.ones(g.sum()))), .5, 2) ** .35)[:, None]
    return C, S


def skin_of_arm(p, n):
    """the fists: drawn skin from his upper arm, laid on from three sides; darker in the creases, ruddy at the knuckles"""
    im = np.asarray(Image.open(ART + 'side.jpg').convert('RGB')).astype(np.float32) / 255; x0, y0 = int((.82 - .03) / .00125), int((2.24 - 1.49) / .00125); a = im[y0:y0 + 170, x0:x0 + 170]; low = np.stack([nd.gaussian_filter(a[..., k], 30) for k in range(3)], -1); yh, xh = int((2.24 - .80) / .00125), int((.82 - .03) / .00125); tone = np.median(im[yh:yh + 110, xh - 60:xh + 70].reshape(-1, 3), 0) * [1.14, 1.17, 1.08]; a = a / low * tone; a = np.concatenate([a, a[::-1]]); a = np.concatenate([a, a[:, ::-1]], 1); g = np.log(a.mean(2)); gy, gx = np.gradient(nd.gaussian_filter(g, .8, mode='wrap') - nd.gaussian_filter(g, 8, mode='wrap')); C, S = np.zeros((len(p), 3)), np.zeros((len(p), 3)); W = np.abs(n) ** 4; W /= W.sum(1, keepdims=True)
    for k, (u, v_) in enumerate(((2, 1), (0, 2), (0, 1))):
        at = [(-p[:, v_] / .0011) % 340, (p[:, u] / .0011) % 340]; C += np.stack([nd.map_coordinates(a[..., i], at, order=1, mode='grid-wrap') for i in range(3)], 1) * W[:, k:k + 1]; E = np.eye(3); S += (-nd.map_coordinates(gx, at, order=1, mode='grid-wrap')[:, None] * E[u] + nd.map_coordinates(gy, at, order=1, mode='grid-wrap')[:, None] * E[v_]) * W[:, k:k + 1] * 2
    e = np.concatenate([hf[:, [0, 1]], hf[:, [1, 2]], hf[:, [2, 0]]]); A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(hv),) * 2).tocsr(); A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A; c = ((A @ hv - hv) * view.normals(hv, hf)).sum(1) / .0022
    for _ in range(2): c = A @ c
    d, j = cKDTree(hv).query(p, k=6, workers=-1); w = 1 / (d + 1e-3); c = (c[j] * w).sum(1) / w.sum(1); knob = smooth(.15, .8, -c)[:, None]; tip = smooth(.15, .30, J['HandL'][1] - p[:, 1])[:, None] * .5
    return C * (1 - smooth(.1, .9, c)[:, None] * .42) * (1 + np.maximum(knob * .5, tip * .6) * np.array([.30, -.02, -.12])), S


def paint(name, cam, mesh, col, p, n, mat, mirror=False):
    """this picture's colour and relief at the points p, and how well it sees them"""
    V, F, Nh, M = mesh; guide, Z, seen, L = view.draw(V, F, Nh, col, cam); s = view.PX / cam[4]
    art = np.asarray(Image.open(ART + name + '.jpg').convert('RGB')).astype(np.float32)
    # image generation moves lines by a few pixels: find out where to, and look there
    g = lambda a: cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(cv2.GaussianBlur(g(guide), (0, 0), 2), cv2.GaussianBlur(g(art), (0, 0), 2), None); flow = np.clip(cv2.GaussianBlur(flow, (0, 0), 9), -14, 14)
    yy, xx = np.mgrid[:view.PX, :view.PX].astype(np.float32); art = cv2.remap(art, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
    inside = nd.distance_transform_edt(seen)
    light = np.where(seen, L, 0); light = nd.gaussian_filter(light, 3) / np.maximum(nd.gaussian_filter(seen.astype(float), 3), .05)
    flat = art / 255 / np.clip(light, .55, 2)[..., None] ** .85                          # the paint without the light it was given
    grey = np.log(np.maximum(art.mean(2), 6)); relief = nd.gaussian_filter(grey, .8) - nd.gaussian_filter(grey, 7)
    gy, gx = np.gradient(relief); jump = nd.maximum_filter(np.abs(nd.gaussian_laplace(np.where(seen, Z, Z[seen].min()), 1.5)), 7)
    q = p * [-1, 1, 1] if mirror else p; nn = n * [-1, 1, 1] if mirror else n
    uvd = view.pixels(q, cam); at = [np.clip(uvd[:, 1], 0, view.PX - 1), np.clip(uvd[:, 0], 0, view.PX - 1)]; pick = lambda a: nd.map_coordinates(a, at, order=1)
    ok = (uvd[:, 0] > 6) & (uvd[:, 0] < view.PX - 7) & (uvd[:, 1] > 6) & (uvd[:, 1] < view.PX - 7)
    edge = np.minimum.reduce([uvd[:, 0], view.PX - uvd[:, 0], uvd[:, 1], view.PX - uvd[:, 1]])
    zb = nd.map_coordinates(np.where(seen, Z, -9), [np.round(at[0]), np.round(at[1])], order=0); facing = view.turned(nn, cam)[:, 2]
    w = np.clip((facing - .12) / .88, 0, 1) ** 3.5 * (uvd[:, 2] > zb - .014 - .02 * (1 - facing)) * ok * smooth(1, 9, pick(inside.astype(np.float32))) * smooth(6, 60, edge) * (1 - .85 * smooth(.012, .05, pick(jump.astype(np.float32))))
    C = np.stack([pick(flat[..., k]) for k in range(3)], 1)
    slope = np.stack([-pick(gx), pick(gy), np.zeros(len(p))], 1) * s / 420              # dark = deep
    slope = view.unturned(slope, cam); slope = slope * [-1, 1, 1] if mirror else slope
    return C, slope, w


def coat(views, mesh, col, p, n, mat, mats, tint, prefer):
    acc, rel, W = np.zeros((len(p), 3)), np.zeros((len(p), 3)), np.zeros(len(p)); base = tint / 255
    for name, cam, mirror in views:
        C, S, w = paint(name, cam, mesh, col, p, n, mat, mirror); w = w * prefer(name, p, mat, mirror)
        for k in range(len(mats)):                                                      # each picture chose its own shade: bring them together
            g = (mat == k) & (w > .05)
            if g.sum() > 300: C[mat == k] *= np.clip(np.average(base[g], axis=0, weights=w[g]) / np.average(C[g], axis=0, weights=w[g]), .4, 2.2)
        # a colour far from its material's is a line that slipped over an edge
        off = np.linalg.norm(np.log(np.maximum(C, .02)) - np.log(base), axis=1); w = w * (1 - .97 * smooth(1.0, 1.9, off))
        acc += C * w[:, None]; rel += S * w[:, None]; W += w
    k = smooth(.0, .06, W)[:, None]; W = np.maximum(W, 1e-6)[:, None]
    out = acc / W * k + base * .8 * (1 - k)
    # and what is left of the painted light, in patches wider than 8 cm, is pulled back towards the plain colour
    for m_ in range(len(mats)):
        g = mat == m_
        if g.sum() < 300: continue
        cell = np.round((p[g] - p.min(0)) / .03).astype(int) + 9; size = cell.max(0) + 10
        vol = lambda a: nd.gaussian_filter(np.bincount(np.ravel_multi_index(cell.T, size), a, np.prod(size)).reshape(size), 2)[tuple(cell.T)]
        n_ = vol(np.ones(g.sum())); out[g] *= np.stack([(vol(base[g, c]) / np.maximum(vol(out[g, c]), .01 * n_)) ** .65 for c in range(3)], 1)
    return out, rel / W * k


DRAWINGS = [Drawing('front', 0), Drawing('side', np.pi / 2), Drawing('side', np.pi / 2, True), Drawing('back', np.pi), Drawing('front-head', 0), Drawing('side-head', np.pi / 2), Drawing('side-head', np.pi / 2, True), Drawing('back-head', np.pi)]; print('drawings', flush=True)
colour, relief = np.zeros((len(p), 3)), np.zeros((len(p), 3)); q = ~club & ~hand
colour[q], relief[q] = wear(p[q], n[q], mat[q]); colour[hand], relief[hand] = skin_of_arm(p[hand], n[hand])
colour[club], relief[club] = coat([(k, c, False) for k, c in view.CLUB_VIEWS.items()], (cv, cf, fine_c, cm), view.club_colours(cv, cm), p[club], n[club], mat[club], shape.CLUB, view.club_colours(p[club], mat[club]), lambda *a: 1)
mouth = q & (mat == M['mouth']); colour[mouth] = np.array([.16, .04, .04]); relief[mouth] = 0; tooth = q & (mat == M['bone']); colour[tooth] = colour[tooth] * .35 + np.array([.66, .56, .38]) * .65 * np.where(p[tooth, 1:2] > 1, .55 + .45 * smooth(1.855, 1.90, p[tooth, 1:2]), .8)
c = colour[q | hand]; l = c.mean(1, keepdims=True); colour[q | hand] = c * (1 - np.exp(-1.75 * l)) / np.maximum(l, .01)            # the drawings are lit softly and come out dark under the arena's sun

# ------------------------------------------------------------------ normals, in the sheet's own directions
e1, e2 = P[faces[:, 1]] - P[faces[:, 0]], P[faces[:, 2]] - P[faces[:, 0]]; u1, u2 = uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]
det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; det = np.where(np.abs(det) < 1e-14, 1e-14, det)[:, None]
tu, tv = (e1 * u2[:, 1:] - e2 * u1[:, 1:]) / det, (e2 * u1[:, :1] - e1 * u2[:, :1]) / det
nd_ = unit(n + np.clip(relief, -.9, .9)); tn = tu[I[m]]; tb = tv[I[m]]
tx = unit(tn - ns * (tn * ns).sum(1, keepdims=True)); ty = unit(tb - ns * (tb * ns).sum(1, keepdims=True))
tan = unit(np.stack([(nd_ * tx).sum(1), (nd_ * ty).sum(1), np.maximum((nd_ * ns).sum(1), .12)], 1))

skin = q & (mat == 0) | hand; colour[skin] = (colour[skin].mean(1, keepdims=True) * .18 + colour[skin] * .82) * [.96, 1.0, .95]   # the game's grading makes colours stronger
rough = np.select([mat == M[k] for k in shape.MATS], [.66, .4, .3, .45, .62, .95, .42, .5], .66); metal = np.select([mat == M['iron'], mat == M['bracer']], [.8, .35], 0); iron = q & (mat == M['iron']); metal[iron] *= smooth(1.5, 1.2, colour[iron][:, 0] / np.maximum(colour[iron][:, 2], .01))
rough[club] = np.array([.85, .5, .8])[mat[club]]; metal[club] = np.array([0, .8, 0])[mat[club]]
lum = colour.mean(1); rough = np.clip(rough - .25 * (lum - nd.gaussian_filter1d(lum, 9)), .2, 1)


def sheet(vals, fill, size, name, q=88):
    im = np.zeros((ATLAS, ATLAS, 3), np.float32); im[m] = vals
    i = nd.distance_transform_edt(~m, return_distances=False, return_indices=True); im = im[i[0], i[1]]
    Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)).resize((size, size), Image.LANCZOS).save(f'{HOME}/textures/ogre-{name}.jpg', quality=q, subsampling=0 if name == 'normal' else 2)


sheet(colour, 0, ATLAS, 'color'); sheet(tan * .5 + .5, 0, ATLAS, 'normal', 85); sheet(np.stack([np.ones_like(rough), rough, metal], 1), 0, 1024, 'rough', 82)

# ------------------------------------------------------------------ joints

def evened(W, p, faces, free, rounds=14):
    """the weights spread out over the surface where `free` allows, so nothing tears at an armpit or under the belly"""
    _, one = np.unique(np.round(p / 1e-4).astype(int), axis=0, return_inverse=True); one = one.ravel(); n = one.max() + 1; f = one[faces]   # points the texture sheet doubled count as one
    a, b = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).T; i, j = np.r_[a, b, np.arange(n)], np.r_[b, a, np.arange(n)]
    A = sparse.csr_matrix((np.ones(len(i)), (i, j)), (n, n)); A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A; V = np.zeros((n, W.shape[1])); V[one] = W; fr = np.zeros(n); fr[one] = free; fr = fr[:, None]
    for _ in range(rounds): V = V * (1 - fr) + (A @ V) * fr
    return V[one]


def weights(p, mat, faces):
    W = np.zeros((len(p), len(JOINTS))); k = {j: i for i, j in enumerate(JOINTS)}; is_ = lambda *a: np.isin(mat, [M[s] for s in a]); q = p.copy().astype(np.float32); q[:, 0] = np.abs(q[:, 0]); x, y, z = q.T; left = p[:, 0] > 0
    sh, el, wr = (np.array(DRAWN[j], np.float32) for j in ('ShoulderL', 'ElbowL', 'HandL')); ua, fa = unit(el - sh), unit(wr - el); fluff = is_('fur') & (y < .50) & (z < .25) & (z > -.285) & (x > .05) | is_('leather') & (y < .36); cuff = (is_('fur', 'leather') & (x > .38) & (y > .8) & (shape.loft(q, shape.RUFF, 2.1) < .06) & (shape.loft(q, shape.KILT, 2.25) > .03)) | is_('bracer') | is_('iron') & (x > .40) & (y < 1.3); kilt = (is_('fur') & ~fluff & ~cuff)
    near = smooth(-.03, .05, shape.loft(q, shape.TRUNK, 2.15) - np.minimum(shape.loft(q, shape.ARM, 2.05), shape.ball(q, (.40, 1.66, -.065), .125))); plate = is_('iron') & (y > 1.5) & (x > .25); on_belt = is_('leather', 'iron') & (y < 1.12) & (y > .6) & ~cuff
    arm = near * smooth(-.10, .16, (q - sh) @ ua); arm[kilt | on_belt | (y < .8)] = 0; arm[plate] = .62; arm[cuff] = 1
    elb = smooth(-.075, .075, (q - el) @ unit(ua + fa)) * (arm > .3); hand = smooth(-.045, .045, (q - wr) @ fa) * (arm > .5); elb[plate] = 0; elb[cuff] = 1; hand[cuff] = 0
    head = smooth(1.72, 1.92, y + .30 * z) * smooth(.30, .20, x) * (1 - arm) * ~plate; head[is_('leather')] = 0
    low = shape.lips(x) - y; jaw = smooth(-.0015, .004 + .09 * smooth(.095, .15, x) + .05 * smooth(.26, .12, z), low) * smooth(1.74, 1.81, y) * smooth(.06, .18, z); tusk = is_('bone') & (y > 1.5); jaw[tusk] = 1; m_ = is_('mouth'); jaw[m_] = np.where(low > 0, 1, 0)[m_]
    leg = smooth(.80, .62, y) * (arm == 0); leg[on_belt] = 0; leg = np.where(kilt, .8 * smooth(.88, .48, y), leg); leg[fluff] = 1
    gut = smooth(.97, 1.07, y) * smooth(1.50, 1.30, y) * smooth(-.02, .25, z) * smooth(.40, .25, x) * (is_('skin')); gut *= (1 - leg) * (1 - arm)
    side = np.where(kilt, smooth(-.2, .2, p[:, 0]), left); knee = smooth(.53, .41, y) * ~kilt; knee[fluff] = 1; ank = smooth(.19, .11, y) * ~kilt; ank[fluff] = 0
    for s, on in (('L', 1), ('R', 0)):
        a = arm * (left == on); W[:, k['Shoulder' + s]] = a * (1 - elb); W[:, k['Elbow' + s]] = a * elb * (1 - hand); W[:, k['Hand' + s]] = a * elb * hand
        l = leg * (side if on else 1 - side); W[:, k['Hip' + s]] = l * (1 - knee); W[:, k['Knee' + s]] = l * knee * (1 - ank); W[:, k['Ankle' + s]] = l * knee * ank
    rest = np.clip(1 - arm - leg - head, 0, 1); W[:, k['Head']] = head * (1 - jaw); W[:, k['Jaw']] = head * jaw; W[:, k['Belly']] = rest * gut * .85
    up = smooth(1.12, 1.48, y); W[:, k['Chest']] = rest * (1 - gut * .85) * up; W[:, k['Body']] = rest * (1 - gut * .85) * (1 - up)
    free = smooth(.95, .80, head) * ~plate * ~cuff * smooth(.25, .32, y) * ~fluff; W = evened(W, p, faces, free); return pack(W)


def pack(W): i = np.argsort(-W, 1)[:, :3]; w = np.take_along_axis(W, i, 1); return i.astype(np.uint8), w / w.sum(1, keepdims=True)


bi = ~on_club & ~on_hand; vm = bm[cKDTree(bv).query(P[bi], workers=-1)[1]]
skin_f = (np.cumsum(bi) - 1)[faces[bi[faces[:, 0]]]]; ji, jw = weights(P[bi], vm, skin_f); soft = (vm == M['skin']) & ~np.isin(ji[:, 0], [JOINTS.index(j + s) for j in ('Shoulder', 'Elbow', 'Hip') for s in 'LR'])
body = [hang(fatter(P[bi]), soft), None, uv[bi], skin_f, ji, jw]
_, one = np.unique(np.round(P[bi] / 1e-5).astype(np.int64), axis=0, return_inverse=True); nn = np.zeros((one.max() + 1, 3)); fn = np.cross(body[0][skin_f[:, 1]] - body[0][skin_f[:, 0]], body[0][skin_f[:, 2]] - body[0][skin_f[:, 0]]); [np.add.at(nn, one.ravel()[skin_f[:, k]], fn) for k in range(3)]; body[1] = unit(nn)[one.ravel()]
hand_f = (np.cumsum(on_hand) - 1)[faces[on_hand[faces[:, 0]]]]; hp, hn, hu = P[on_hand], N0[on_hand], uv[on_hand]; flip = np.array([-1, 1, 1])
for s, m_ in (('L', np.ones(3)), ('R', flip)):                  # the one fist becomes two; up its stump it goes with the forearm
    w = np.zeros((len(hp), 3)); w[:, 0] = smooth(.05, -.03, hp[:, 1] - J['HandL'][1]); w[:, 1] = 1 - w[:, 0]; i_ = np.tile(np.array([JOINTS.index('Hand' + s), JOINTS.index('Elbow' + s), 0], np.uint8), (len(hp), 1)); k0 = len(body[0]); body = [np.vstack([body[0], hp * m_]), np.vstack([body[1], hn * m_]), np.vstack([body[2], hu]), np.vstack([body[3], (hand_f if s == 'L' else hand_f[:, ::-1]) + k0]), np.vstack([body[4], i_]), np.vstack([body[5], w])]

# ------------------------------------------------------------------ glTF, written by hand: a few plain nodes and meshes
class Glb:
    def __init__(self): self.bin = b''; self.j = dict(asset=dict(version='2.0', generator='build_ogre.py'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], accessors=[], bufferViews=[], buffers=[], extensionsUsed=['KHR_mesh_quantization'], extensionsRequired=['KHR_mesh_quantization'])

    def acc(self, a, kind, norm=False, target=34962):
        ct = {'float32': 5126, 'uint8': 5121, 'int8': 5120, 'uint16': 5123, 'uint32': 5125}[a.dtype.name]; self.bin += b'\0' * (-len(self.bin) % 4); raw = a.tobytes()
        self.j['bufferViews'].append(dict(buffer=0, byteOffset=len(self.bin), byteLength=len(raw), target=target) | ({'byteStride': a.strides[0]} if target == 34962 else {})); self.bin += raw
        d = dict(bufferView=len(self.j['bufferViews']) - 1, componentType=ct, count=len(a), type=kind)
        if norm: d['normalized'] = True
        if kind == 'VEC3' and ct == 5126: d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
        self.j['accessors'].append(d); return len(self.j['accessors']) - 1

    def mesh(self, name, p, n, f, uv=None, ji=None, jw=None):
        n8 = np.zeros((len(n), 4), np.int8); n8[:, :3] = np.round(n * 127); A = dict(POSITION=self.acc(p.astype(np.float32), 'VEC3'), NORMAL=self.acc(n8, 'VEC3', True))
        if uv is not None: A['TEXCOORD_0'] = self.acc(np.round(uv * 65535).astype(np.uint16), 'VEC2', True)
        if ji is not None: z = np.zeros((len(ji), 1)); A['_JOINT'] = self.acc(np.hstack([ji, z]).astype(np.uint8), 'VEC4'); A['_WEIGHT'] = self.acc(np.round(np.hstack([jw, z]) * 255).astype(np.uint8), 'VEC4', True)
        fl = f.reshape(-1); fl = fl.astype(np.uint16 if fl.max() < 65535 else np.uint32); self.j['meshes'].append(dict(name=name, primitives=[dict(attributes=A, indices=self.acc(fl, 'SCALAR', target=34963))])); return len(self.j['meshes']) - 1

    def node(self, name, parent=None, **k):
        self.j['nodes'].append(dict(name=name, **k)); i = len(self.j['nodes']) - 1
        (self.j['scenes'][0]['nodes'] if parent is None else self.j['nodes'][parent].setdefault('children', [])).append(i); return i

    def save(self, path):
        self.j['buffers'] = [dict(byteLength=len(self.bin))]; js = json.dumps(self.j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); b = self.bin + b'\0' * (-len(self.bin) % 4)
        open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(b)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(b), 0x004E4942) + b)


def ball(c, r, squash=(1, 1, 1), n=14):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing='ij'); d = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1).reshape(-1, 3)
    q = np.arange((n - 1) * 2 * n).reshape(n - 1, 2 * n)[:, :-1].reshape(-1); f = np.vstack([np.stack([q, q + 1, q + 2 * n], 1), np.stack([q + 1, q + 2 * n + 1, q + 2 * n], 1)]); return d * r * np.array(squash) + c, unit(d / np.array(squash)), f


g = Glb(); ids = {}
unspin = lambda v, a: np.array([v[0] * np.cos(a) + v[1] * np.sin(a), -v[0] * np.sin(a) + v[1] * np.cos(a), v[2]])
for j in JOINTS:
    pa = PARENT.get(j); t = np.array(J[j], float) - (np.array(J[pa], float) if pa else 0); ex = {}
    if j[:4] in ('Shou', 'Elbo'):
        ex['bind'] = round(turn[j] - turn.get(pa, 0), 4)
    if pa in turn: t = unspin(t, turn[pa])
    if j == 'HandR': ex['grip'] = [round(float(-cast_hand.GRIP[0] * SIZE), 4), round(float(cast_hand.GRIP[1] * SIZE), 4), 0]
    ids[j] = g.node(j, ids.get(pa), translation=[round(float(x), 5) for x in t], **({'extras': ex} if ex else {}))
rc = np.cumsum(on_club) - 1; g.node('Skin', ids['Body'], mesh=g.mesh('Skin', body[0], body[1], body[3], body[2], body[4], body[5])); g.node('Club', mesh=g.mesh('Club', P[on_club] - OFF, N0[on_club], rc[faces[on_club[faces[:, 0]]]], uv[on_club]))
H = np.array(J['Head'])
for name, r, dz, sq in (('Eyes', shape.EYE[3], 0, (1, 1, 1)), ('Pupils', .0080, shape.EYE[3] - .0030, (.75, 1.2, .5))):
    parts = [ball(np.array([s * shape.EYE[0], shape.EYE[1], shape.EYE[2] + dz]) - H, r, sq) for s in (1, -1)]; k = len(parts[0][0]); g.node(name, ids['Head'], mesh=g.mesh(name, np.vstack([a[0] for a in parts]), np.vstack([a[1] for a in parts]), np.vstack([parts[0][2], parts[1][2] + k])))
g.save(HOME + '/models/ogre.glb'); print(JOINTS, os.path.getsize(HOME + '/models/ogre.glb'))
