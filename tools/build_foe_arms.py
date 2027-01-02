"""The goblin's knife, the cave elf's dagger, the skeleton's sword and shield, and the floating orb, from their pictures in art/foes.

Run:  python3 tools/build_foe_arms.py        (numpy scipy scikit-image Pillow opencv-python-headless fast-simplification; 20 s)
Writes models/foe-arms.glb (Cleaver, Dagger, Sword, Shield) + textures/foe-arms-*.jpg, and models/orb.glb (Stone, Eye) + textures/orb-*.jpg.

A weapon is cut out of its picture; how far a point lies from the outline says how thick it is there: grips, guards and pommels are
round, blades are ground to an edge. Both faces wear the picture. Handle middle at 0, blade along +z, the picture's up is +y.
The orb is a ball with the cracks and lids of its three drawings pressed in, and an eyeball that turns by itself.
"""
import pathlib, sys
import numpy as np, cv2, fast_simplification
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ogre_shape import mesh, smin, smax
from ogre_views import normals, unit
from glb import Glb
HOME = pathlib.Path(__file__).resolve().parent.parent; ART = HOME / 'art' / 'foes'; A = 1024
ease = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
read = lambda n: np.asarray(Image.open(ART / f'{n}.jpg').convert('RGB'))
store = lambda a, name, q=88: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(HOME / 'textures' / name, quality=q, subsampling=0)


def cut(im, grow=8):
    """-> what belongs to the thing, without its shadow on the table"""
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32); h, w = lab.shape[:2]; far = np.linalg.norm(lab - cv2.GaussianBlur(np.where(nd.binary_dilation(np.linalg.norm(lab - np.median(lab[:30].reshape(-1, 3), 0), axis=2) > 30, iterations=14)[..., None], np.median(lab[:30].reshape(-1, 3), 0), lab), (0, 0), 25), axis=2)
    m = np.full((h, w), cv2.GC_BGD, np.uint8); m[nd.binary_dilation(far > 30, iterations=grow)] = cv2.GC_PR_BGD; m[far > 45] = cv2.GC_PR_FGD; m[far > 90] = cv2.GC_FGD; cv2.grabCut(im, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK); m = (m & 1).astype(bool); m = nd.binary_fill_holes(nd.binary_opening(m, iterations=2)); lab_, n = nd.label(m); return lab_ == 1 + np.argmax(np.bincount(lab_.ravel())[1:])


# the outlines, read off the pictures: along the top, then back along the bottom (the soft shadow on the table fools every automatic cut)
TRACE = dict(
    cleaver=[(66, 322), (70, 290), (84, 264), (98, 253), (112, 258), (128, 272), (142, 275), (260, 272), (430, 280), (454, 283), (466, 240), (472, 223), (482, 221), (492, 228), (492, 284), (700, 289), (1000, 292), (1300, 289), (1474, 283), (1464, 303), (1430, 336), (1380, 368), (1310, 398), (1230, 411), (1100, 415), (920, 407)] + [q for x in range(905, 545, -33) for q in ((x, 383 + (x - 550) * .062), (x - 17, 396 + (x - 550) * .060))] + [(520, 384), (488, 383), (470, 430), (462, 446), (450, 440), (448, 420), (452, 382), (300, 374), (140, 366), (116, 376), (98, 396), (84, 382), (70, 350)],
    dagger=[(64, 332), (72, 316), (80, 296), (90, 274), (100, 263), (112, 272), (130, 286), (160, 296), (200, 286), (280, 282), (430, 284), (466, 284), (478, 240), (470, 220), (482, 207), (500, 214), (498, 226), (492, 250), (498, 284), (560, 286), (800, 293), (1100, 302), (1300, 309), (1482, 316), (1470, 334), (1420, 358), (1340, 383), (1260, 396), (1150, 398), (900, 391), (600, 379), (566, 378), (554, 388), (546, 378), (520, 376), (494, 386), (484, 436), (480, 452), (466, 456), (455, 446), (466, 430), (470, 384), (430, 372), (300, 376), (170, 368), (130, 382), (106, 402), (94, 388), (80, 358), (66, 346)],
    sword=[(48, 832 - 500), (52, 308), (66, 288), (84, 276), (98, 277), (106, 296), (124, 306), (150, 308), (240, 300), (320, 302), (346, 298), (352, 222), (344, 208), (352, 196), (368, 195), (377, 206), (372, 220), (364, 222), (366, 294), (500, 295), (900, 303), (1310, 305), (1380, 310), (1450, 322), (1494, 834 - 500), (1450, 354), (1380, 369), (1300, 375), (1000, 368), (500, 361), (380, 366), (362, 374), (362, 446), (371, 462), (364, 476), (348, 479), (337, 466), (340, 452), (348, 446), (346, 362), (250, 364), (150, 358), (112, 364), (98, 392), (84, 393), (64, 376), (52, 354)])


def traced(name, im): return cv2.fillPoly(np.zeros(im.shape[:2], np.uint8), [np.round(np.array(TRACE[name])).astype(np.int32)], 1) > 0


def weapon(name, long, guard, grip, thick, sharp, flip=False):
    """guard, grip: where along the picture (0 to 1) the blade begins, and the middle of the handle"""
    im = read(name); m = traced(name, im); ys, xs = np.nonzero(m); blade = xs > xs.min() + guard * np.ptp(xs); k = np.polyfit(xs[blade], ys[blade], 1)[0] if name != 'cleaver' else 0; R = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), float(np.degrees(np.arctan(k))), 1)
    im = cv2.warpAffine(im, R, im.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); m = cv2.warpAffine(m.astype(np.uint8), R, im.shape[1::-1]) > 0; ys, xs = np.nonzero(m); x0, x1 = xs.min(), xs.max(); px = long / (x1 - x0); gx = x0 + grip * (x1 - x0); col = m[:, int(gx)]; gy = np.flatnonzero(col).mean(); i = nd.distance_transform_edt(~nd.binary_erosion(m, iterations=3), return_distances=False, return_indices=True); im = im[i[0], i[1]]
    d = nd.gaussian_filter((nd.distance_transform_edt(m) - nd.distance_transform_edt(~m)) * px, 1.2); u = (np.arange(im.shape[1]) - x0) / (x1 - x0); core = nd.maximum_filter(np.maximum(d, 0), (int(.05 / px), 9)); round_ = np.sqrt(np.maximum(core ** 2 - np.maximum(core - np.maximum(d, 0), 0) ** 2, 0)) * 1.0; flat = np.minimum(np.maximum(d, 0) * sharp, thick); g = ease(guard + .004, guard - .004, u)[None]; t = flat * (1 - g) + np.minimum(round_, .019) * g
    t = nd.gaussian_filter(t, 1.0) + .0006; at = lambda a, p: nd.map_coordinates(a.astype(np.float32), [gy - p[:, 1] / px, gx + p[:, 2] / px], order=1, mode='nearest'); f = lambda p: np.maximum(np.abs(p[:, 0]) - at(t, p), -at(d, p))[:, None].astype(np.float32)
    lo, hi = ((x0 - gx) * px - .01, (x1 - gx) * px + .01); yl, yh = (gy - ys.max()) * px - .01, (gy - ys.min()) * px + .01; v, tri, _ = mesh(f, (-.026, yl, lo), (.026, yh, hi), .0016); v, tri = fast_simplification.simplify(v, tri, target_count=1600, agg=3)
    return dict(name=name.capitalize(), v=v, f=tri.astype(np.int32), im=im, px=px, gx=gx, gy=gy, x=(x0 - 6, x1 + 6), y=(ys.min() - 6, ys.max() + 6), blade=x0 + guard * (x1 - x0))


def arms():
    sheet = np.full((A, A, 3), .3, np.float32); rough = np.zeros((A, A, 3), np.float32); rough[..., 0] = 1; rough[..., 1] = .6; G = Glb(); y = 4; out = []
    for w in (weapon('cleaver', .52, .306, .165, .0035, .42), weapon('dagger', .47, .310, .175, .0045, .42), weapon('sword', 1.0, .222, .130, .0050, .45)):
        k = (A - 8) / (w['x'][1] - w['x'][0]); h = int((w['y'][1] - w['y'][0]) * k); tile = cv2.resize(w['im'][w['y'][0]:w['y'][1], w['x'][0]:w['x'][1]], (A - 8, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; sheet[y:y + h, 4:A - 4] = tile; iron = (np.arange(A - 8) / k + w['x'][0] > w['blade'])[None] * ease(.34, .16, tile.max(2) - tile.min(2)) * ease(.06, .16, tile.mean(2)); rough[y:y + h, 4:A - 4, 1] = .62 - .30 * iron; rough[y:y + h, 4:A - 4, 2] = .15 + .75 * iron
        v = w['v']; uv = np.stack([(4 + (w['gx'] + v[:, 2] / w['px'] - w['x'][0]) * k) / A, (y + (w['gy'] - v[:, 1] / w['px'] - w['y'][0]) * k) / A], 1); out.append((w['name'], v, w['f'], uv)); print(w['name'], len(w['f']), 'row', y, h, 'size', np.ptp(v, 0).round(3)); y += h + 6
    # the shield: a slightly domed board with a rim and an iron boss, hollow behind it
    im = read('shield'); m = cut(im); ys, xs = np.nonzero(m); cx, cy, r = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, (np.ptp(xs) + np.ptp(ys)) / 4; S = 410; Y, X = np.mgrid[:S, :S]; X, Y = (X + .5) / S * 2 - 1, (Y + .5) / S * 2 - 1; face = np.stack([nd.map_coordinates(im[..., c].astype(np.float32), [cy + Y * r * .99, cx + X * r * .99], order=1, mode='nearest') for c in range(3)], -1) / 255; q = np.hypot(X, Y)
    back = face[:, ::-1].copy(); hole = q < .33; back[hole] = np.roll(back, int(S * .30), 0)[hole]; back *= .62; board = ease(.93, .90, q) * ease(.27, .30, q)
    # a dished circle of rings: front, rim, back
    R_, n = .30, 40; rings = [(0, .062), (.10, .060), (.19, .044), (.235, .026), (.30, .0235), (.60, .017), (.90, .006), (.915, .013), (.985, .011), (1, .004)]; rear = [(1, -.004), (.97, -.008), (.90, -.006), (.60, .006), (.28, .013), (.22, .016), (.10, .045), (0, .047)]; V_, U_ = [], []
    for side, rr in ((0, rings), (1, rear)):
        for q_, z in rr: a = np.arange(n + 1) / n * 2 * np.pi; c, s = np.cos(a) * q_, np.sin(a) * q_; V_.append(np.stack([c * R_, s * R_, np.full(n + 1, z)], 1)); U_.append(np.stack([((c if not side else -c) * .5 + .5) * S + 6 + side * (S + 10), (.5 - s * .5) * S + y], 1) / A)
    V_, U_ = np.concatenate(V_), np.concatenate(U_); i = (np.arange(len(rings) + len(rear) - 1)[:, None] * (n + 1) + np.arange(n)).ravel(); f = np.vstack([np.stack([i, i + n + 1, i + 1], 1), np.stack([i + 1, i + n + 1, i + n + 2], 1)]); ok = np.linalg.norm(np.cross(V_[f[:, 1]] - V_[f[:, 0]], V_[f[:, 2]] - V_[f[:, 0]]), axis=1) > 1e-9; f = f[ok]
    bar = lambda p: np.maximum(np.hypot(p[:, 1], p[:, 2] + .030 - 3.2 * p[:, 0] ** 2) - .011, np.abs(p[:, 0]) - .115)[:, None]; bv, bf, _ = mesh(bar, (-.13, -.02, -.05), (.13, .02, .03), .003); bv, bf = fast_simplification.simplify(bv, bf, target_count=260, agg=3); bu = np.stack([(S + 16 + S * (.5 + bv[:, 0] * .8)) / A, (y + S * (.04 + bv[:, 1] * .9 + .02)) / A], 1); out.append(('Shield', np.vstack([V_, bv]), np.vstack([f, bf + len(V_)]).astype(np.int32), np.vstack([U_, bu]))); print('Shield', len(f), 'row', y)
    for k, t in enumerate((face, back)): sheet[y:y + S, 6 + k * (S + 10):6 + k * (S + 10) + S] = t; rough[y:y + S, 6 + k * (S + 10):6 + k * (S + 10) + S, 1] = .5 + .35 * board; rough[y:y + S, 6 + k * (S + 10):6 + k * (S + 10) + S, 2] = .7 * (1 - board)
    grey = np.log(np.maximum(sheet.mean(2), .05)); hgt = nd.gaussian_filter(grey, .8) - nd.gaussian_filter(grey, 7); gy, gx = np.gradient(hgt); nn = unit(np.stack([-gx * 1.6, gy * 1.6, np.ones_like(gx)], -1)); store(sheet, 'foe-arms-color.jpg'); store(nn * .5 + .5, 'foe-arms-normal.jpg'); store(rough, 'foe-arms-rough.jpg')
    for name, v, f, uv in out:
        N = normals(v, f)
        if name == 'Shield':                                    # the seam of the turned circle must not show
            _, one = np.unique(np.round(v[:len(V_)], 5), axis=0, return_inverse=True); one = one.ravel(); s = np.zeros((one.max() + 1, 3)); np.add.at(s, one, N[:len(V_)]); N[:len(V_)] = unit(s)[one]
        G.node(name, mesh=G.mesh(name, v, N, f, uv))
    G.save(HOME / 'models' / 'foe-arms.glb')


def orb():
    R = .165; im = {k: read(f'orb-{k}').astype(np.float32) / 255 for k in ('front', 'side', 'back')}; spot = dict(front=(.506, .509, .451, .451), side=(.543, .506, .419, .451), back=(.496, .505, .451, .451))
    def look(view, d):
        a = im[view]; h, w = a.shape[:2]; cx, cy, rx, ry = spot[view]; x, y = {'front': (d[..., 0], d[..., 1]), 'back': (-d[..., 0], d[..., 1]), 'side': (-d[..., 2], d[..., 1])}[view]; r = np.hypot(x, y); s = np.minimum(1, .955 / np.maximum(r, 1e-6)); at = [(cy - y * s * ry) * h, (cx + x * s * rx) * w]; return np.stack([nd.map_coordinates(a[..., c], at, order=1, mode='nearest') for c in range(3)], -1)
    def paint(d):
        w = np.stack([np.maximum(d[..., 2], 0) ** 5 + 1e-5, np.abs(d[..., 0]) ** 5 * (d[..., 2] < .62), np.maximum(-d[..., 2], 0) ** 5], -1); w /= w.sum(-1, keepdims=True); return look('front', d) * w[..., :1] + look('side', d) * w[..., 1:2] + look('back', d) * w[..., 2:]
    lidtop, lidlow = lambda x: np.interp(x, [-.63, -.45, -.2, 0, .2, .45, .61], [-.04, .17, .36, .41, .35, .15, -.04]), lambda x: np.interp(x, [-.63, -.45, -.2, 0, .2, .45, .61], [-.04, -.18, -.31, -.33, -.31, -.20, -.04])
    gap = lambda d: np.where((d[..., 0] > -.63) & (d[..., 0] < .61), np.maximum(d[..., 1] - lidtop(d[..., 0]), lidlow(d[..., 0]) - d[..., 1]), np.hypot(np.minimum(np.abs(d[..., 0] + .63), np.abs(d[..., 0] - .61)), d[..., 1] + .04)) + (d[..., 2] < 0) * 9.
    def far(d):                                                 # how far out the surface is, in this direction
        c = paint(d); l = c.mean(-1); glow = ease(.25, .55, c[..., 2] - c[..., 0]) * ease(.45, .7, c[..., 1]); g = gap(d); lid = ease(.26, .10, g) * ease(-.06, .02, g); return R * (1 + .035 * np.clip(l - .3, -.3, .25) * (1 - glow) - .05 * glow * (g > .2) + .13 * lid - .22 * ease(.01, -.07, g))
    # an even ball of triangles
    t = (1 + 5 ** .5) / 2; v = unit(np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)); f = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    def finer(v, f): e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); u, i = np.unique(e, axis=0, return_inverse=True); i = i.ravel() + len(v); a, b, c = np.split(i, 3); return np.vstack([v, unit(v[u].mean(1))]), np.vstack([np.stack([f[:, 0], a, c], 1), np.stack([a, f[:, 1], b], 1), np.stack([c, b, f[:, 2]], 1), np.stack([a, b, c], 1)])
    for _ in range(6): v, f = finer(v, f)
    p = (v * far(v)[:, None]).astype(np.float32); p, f = fast_simplification.simplify(p, f.astype(np.int32), target_count=7000, agg=3); N = normals(p, f); front = p[f].mean(1)[:, 2] > 0; W = 90 / 104; B = A // 2
    parts, n0, P, Q, U, F = [], 0, [], [], [], []
    for k, side in enumerate((front, ~front)): use, g = np.unique(f[side], return_inverse=True); d = unit(p[use]); z = d[:, 2] * (1 if k == 0 else -1); r = np.arccos(np.clip(z, -1, 1)) / np.pi * 2 * W; h = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9); P.append(p[use]); Q.append(N[use]); U.append(np.stack([(k + .5 + .5 * r * d[:, 0] / h) / 2, .25 - .25 * r * d[:, 1] / h], 1)); F.append(g.reshape(-1, 3) + n0); n0 += len(use)
    G = Glb(); G.node('Stone', mesh=G.mesh('Stone', np.vstack(P), np.vstack(Q), np.vstack(F).astype(np.int32), np.vstack(U)))
    col = np.zeros((A, A, 3), np.float32); Y, X = np.mgrid[:B, :B]; X, Y = (X + .5) / B * 2 - 1, 1 - (Y + .5) / B * 2; r = np.hypot(X, Y); th = np.minimum(r / W, 2) * np.pi / 2
    for k in (0, 1): d = np.stack([np.sin(th) * X / np.maximum(r, 1e-9), np.sin(th) * Y / np.maximum(r, 1e-9), np.cos(th) * (1 - 2 * k)], -1); c = paint(d); c = np.where((gap(d) < .0)[..., None], .02, c); col[:B, k * B:k * B + B] = c
    # the eyeball: its own ball, the iris and the white around it taken from the front drawing
    er = .60; ez = .40; n = 28; a, b = np.meshgrid(np.linspace(0, np.pi, 15), np.linspace(0, 2 * np.pi, n + 1), indexing='ij'); d = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3); i = (np.arange(14)[:, None] * (n + 1) + np.arange(n)).ravel(); ef = np.vstack([np.stack([i, i + n + 1, i + 1], 1), np.stack([i + 1, i + n + 1, i + n + 2], 1)]); u = np.sin(np.minimum(a, np.pi / 2)) + np.maximum(a - np.pi / 2, 0) * .0; eu = np.stack([(.5 + .47 * u * np.cos(b)).ravel() / 2, .5 + (.5 - .47 * u * np.sin(b)).ravel() / 2], 1)
    X2, Y2 = X / .94, Y / .94; q = np.stack([X2 * er - .005, Y2 * er + .035, np.full_like(X2, .8)], -1); c = look('front', q); g = gap(q); white = np.median(c[(g < -.06) & (np.hypot(X2, Y2) * er > .42)].reshape(-1, 3), 0); rim = ease(-.10, -.02, g)[..., None] * (np.hypot(X2, Y2)[..., None] * er > .30); c = c * (1 - rim) + (white * .92) * rim; col[B:, :B] = c
    G.node('Eye', mesh=G.mesh('Eye', d * er * R, d, ef.astype(np.int32), eu), translation=[0, .035 * R, ez * R]); G.save(HOME / 'models' / 'orb.glb')
    glow = ease(.28, .60, col[..., 2] - col[..., 0]) * ease(.42, .75, col[..., 1]); glow = np.maximum(glow, .35 * nd.gaussian_filter(glow, 5)); store(col, 'orb-color.jpg'); store(col * glow[..., None], 'orb-glow.jpg'); print('orb', len(f), 'and', len(ef))


if __name__ == '__main__': arms(); orb()
