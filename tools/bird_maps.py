"""Turns the Thornbeak's Nano Banana sheets into its 3D shape and textures. Used by build_thornbeak.py; needs numpy, scipy, Pillow.

art/thornbeak/ holds a drawing of the whole bird (color.jpg: right side, front, back) and drawings of what that one hides, as
if it were a model kit: body.jpg (the right side without legs, tail and thorns), top.jpg (that body from above and below),
leg.jpg, foot.jpg (from above) and parts.jpg (the tail from above and below, a thorn). Each has a -normal and a -depth map.

Every part is symmetrical, so half of it is measured and the other half is its mirror. The side views give a thickness for
every point (solve): it follows the slopes in the normal map, stays near the depth map, which is scaled to the widths the
other views show, and runs out at the outline. Parts are in metres in the game's axes: +Y up, +Z forward, +X the half measured.
"""
import functools, pathlib
import numpy as np
from PIL import Image
from scipy import ndimage as nd, sparse as sp
from scipy.sparse.linalg import cg
from hero_maps import nets, calm

ART = pathlib.Path(__file__).resolve().parent.parent / 'art' / 'thornbeak'
PXM = 1100                         # pixels per metre in body.jpg and leg.jpg, which share one frame
SOLE, MID = 3349, 2354             # there: the row of the soles, and the column the bird turns about
STEP = 6
HIP, KNEE, ANKLE = (1.235, 0.00), (0.835, 0.235), (0.115, -0.045)   # (y, z) in the drawn pose
NECK1, NECK2, HEAD, JAW = (1.86, 0.78), (2.13, 1.00), (2.40, 1.19), (2.404, 1.296)
EYE, EYE_R = (2.536, 1.366), 0.036
TAIL, TAIL_LIFT = (1.50, -0.90), 0.39
FRONT = (3491, 442, PXM / 1.6788)  # the front view on color.jpg: its middle column, the row where body.jpg's first row lies, its scale
TOPVIEW = (1176.5, 2985, 1048)     # top.jpg: rows of the two middles, pixels per metre; it is as long as the side view
FOOT = (2048, 2900, 4240)          # foot.jpg: middle column, row of the ankle, pixels per metre
FAN = ((846, 2356), 2500, 1615)    # parts.jpg: the tail's two middles, the row of its root, pixels per metre
THORN = (4477, 5128, 586, 2508)    # and the thorn's box


@functools.lru_cache(None)
def sheet(name):
    im = Image.open(ART / f'{name}.jpg')
    a = np.asarray(im, np.float32)
    return a / 127.5 - 1 if name.endswith('normal') else a / 255


def small(a, k):
    h, w = a.shape[0] // k, a.shape[1] // k
    return a[:h * k, :w * k].reshape(h, k, w, k, -1).mean((1, 3)).squeeze()


def biggest(m):
    lab, k = nd.label(nd.binary_opening(m)); return lab == np.argmax(nd.sum(m, lab, range(1, k + 1))) + 1


def solve(m, n, want, s, hold=0.08, edge=0.004):
    """Thickness on mask m: slopes from the normals n, near `want`, thin at the outline. s = metres per cell."""
    N = int(m.sum()); ids = -np.ones(m.shape, int); ids[m] = np.arange(N); I, J, W, B, r = [], [], [], [], 0
    nz = np.maximum(n[..., 2], 0.3); sol = want[m]; z = want
    for ax, g in ((1, np.clip(-n[..., 0] / nz, -2.5, 2.5) * s), (0, np.clip(n[..., 1] / nz, -2.5, 2.5) * s)):
        a = (slice(None), slice(0, -1)) if ax else (slice(0, -1), slice(None)); b = (slice(None), slice(1, None)) if ax else (slice(1, None), slice(None))
        k = m[a] & m[b]; e = (g[a] + g[b])[k] / 2; dz = (z[b] - z[a])[k]; jump = np.abs(dz - e) > 0.02; e = np.where(jump, dz, e); wt = np.where(jump, 0.1, 1.0)
        q = np.arange(r, r + len(e)); r += len(e); I += [q, q]; J += [ids[b][k], ids[a][k]]; W += [wt, -wt]; B.append(e * wt)
    q = np.arange(r, r + N); r += N; I.append(q); J.append(np.arange(N)); W.append(np.full(N, hold)); B.append(sol * hold)
    k = ids[m & ~nd.binary_erosion(m)]; q = np.arange(r, r + len(k)); r += len(k); I.append(q); J.append(k); W.append(np.full(len(k), 1.0)); B.append(np.full(len(k), edge))
    A = sp.csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(r, N)); K = (A.T @ A).tocsr()
    x, _ = cg(K, A.T @ np.concatenate(B), x0=sol, rtol=1e-4, maxiter=500, M=sp.diags(1 / K.diagonal()))
    out = np.zeros(m.shape); out[m] = np.maximum(x, 0); return out


def solid(m, top, low, s):
    """The closed surface between two height fields (rows, columns -> height) on mask m, as (row, column, height) and quads."""
    d = nd.distance_transform_edt(~m, return_indices=True); idx = tuple(d[1]); out = d[0] * s; mid = ((top + low) / 2)[idx]
    F = np.where(m, top, mid - out * 1.5); L = np.where(m, low, mid + out * 1.5); steep = lambda a: np.sqrt(1 + np.minimum(sum(g ** 2 for g in np.gradient(a, s)), 9))
    hs = np.arange(min(low[m].min(), 0) - 3 * s, top[m].max() + 3 * s, s, np.float32)
    f = np.maximum((hs - F[..., None]) / steep(F)[..., None], (L[..., None] - hs) / steep(L)[..., None]).astype(np.float32)
    ins = nd.gaussian_filter(nd.distance_transform_edt(m) - d[0], 1.0); f = np.maximum(f, ((0.8 - ins) * s)[..., None].astype(np.float32))
    f = nd.gaussian_filter(np.clip(f, -4 * s, 4 * s), 0.7); f = np.pad(f, 1, constant_values=s)
    return nets(f, (-s, -s, hs[0] - s), s)


def halves(v, q, x):
    """Turns nets' (row, column, height) quads round where the axes were swapped, so that they face outward again."""
    p = v[q[::7]]; vol = np.einsum('ij,ij->i', np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 0] - v.mean(0)).sum()
    return v, q if vol > 0 else q[:, ::-1]


def side_part(name, k=STEP):
    s = k / PXM; m = biggest(small(sheet(name + '-depth'), k) > 0.13); d = small(sheet(name + '-depth'), k); n = small(sheet(name + '-normal'), k)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True); h, w = m.shape
    return m, d, n, (SOLE / k - np.arange(h) - 0.5) * s, (np.arange(w) + 0.5 - MID / k) * s, s


def smooth_ends(a, ok, sig):
    a = np.interp(np.arange(len(a)), np.flatnonzero(ok), a[ok]); return nd.gaussian_filter1d(nd.median_filter(a, 9), sig)


def body():
    m, d, n, y, z, s = side_part('body')
    # how wide it is: column by column from above, and row by row from the front for the neck and head, which rise out of it
    t = sheet('top-depth')[200:2048] > 0.13; cols = np.arange(t.shape[1]); wide = np.zeros(t.shape[1]); hit = t.sum(0) > 8
    wide[hit] = [np.percentile(np.abs(np.flatnonzero(t[:, c]) + 200 - TOPVIEW[0]), 96) / TOPVIEW[2] for c in cols[hit]]
    ends = z[np.flatnonzero(m.any(0))[[0, -1]]]; top_w = np.interp(z, np.linspace(*ends, hit.sum()), wide[hit])
    c0, r0, sc = FRONT; f = sheet('bare-depth')[:, 2900:4100] > 0.13; rows = np.clip((r0 + (SOLE - y * PXM) / PXM * sc).astype(int), 0, len(f) - 1)
    fr = np.array([f[r].sum() / 2 / sc for r in rows])
    neck = np.clip((y - 1.80) / 0.12, 0, 1)[:, None] * np.clip((z - 0.45) / 0.15, 0, 1)[None]; beak = np.clip((z - 1.50) / 0.12, 0, 1)[None]
    lin = nd.gaussian_filter(d, 2); want = np.where(m, 0.9 * np.clip(lin - 0.40, 0, 1), 0)
    ins = nd.distance_transform_edt(m) * s
    for turn in range(3):
        torso = m & (neck < 0.5); up = m & (neck >= 0.5) & (beak < 0.5); tip = m & (beak >= 0.5)
        def fit(part, ax, target):
            q = np.where(part, want, 0).max(ax); ok = part.any(ax) & (q > 1e-3); return smooth_ends(np.where(ok, target / np.maximum(q, 1e-3), 1), ok, 4) if ok.any() else np.ones(len(target))
        kt, ku, kb = fit(torso, 0, top_w)[None], fit(up, 1, fr)[:, None], fit(tip, 0, top_w)[None]
        want = want * np.clip((kt * (1 - neck) + ku * neck) * (1 - beak) + kb * beak, 0.3, 3)
        want = np.minimum(want, 0.02 + np.sqrt(ins * 2.2 * np.maximum(want, 0.02)))  # round toward the outline
        want = solve(m, n, want, s)
        print('body: widest %.2f m, neck %.2f, beak %.2f' % tuple(want[p].max() * 2 for p in (torso, up, tip)))
    # breast, back and belly are round, not a keel: what the side view sees edge on is filled out to a quarter circle
    plain = nd.binary_opening(m, np.hypot(*np.mgrid[-9:10, -9:10]) < 9.5) & (beak < 0.5); ins = nd.gaussian_filter(nd.distance_transform_edt(plain), 2) * s
    big = np.minimum(nd.gaussian_filter(nd.maximum_filter(want, 45), 12), 0.30) * (1 - np.clip((-1.0 - z) / 0.3, 0, 1))[None]
    want = np.where(plain, np.maximum(want, 0.88 * np.sqrt(np.clip(2 * big * ins - ins ** 2, 0, None)) * (ins < big)), want)
    want = nd.gaussian_filter(want, 1.2) * m
    v, q = solid(m, want, -want, s); v = np.stack([v[:, 2], y[0] - v[:, 0], z[0] + v[:, 1]], 1)
    return halves(calm_x(v, q), q, 0) + (dict(m=m, h=want, y=y, z=z, s=s),)


def calm_x(v, q, turns=8):
    return calm(v[:, [2, 1, 0]], q, turns)[:, [2, 1, 0]]


def leg():
    m, d, n, y, z, s = side_part('leg'); yy, zz = np.meshgrid(y, z, indexing='ij')
    # only as much thigh as turns inside the body (a ball about the hip), and no foot: that has its own drawing
    ball = (yy - HIP[0]) ** 2 + (zz - HIP[1]) ** 2 < 0.31 ** 2; m = m & (ball | (yy < HIP[0] - 0.10) & ((yy < 0.80) | (np.abs(zz - HIP[1] - 0.35 * (HIP[0] - yy)) < 0.27)))
    m &= (yy > ANKLE[0]) | ((yy - ANKLE[0]) ** 2 + (zz - ANKLE[1]) ** 2 < 0.075 ** 2); m &= (yy > 0.21) | (np.abs(zz - ANKLE[1]) < 0.10); m = biggest(m)
    lo = np.array([np.flatnonzero(r)[0] if r.any() else 0 for r in m]); hi = np.array([np.flatnonzero(r)[-1] if r.any() else 0 for r in m]); ok = m.any(1)
    lo, hi = (smooth_ends(a.astype(float), ok, 3) for a in (lo, hi)); half = np.maximum((hi - lo) / 2, 1); u = (np.arange(len(z))[None] - ((lo + hi) / 2)[:, None]) / half[:, None]
    lens = np.sqrt(np.clip(1 - u ** 2, 0, 1)) * half[:, None] * s * (0.92 - 0.26 * np.clip((yy - 0.55) / 0.25, 0, 1)); cap = np.sqrt(np.clip(1 - ((yy - HIP[0]) / 0.31).clip(0) ** 2, 0, 1))
    h = solve(m, n, np.where(m, lens * cap, 0), s, hold=0.15); h = nd.gaussian_filter(h, 0.8) * m; print('leg: thigh %.2f m, shin %.2f thick' % (h[y > 0.8].max() * 2, h[(y > 0.25) & (y < 0.4)].max() * 2))
    v, q = solid(m, h, -h, s); v = np.stack([v[:, 2], y[0] - v[:, 0], z[0] + v[:, 1]], 1)
    return halves(calm_x(v, q), q, 0) + (dict(m=m, h=h, y=y, z=z, s=s),)


def flat(name, box, c0, r0, sc, k, shape):
    """A part drawn from above, lying flat: columns run to its left and right, rows up the picture are forward."""
    a, b, t, l = box; crop = lambda x: small(x[t:l, a:b], k); d, n = crop(sheet(name + '-depth')), crop(sheet(name + '-normal')); m = biggest(d > 0.13)
    s = k / sc; x = (np.arange(m.shape[1]) + 0.5 + (a - c0) / k) * s; z = ((r0 - t) / k - np.arange(m.shape[0]) - 0.5) * s
    ins = nd.distance_transform_edt(m) * s; top, low = shape(m, d, n / np.linalg.norm(n, axis=-1, keepdims=True), ins, x, z, s)
    v, q = solid(m, top, low, s); return halves(np.stack([x[0] + v[:, 1], v[:, 2], z[0] - v[:, 0]], 1), q, 0) + (dict(m=m, ins=ins),)


def foot():
    def shape(m, d, n, ins, x, z, s):
        d = nd.gaussian_filter(d, 1); want = np.clip(0.085 + (d - 0.45) * 0.16, 0.03, 0.19)
        top = solve(m, n, np.where(m, np.minimum(want, 0.02 + np.sqrt(ins * 0.17)), 0), s, hold=0.3, edge=0.022)
        return nd.gaussian_filter(top, 0.7) * m, np.where(m, 0.022 * np.clip(1 - ins / 0.03, 0, 1) ** 2, 0)
    return flat('foot', (900, 3200, 180, 3950), *FOOT, 18, shape)


def tail():
    def shape(m, d, n, ins, x, z, s):
        root = np.clip(1 - z / 0.42, 0, 1)[:, None]; t = np.minimum(ins * 0.7, 0.011) + np.minimum(ins, 0.10) * root ** 1.5 * 0.7
        arch = -0.22 * x[None] ** 2 + 0.05 * np.clip(z, 0, 2)[:, None] ** 2  # the outer quills hang lower, and the fan curves up
        return arch + t, arch - t
    return flat('parts', (120, 1572, 540, 2540), FAN[0][0], FAN[1], FAN[2], 14, shape)


def thorn():
    a, b, t, l = THORN; k = 24; d = np.pad(small(sheet('parts-depth')[t:l, a:b], k), 1); m = biggest(d > 0.13); s = k / (l - t)
    lo, hi = m.argmax(1), m.shape[1] - m[:, ::-1].argmax(1); u = (np.arange(m.shape[1])[None] + 0.5 - ((lo + hi) / 2)[:, None]) / np.maximum((hi - lo) / 2, 1)[:, None]
    h = np.sqrt(np.clip(1 - u ** 2, 0, 1)) * ((hi - lo) / 2)[:, None] * s * m; v, q = solid(m, h, -h, s); v = np.stack([v[:, 2], 1 - v[:, 0], v[:, 1] - (4950 - a) / (l - t)], 1)
    return halves(v, q, 0) + ({},)


# ------------------------------------------------------------------ colours
@functools.lru_cache(None)
def fine(name):
    """What the normal map adds to the large form, which the mesh has already: right, up."""
    n = sheet(name + '-normal')[..., :2]; m = (sheet(name + '-depth') > 0.13).astype(np.float32); blur = lambda a: nd.zoom(nd.gaussian_filter(small(a, 8), 5), [a.shape[0] / (a.shape[0] // 8), a.shape[1] / (a.shape[1] // 8)], order=1)
    w = np.maximum(blur(m), 0.05); return np.stack([(n[..., i] - blur(n[..., i] * m) / w) * m for i in (0, 1)], -1)


@functools.lru_cache(None)
def inward(name):
    """Every pixel outside a figure, or on its blurred rim, points to the nearest one safely inside."""
    m = nd.binary_erosion(sheet(name + '-depth') > 0.13, iterations=7)
    return nd.distance_transform_edt(~m, return_distances=False, return_indices=True).astype(np.int16)


def look(name, r, c, right, up):
    """Colour and fine slope (as a vector in space) at places on a sheet; right and up are its axes in space."""
    idx = inward(name); H, W = idx.shape[1:]; i, j = np.clip(np.round(r).astype(int), 0, H - 1), np.clip(np.round(c).astype(int), 0, W - 1); a, b = idx[0][i, j].astype(float), idx[1][i, j].astype(float)
    ok = (a == i) & (b == j); a, b = np.where(ok, np.clip(r, 0, H - 1), a), np.where(ok, np.clip(c, 0, W - 1), b); pick = lambda im: nd.map_coordinates(im, [a, b], order=1)
    f = fine(name); return np.stack([pick(sheet(name)[..., k]) for k in range(3)], 1), pick(f[..., 0])[:, None] * np.array(right, float) + pick(f[..., 1])[:, None] * np.array(up, float)


def fold(p, see, n):
    """Where on the side view to look for a wall it only sees edge on: as far inside the outline as the wall is from the middle."""
    ins = nd.distance_transform_edt(see['m']) - nd.distance_transform_edt(~see['m']); g = nd.gaussian_filter(ins, 3); dy, dx = np.gradient(g); s = see['s']
    at = [(see['y'][0] - p[:, 1]) / s, (p[:, 2] - see['z'][0]) / s]; pick = lambda a: nd.map_coordinates(a, at, order=1, mode='nearest'); i, dx, dy = pick(ins) * s, pick(dx), pick(dy); k = np.maximum(np.hypot(dx, dy), 0.3)
    t = np.clip((0.7 - np.abs(n[:, 0])) / 0.4, 0, 1); push = np.clip(np.minimum(np.abs(p[:, 0]) * 0.6, 0.07) + 0.008 - i, 0, 0.08) * t * PXM
    return SOLE - p[:, 1] * PXM + push * dy / k, MID + p[:, 2] * PXM + push * dx / k


def paint(kind, p, n, see):
    """Colour and fine slope of points p that face n on one part, from the views that see them."""
    R, U, F = (0, 0, 1), (0, 1, 0), (1, 0, 0)
    if kind in ('body', 'leg'):
        r, c = fold(p, see, n); out = [(1.0 * np.maximum(np.abs(n[:, 0]), 0.35), look(kind, r, c, R, U))]
        if kind == 'body':
            z0, z1 = 664, 4523; along = 212 + (p[:, 2] * PXM + MID - z0) / (z1 - z0) * (3886 - 212); up, lo, sc = TOPVIEW; torso = np.clip((1.45 - p[:, 2]) / 0.1, 0, 1)
            out.append((n[:, 1] * 0.95 * torso, look('top', up + p[:, 0] * sc, along, R, (-1, 0, 0))))   # from above: his right is down the picture
            out.append((-n[:, 1] * 0.95 * (p[:, 1] < 1.75), look('top', lo + p[:, 0] * sc, along, R, (-1, 0, 0))))
            c0, r0, sc = FRONT; out.append((n[:, 2] * 0.9 * (p[:, 1] > 1.0) * (p[:, 2] < 1.32) * (p[:, 2] > 0.4) * (np.abs(p[:, 0]) < 0.33), look('color', r0 + (SOLE / PXM - p[:, 1]) * sc, c0 + p[:, 0] * sc, F, U)))
        w = np.stack([np.maximum(a, 0) for a, _ in out], 1) ** 7; w /= w.sum(1, keepdims=True)
        return sum(w[:, k:k + 1] * o[1][0] for k, o in enumerate(out)), sum(w[:, k:k + 1] * o[1][1] for k, o in enumerate(out))
    if kind == 'foot':
        c0, r0, sc = FOOT; col, f = look('foot', r0 - p[:, 2] * sc, c0 + p[:, 0] * sc, F, R); return col * np.where(n[:, 1] < -0.3, 0.6, 1)[:, None], f
    if kind == 'tail':
        (a, b), r0, sc = FAN; up = look('parts', r0 - p[:, 2] * sc, a + p[:, 0] * sc, F, R); lo = look('parts', r0 - p[:, 2] * sc, b + p[:, 0] * sc, F, R); k = (n[:, 1] > 0)[:, None]
        return np.where(k, up[0], lo[0]), np.where(k, up[1], lo[1])
    a, b, t, l = THORN; return look('parts', t + (1 - p[:, 1]) * (l - t), 4950 + p[:, 2] * (l - t), R, U)
