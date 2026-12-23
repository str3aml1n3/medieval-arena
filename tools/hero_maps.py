"""Turns the hero's Nano Banana sheets into his 3D shape and textures. Used by build_hero.py; needs numpy, scipy, Pillow.

art/hero/ holds one drawing of him (color.jpg: front, right side and back, all at one scale) and the same sheet as a
normal map, a depth map and a mask of what is metal. His body is measured from them:
1. the front and back depths are scaled to metres against the outline of the side view (calibrate);
2. a front and a back surface are solved for, whose slopes follow the normal map, which stay near the depth map, meet at
   his outline and are as thick, row by row, as the side view says (solve);
3. the space between the two, trimmed to the side view's outline, becomes a closed mesh (mesh);
4. colour, fine normals and metal are projected back on from whichever views see each point (project).

Space: metres, +Y up with the soles at 0, +Z the way he faces, +X his left. The picture is orthographic.
"""
import pathlib
import numpy as np
from PIL import Image
from scipy import ndimage as nd, sparse as sp
from scipy.sparse.linalg import cg

ART = pathlib.Path(__file__).resolve().parent.parent / 'art' / 'hero'
HEIGHT = 1.86
TOP, SOLE = 144, 2988                     # rows of the crown and the soles, the same in all three views
FRONT, BACK = 1054, 4384                  # his middle in the front and back views
SIDE = (2404, 3020)                       # the side view's columns
STEP = 4                                  # the shape is solved on every 4th pixel, 2.6 mm
PX = HEIGHT / (SOLE - TOP)                # metres per pixel
S = PX * STEP
HALF = 222                                # half the width of the solved grid
BAND = slice(TOP // STEP - 3, SOLE // STEP + 4)


def sheet(name, mode='RGB', small=True):
    im = Image.open(ART / f'{name}.jpg').convert(mode)
    return np.asarray(im.resize((im.width // STEP, im.height // STEP), Image.LANCZOS) if small else im, np.float32)


def calibrate():
    d = sheet('depth', 'L') / 255
    n = sheet('normal') / 127.5 - 1; n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    cut = lambda a, c: a[BAND, c // STEP - HALF:c // STEP + HALF + 1]
    g = {'mask_f': cut(d, FRONT) > 0.12, 'mask_b': (cut(d, BACK) > 0.12)[:, ::-1]}
    m = nd.binary_opening(g['mask_f'] & g['mask_b']); lab, k = nd.label(m); m = lab == np.argmax(nd.sum(m, lab, range(1, k + 1))) + 1
    print('front and back outlines overlap %.1f %%' % (100 * (g['mask_f'] & g['mask_b']).sum() / (g['mask_f'] | g['mask_b']).sum()))
    h, w = m.shape; x = (np.arange(w) - HALF) * S; y = (h - 4 - np.arange(h)) * S
    side = nd.binary_opening(d[BAND, SIDE[0] // STEP - 4:SIDE[1] // STEP + 5] > 0.12, iterations=2)
    zc = (np.arange(side.shape[1]) - side.shape[1] / 2) * S
    ends = np.array([(zc[r][0], zc[r][-1]) if r.any() else (0, 0) for r in side]); z0, z1 = (nd.median_filter(ends[:, k], 9) for k in (0, 1))
    core = m & (np.abs(x) < 0.19)
    out = []
    for c, target in ((FRONT, z1), (BACK, -z0)):
        a = cut(d, c)
        a = a[:, ::-1] if c == BACK else a
        t = np.array([np.percentile(a[i][core[i]], 97) if core[i].sum() > 5 else np.nan for i in range(h)]); ok = np.isfinite(t) & (z1 > z0)
        k = np.linalg.lstsq(np.stack([t[ok], np.ones(ok.sum())], 1), target[ok], rcond=None)[0]
        print('depth map: %.2f m from black to white, correlation with the side view %.2f' % (k[0], np.corrcoef(t[ok], target[ok])[0, 1]))
        out.append(k[0] * a + k[1])
    # normals in his own space: the back view is seen from behind, so its right is his -X and its near is -Z
    return dict(m=m, x=x, y=y, zc=zc, side=side, z0=z0, z1=z1, core=core, zf=out[0], zb=-out[1],
                nf=cut(n, FRONT), nb=cut(n, BACK)[:, ::-1] * np.array([-1, 1, -1], np.float32))


def solve(c):
    m = c['m']; ids = -np.ones(m.shape, int); ids[m] = np.arange(m.sum()); N = int(m.sum()); depth = [c['zf'], c['zb']]
    sol = np.concatenate([depth[0][m], depth[1][m]])
    for turn in range(3):
        I, J, W, B, r = [], [], [], [], 0

        def rows(cols, vals, rhs, wt):
            nonlocal r
            k = np.arange(r, r + len(rhs)); r += len(rhs); B.append(rhs * wt)
            for col, v in zip(cols, vals):
                I.append(k); J.append(col); W.append(v * wt)
        for off, z, n, sg in ((0, depth[0], c['nf'], 1), (N, depth[1], c['nb'], -1)):
            nz = np.where(n[..., 2] * sg > 0.22, n[..., 2], 0.22 * sg)
            for ax, g in ((1, np.clip(-n[..., 0] / nz, -4, 4) * S), (0, np.clip(n[..., 1] / nz, -4, 4) * S)):
                a = (slice(None), slice(0, -1)) if ax else (slice(0, -1), slice(None)); b = (slice(None), slice(1, None)) if ax else (slice(1, None), slice(None))
                k = m[a] & m[b]; e = (g[a] + g[b]) / 2; dz = z[b] - z[a]; jump = np.abs(dz - e) > 0.010  # one thing in front of another
                rows([ids[b][k] + off, ids[a][k] + off], [1., -1.], np.where(jump, dz, e)[k], np.where(jump, 0.03, 1.)[k])
            rows([np.arange(N) + off], [1.], z[m], np.full(N, 0.045))
        k = ids[m & ~nd.binary_erosion(m)]; rows([k, k + N], [1., -1.], np.full(len(k), 0.002), np.full(len(k), 1.5))  # they meet at the outline
        A = sp.csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(r, 2 * N)); K = (A.T @ A).tocsr()
        sol, _ = cg(K, A.T @ np.concatenate(B), x0=sol, rtol=1e-5, maxiter=700, M=sp.diags(1 / K.diagonal()))
        z = [np.full(m.shape, np.nan) for _ in (0, 1)]; z[0][m] = sol[:N]; z[1][m] = sol[N:]
        err = []
        for q, (zz, target, pc) in enumerate(((z[0], c['z1'], 97), (z[1], c['z0'], 3))):
            e = np.array([target[i] - np.percentile(zz[i][c['core'][i]], pc) if c['core'][i].sum() > 5 else 0 for i in range(len(target))]); err.append(np.median(np.abs(e)) * 1000)
            depth[q] = depth[q] + nd.gaussian_filter1d(nd.median_filter(e, 15), 5)[:, None] * np.clip((0.24 - np.abs(c['x'])) / 0.06, 0, 1)
        print('off the side view by %.1f mm in front, %.1f mm behind' % tuple(err))
    return z


def nets(f, lo, step):
    """The zero surface of a field on a grid, as quads (naive surface nets)."""
    n = f.shape; s = f < 0; corner = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    at = lambda g, c: g[c[0]:n[0] - 1 + c[0], c[1]:n[1] - 1 + c[1], c[2]:n[2] - 1 + c[2]]
    cnt = sum(at(s, c).astype(np.int8) for c in corner); cells = np.argwhere((cnt > 0) & (cnt < 8))
    ids = np.full([m - 1 for m in n], -1, np.int32); ids[tuple(cells.T)] = np.arange(len(cells))
    tot = np.zeros((len(cells), 3), np.float32); num = np.zeros(len(cells), np.float32)
    for c in corner:
        for d in range(3):
            if not c[d]:
                e = list(c); e[d] = 1; fa = f[tuple((cells + c).T)]; fb = f[tuple((cells + e).T)]; m = (fa < 0) != (fb < 0)
                q = np.tile(np.array(c, np.float32), (len(cells), 1)); q[:, d] = np.where(m, fa / np.where(m, fa - fb, 1), 0); tot += q * m[:, None]; num += m
    faces = []
    for d in range(3):
        U, W = np.eye(3, dtype=int)[(d + 1) % 3], np.eye(3, dtype=int)[(d + 2) % 3]
        a = [slice(1, -1)] * 3; a[d] = slice(0, n[d] - 1); b = list(a); b[d] = slice(1, n[d])
        o = np.ones(3, int); o[d] = 0; e = np.argwhere(s[tuple(a)] != s[tuple(b)]) + o; inside = s[tuple(e.T)]
        q = np.stack([ids[tuple((e - U - W).T)], ids[tuple((e - W).T)], ids[tuple(e.T)], ids[tuple((e - U).T)]], 1)
        q[~inside] = q[~inside][:, ::-1]; faces.append(q)
    return (cells + tot / num[:, None]) * step + np.array(lo), np.concatenate(faces)


def calm(v, q, turns=24):
    """Evens out the walls the drawings do not show straight on (sides, tops, steps), and leaves what faces them alone."""
    e = np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)]); n = len(v)
    A = sp.coo_matrix((np.ones(2 * len(e), np.float32), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    fn = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]]); vn = np.zeros((n, 3))
    for k in range(4):
        for a in range(3):
            vn[:, a] += np.bincount(q[:, k], fn[:, a], n)
    w = 1 - np.abs(vn[:, 2]) / np.maximum(np.linalg.norm(vn, axis=1), 1e-12); w = np.clip((w - 0.35) / 0.35, 0, 1)
    for _ in range(4):
        w = np.maximum(w, A @ w)
    w = (A @ (A @ w))[:, None]
    for _ in range(turns):  # out and back again, so that it does not shrink
        v = v + 0.55 * w * (A @ v - v); v = v - 0.57 * w * (A @ v - v)
    return v


def mesh(c, z):
    """-> verts, quads, and what each view sees: the depth of the first surface."""
    m = c['m']; zf, zb = z
    near = nd.distance_transform_edt(~m, return_distances=True, return_indices=True); out, idx = near[0] * S, near[1]
    mid = ((zf + zb) / 2)[tuple(idx)]; F = np.where(m, zf, mid - out * 1.5); B = np.where(m, zb, mid + out * 1.5)  # past the outline they cross over
    zs = np.arange(-0.25, 0.25, S, np.float32)
    steep = lambda a: np.sqrt(1 + np.minimum(sum(g ** 2 for g in np.gradient(a, S)), 9))
    f = np.maximum((zs - F[..., None]) / steep(F)[..., None], (B[..., None] - zs) / steep(B)[..., None]).astype(np.float32)
    sd = nd.distance_transform_edt(~nd.binary_dilation(c['side'], iterations=3)) - nd.distance_transform_edt(nd.binary_dilation(c['side'], iterations=3))
    j = np.interp(zs, c['zc'], np.arange(len(c['zc'])), left=0, right=len(c['zc']) - 1)
    f = np.maximum(f, (sd[:, np.round(j).astype(int)] * S)[:, None, :])
    ins = nd.gaussian_filter(nd.distance_transform_edt(m) - near[0], 1.2)  # how far inside his outline, evened out
    f = np.maximum(f, ((1.4 - ins) * S)[..., None])  # without the paper-thin rim where front and back run together
    f = f[::-1]  # rows run upward now
    f[:max(1, int(round(-c['y'][-1] / S)))] = np.maximum(f[:max(1, int(round(-c['y'][-1] / S)))], S)
    f = nd.gaussian_filter(np.clip(f, -4 * S, 4 * S), 0.8)  # clean walls where one thing stands in front of another
    solid = f < 0; x = c['x']; none = ~solid.any(1)
    right = np.where(none, np.nan, x[solid.argmax(1)]); left = np.where(none, np.nan, x[::-1][solid[:, ::-1].argmax(1)])
    v, q = nets(np.pad(f.transpose(1, 0, 2), 1, constant_values=S), (x[0] - S, c['y'][-1] - S, zs[0] - S), S)
    v = calm(v, q)
    return v, q, dict(ins=ins[::-1] * S, F=F[::-1], B=B[::-1], right=right, left=left, zs=zs, x=x, y0=c['y'][-1])


def views(p, n, see, link, body):
    """How much each view (front, back, his right, his left) has to say about each vertex: what faces it and is not hidden
    from it, evened out over the surface so that one view gives way to the next along a clean line."""
    A = sp.coo_matrix((np.ones(len(link) * 2), (np.r_[link[:, 0], link[:, 1]], np.r_[link[:, 1], link[:, 0]])), shape=(len(p),) * 2).tocsr()
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(6):
        n = 0.4 * n + 0.6 * (A @ n)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); at = lambda o, a, m: np.clip(np.round((a - o) / S).astype(int), 0, m - 1)
    iy, iz = at(see['y0'], p[:, 1], len(see['F'])), at(see['zs'][0], p[:, 2], len(see['zs']))
    # the arm hangs before his flank in the side view, so there the flank is taken from the front and back
    clear = ~(body & (np.abs(p[:, 0]) < 0.235) & (p[:, 1] > 0.90) & (p[:, 1] < 1.50))
    # behind the elbow and forearm nothing is hidden, but the inside of an arm or leg is
    side = lambda k, sg: (np.nan_to_num(np.abs(p[:, 0] - see[k][iy, iz]), nan=1) < 0.03) & clear & (p[:, 0] * sg > 0)
    w = np.stack([np.clip(n[:, 2], 0.03, 1), np.clip(-n[:, 2], 0.03, 1), 0.85 * np.clip(-n[:, 0], 0, 1) * side('right', -1), 0.85 * np.clip(n[:, 0], 0, 1) * side('left', 1)], 1)
    for _ in range(10):
        w = 0.4 * w + 0.6 * (A @ w)
    return w


def project(p, n, w, see):
    """Colour (0..1, sRGB), normal (his space) and metal at points p that face n, blended from the views by w (see views)."""
    col, nor, met = sheet('color', small=False) / 255, sheet('normal', small=False) / 127.5 - 1, sheet('metal', 'L', small=False) / 255
    row = SOLE - p[:, 1] / PX; gy, gx = (p[:, 1] - see['y0']) / S, (p[:, 0] - see['x'][0]) / S
    zcol = SIDE[0] - 4 * STEP + (SIDE[1] // STEP + 9 - SIDE[0] // STEP) / 2 * STEP + p[:, 2] / PX
    grid = lambda a: nd.map_coordinates(a, [gy, gx], order=1, mode='nearest')
    # Walls that front and back only see edge on would be drawn out into streaks. There the drawing is folded round the
    # outline instead: a point as deep behind the front as 3 cm shows what the drawing has 3 cm inside the outline.
    dy, dx = np.gradient(nd.gaussian_filter(see['ins'], 3), S); ins, dx, dy = grid(see['ins']), grid(dx), grid(dy); k = np.maximum(np.hypot(dx, dy), 0.3); dx, dy = dx / k, dy / k
    mid = grid(nd.gaussian_filter(np.nan_to_num((see['F'] + see['B']) / 2), 2)); t = np.clip((0.75 - np.abs(n[:, 2])) / 0.45, 0, 1); t = t * t * (3 - 2 * t) * np.clip((0.06 - ins) / 0.03, 0, 1)
    push = np.clip(0.007 + np.minimum(np.abs(p[:, 2] - mid), 0.06) - ins, 0, 0.06) * t + np.clip(0.007 - ins, 0, 0.02) * (1 - t); px, py = push * dx / PX, push * dy / PX
    look = [(row - py, FRONT + p[:, 0] / PX + px, lambda q: q), (row - py, BACK - p[:, 0] / PX - px, lambda q: q * [-1, 1, -1]),
            (row, zcol, lambda q: np.stack([-q[:, 2], q[:, 1], q[:, 0]], 1)), (row, zcol, lambda q: np.stack([q[:, 2], q[:, 1], q[:, 0]], 1))]  # his left is the right, mirrored
    C, N, M = np.zeros((len(p), 3)), np.zeros((len(p), 3)), np.zeros(len(p)); w = np.maximum(w, 0) ** 6 + 1e-12; w[:, 2:] -= 1e-12; w /= w.sum(1, keepdims=True)
    for k, (r, c, turn) in enumerate(look):
        at = [np.clip(r, 0, col.shape[0] - 1), np.clip(c, 0, col.shape[1] - 1)]; pick = lambda a: nd.map_coordinates(a, at, order=1); u = w[:, k]
        q = turn(np.stack([pick(nor[..., i]) for i in range(3)], 1))
        if k < 2:  # folded, or seen edge on, the drawn slope says nothing about this wall: keep the mesh's own
            q = q * (1 - t[:, None]) + n * t[:, None]
        C += u[:, None] * np.stack([pick(col[..., i]) for i in range(3)], 1); N += u[:, None] * q; M += u * pick(met)
    return C, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9), M
