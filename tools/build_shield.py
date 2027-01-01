"""Builds the swordsman's shield from its drawings (art/shield) and exports glTF.

Run:  pip install numpy scipy Pillow && python3 tools/build_shield.py

Like the hero, it is measured from drawings: its outline, rivets, straps and boss are read off front.jpg and back.jpg (drawn
over one template, so both share every outline), and the same drawings are projected back on as its textures. What a flat
drawing can't show, how far it bends round the arm and how thick it is, was settled against the side and 3/4 views.

Model space, in metres: +X to the right seen from the front, +Y up, +Z out of the front. The origin is where the forearm
runs, along X: the elbow's strap at +GRIP, the fist's at -GRIP. Writes models/shield.glb, textures/shield-color, -normal and -metal.jpg.
"""
import json, os, struct
import numpy as np
from PIL import Image
from scipy import ndimage as nd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, CX = 896, 1152, 448
M = 0.72 / 936          # metres per pixel of the drawings: 72 cm tall
R = 0.66                # it bends round an upright axis this far behind it
ARM_Y, ARM = 476, 0.062  # the row the forearm runs along, and how far behind the boards
AW, AH, TILE = 2048, 1024, 880  # the atlas: front, back, then the two arm straps
Y0, Y1, X0, X1 = 90, 1062, 52, 844  # the part of a drawing that goes into its tile
load = lambda n: np.asarray(Image.open(os.path.join(ROOT, 'art', 'shield', n + '.jpg')).convert('RGB')).astype(float)
front, back = load('front'), load('back')


# ------------------------------------------------------------------ what the drawings say
def inside(a):
    bg = np.median(np.r_[a[:60].reshape(-1, 3), a[-60:].reshape(-1, 3)], 0)
    m = nd.binary_fill_holes(nd.binary_opening(np.abs(a - bg).max(2) > 28, iterations=3)); k, n = nd.label(m)
    return k == 1 + np.argmax(nd.sum(m, k, range(1, n + 1)))


def outline():
    """Half the width at each row and the top edge at each column: both drawings and both halves together, smoothed."""
    half, top = [], []
    for m in (inside(front), inside(back)):
        ys, xs = np.nonzero(m); lo = np.full(H, np.nan); hi = lo.copy(); t = np.full(W, np.nan)
        for y in range(H):
            r = np.flatnonzero(m[y])
            if len(r): lo[y], hi[y] = r[0], r[-1]
        for x in range(W):
            c = np.flatnonzero(m[:, x])
            if len(c): t[x] = c[0]
        half.append((hi - lo) / 2); top.append(t)
    y = np.arange(200, 1036); w = np.nanmean(half, 0)[200:1036]; side = np.polynomial.Chebyshev.fit(y, np.minimum(w, 379), 9)
    d = np.arange(0, 360); t = np.nanmean(top, 0); arch = np.polynomial.Polynomial.fit(d, (t[448 + d] + t[448 - d]) / 2, [0, 2, 4], domain=[-360, 360])
    return (lambda y: np.where(y < 250, side(250.0), side(np.clip(y, 250, 1036)))), arch


side, arch = outline()
corner = float(side(200.0)); TIP = 1046.0
right = [(CX + float(side(y)), y) for y in np.r_[np.linspace(arch(corner), 380, 7), np.linspace(400, 1000, 40)]]
right = np.array([p for p in right if p[0] > CX + 52] + [(CX, TIP)])
topx = np.linspace(-corner, corner, 29); edge = np.array([(CX + x, float(arch(abs(x)))) for x in topx[:-1]] + right.tolist() + [(2 * CX - x, y) for x, y in right[-2:0:-1]])


def inset(d):
    """The outline moved inward by d pixels, its corners kept sharp."""
    a, b = np.roll(edge, 1, 0), np.roll(edge, -1, 0); n = lambda v: np.stack([-v[:, 1], v[:, 0]], 1) / np.linalg.norm(v, axis=1)[:, None]
    p, q = n(edge - a), n(b - edge); m = p + q; return edge + m * (d / np.maximum((m * p).sum(1), 0.35))[:, None]


def rivets(a, where):
    """The bright round heads in a drawing: centre and radius."""
    lum = a.mean(2); hot = nd.binary_opening((lum > nd.gaussian_filter(lum, 22) + 26) & (np.ptp(a, 2) < 45) & where, iterations=2); k, n = nd.label(hot); out = []
    for i, s in enumerate(nd.find_objects(k)):
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start; area = (k[s] == i + 1).sum()
        if 7 <= h <= 30 and 7 <= w <= 30 and 0.55 < h / w < 1.8 and area > 0.5 * h * w: out.append((s[1].start + w / 2, s[0].start + h / 2))
    return out


# ------------------------------------------------------------------ the mesh
POS, UV, TRI = [], [], []


def bend(p, h):
    """A place on a drawing (pixels), h metres in front of the boards' middle, to model space."""
    p = np.asarray(p, float); a = np.arcsin((p[..., 0] - CX) * M / R)
    return np.stack([(R + h) * np.sin(a), (ARM_Y - p[..., 1]) * M, (R + h) * np.cos(a) - R + ARM], -1)


fuv = lambda p: np.stack([(np.asarray(p)[..., 0] - X0) / (X1 - X0) * TILE / AW, (np.asarray(p)[..., 1] - Y0) / (Y1 - Y0)], -1)
buv = lambda p: np.stack([((2 * CX - np.asarray(p)[..., 0]) - X0) / (X1 - X0) * TILE / AW + TILE / AW, (np.asarray(p)[..., 1] - Y0) / (Y1 - Y0)], -1)  # seen from behind


def add(grid, uv, flip=False, crease=40, closed=False):
    """A grid of points (rows, columns, 3) as triangles, its edges sharp where it turns by more than `crease` degrees."""
    r, c = grid.shape[:2]; I = np.arange(r * c).reshape(r, c); a, b, d, e = I[:-1, :-1].ravel(), I[:-1, 1:].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel()
    t = np.r_[np.stack([a, d, b], 1), np.stack([b, d, e], 1)]; t = t[:, ::-1] if flip else t; p = grid.reshape(-1, 3); POS.append((p, t, crease)); UV.append(uv.reshape(-1, 2))


def slab(x0, x1, y0, y1, h0, h1, uv, n=14, m=2, curve=None, flip=False):
    """A flat bar lying on the boards (pixels), its sides going down from height h1 to h0."""
    xs, ys = np.linspace(x0, x1, n if x1 - x0 > y1 - y0 else m), np.linspace(y0, y1, m if x1 - x0 > y1 - y0 else n)
    xs, ys = np.r_[xs[0], xs, xs[-1]], np.r_[ys[0], ys, ys[-1]]; X, Y = np.meshgrid(xs, ys); h = np.full(X.shape, h1); h[[0, -1]] = h0; h[:, [0, -1]] = h0
    p = np.stack([X, Y], -1); add(bend(p, h), uv(p), flip)


def boards(h, uv, flip):
    v = np.linspace(0, 1, 30); ring = 22; rows = []; lo, hi = arch(corner) + ring, TIP - 34
    for t in v:
        y = lo + (hi - lo) * t; u = np.linspace(-1, 1, 25); w = max(float(side(y)) - ring, 0) if t < 0.93 else max(float(side(y)) - ring * 1.5, 0); x = CX + u * w
        rows.append(np.stack([x, y + (np.array([float(arch(abs(k))) for k in (x - CX)]) - arch(corner)) * (1 - t) ** 2], 1))
    p = np.array(rows); add(bend(p, np.full(p.shape[:2], h)), uv(p), flip)


def band(profile, uv, flip=False):
    """The iron rim: a cross-section (inset in pixels, height, inset its picture is taken from) carried round the outline."""
    ps = [np.r_[q, q[:1]] for q in (inset(d) for d, _, _ in profile)]; us = [np.r_[q, q[:1]] for q in (inset(k) for _, _, k in profile)]
    add(np.array([bend(p, h) for p, (_, h, _) in zip(ps, profile)]), np.array([uv(p) for p in us]), flip)


def turned(c, profile, uv, sgn, n=28, rot=0.0):
    """Something round, from its rim to its middle: (radius in pixels, height)."""
    a = np.linspace(0, 2 * np.pi, n + 1) + rot; g = np.array([np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1) for r, _ in profile])
    add(np.array([bend(q, h) for q, (_, h) in zip(g, profile)]), uv(g), sgn > 0)


F, B = 0.005, -0.006  # the boards' two faces
boards(F, fuv, False); boards(B, buv, True)
band([(0, -0.002, 15), (0, 0.0085, 12), (4, 0.0115, 9), (42, 0.0105, 42), (47, 0.0075, 47), (48, 0.003, 48)], fuv, True)
band([(0, -0.002, 15), (0, -0.0095, 12), (4, -0.012, 9), (36, -0.011, 36), (40, -0.0085, 40), (41, -0.004, 41)], buv)
slab(427, 473, 150, 985, 0.003, 0.0098, fuv, 22); slab(112, 786, 395, 441, 0.003, 0.0098, fuv, 22)  # the iron cross
slab(420, 476, 109, 161, 0.008, 0.0145, fuv, 2)
BOSS = (450, 421)
turned(BOSS, [(113, 0.004), (113, 0.0145), (109, 0.0175), (88, 0.0185), (84, 0.0165), (46, 0.0175), (42, 0.021), (38, 0.030), (31, 0.040), (21, 0.047), (10, 0.0505), (0.01, 0.0515)], fuv, 1, 36)
slab(2 * CX - 812, 2 * CX - 80, 334, 376, -0.004, -0.0095, buv, 22, flip=True); slab(2 * CX - 727, 2 * CX - 168, 622, 664, -0.004, -0.0095, buv, 18, flip=True)
yy, xx = np.mgrid[0:H, 0:W]; near = inside(front) & ~nd.binary_erosion(inside(front), iterations=44); nearb = inside(back) & ~nd.binary_erosion(inside(back), iterations=44)
FR, BR = rivets(front, near), rivets(back, nearb); BB = [(x, y) for x, y in rivets(back, (np.abs(yy - 355) < 22) | (np.abs(yy - 642) < 22)) if (x, y) not in BR and 110 < x < 790]
print('rivets: %d in front, %d + %d behind' % (len(FR), len(BR), len(BB)))
dome = lambda h, s, k: [(k, h), (k * 0.93, h + s * 0.0022), (k * 0.66, h + s * 0.0044), (k * 0.3, h + s * 0.0056), (0.01, h + s * 0.0059)]
for c in FR: turned(c, dome(0.0098, 1, 12.5), fuv, 1, 10)
for x, y in BR: turned((2 * CX - x, y), dome(-0.0105, -1, 10), buv, -1, 8)
for x, y in BB: turned((2 * CX - x, y), dome(-0.0092, -1, 9), buv, -1, 8)

# the two straps the arm goes through: nailed at both ends, standing off the boards between them
STRAPS = [(1171 - 896, 1237 - 896, 243, 709), (1460 - 896, 1527 - 896, 243, 709)]; GRIP = (STRAPS[1][0] - STRAPS[0][0]) / 2 * M
strip = lambda i, u, v: np.stack([(2 * TILE + 8 + i * 140 + u * 132) / AW, (20 + v * 984) / AH], -1)
for i, (x0, x1, y0, y1) in enumerate(STRAPS):
    t = np.linspace(0, 1, 26); off = -0.0105 - 0.098 * np.clip(np.sin(np.pi * np.clip((t - 0.1) / 0.8, 0, 1)), 0, 1) ** 0.75; a, b = 2 * CX - x0, 2 * CX - x1  # its left edge behind is right in front
    c = np.array([a, a, b, b, a]); pull = np.clip((t - 0.1) / 0.8, 0, 1); ys = 476 + (np.array([y0 + (y1 - y0) * k for k in t]) - 476) * (1 - 0.18 * np.sin(np.pi * pull))
    g, uv = [], []
    for k, h, y in zip(t, off, ys):
        g.append(bend(np.stack([c, np.full(5, y)], 1), np.array([h, h - 0.0042, h - 0.0042, h, h]))); uv.append(strip(i, np.array([0.03, 0, 1, 0.97, 0.03]), np.full(5, k)))
    add(np.array(g), np.array(uv))

# normals: corners share one where the surface bends little, and keep their own across an edge
P, N, T, IDX = [], [], [], []; base = 0
for (p, t, crease), uv in zip(POS, UV):
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); ar = np.linalg.norm(fn, axis=1); ok = ar > 1e-10; t, fn, ar = t[ok], fn[ok], ar[ok]; un = fn / ar[:, None]
    _, key = np.unique(np.round(p * 2e5).astype(np.int64), axis=0, return_inverse=True); key = key.ravel(); at = {}
    for f, tri in enumerate(t):
        for c in tri: at.setdefault(key[c], []).append(f)
    seen = {}; idx = np.empty(t.shape, int)
    for f, tri in enumerate(t):
        for j, c in enumerate(tri):
            fs = at[key[c]]; n = sum(fn[g] for g in fs if un[g] @ un[f] > np.cos(np.radians(crease))); n = n / np.linalg.norm(n); k = (c, *np.round(n, 3))
            if k not in seen: seen[k] = base; base += 1; P.append(p[c]); N.append(n); T.append(uv[c])
            idx[f, j] = seen[k]
    IDX.append(idx)
P, N, T, IDX = np.array(P, '<f4'), np.array(N, '<f4'), np.array(T, '<f4'), np.concatenate(IDX).astype('<u2'); assert base < 65536


# ------------------------------------------------------------------ the textures
def fill(a, m):  # carry the shield's own colours out past its edge, so that no background bleeds in
    i = nd.distance_transform_edt(~nd.binary_erosion(m, iterations=8), return_distances=False, return_indices=True); return a[tuple(i)]


plain = back.copy()
for x0, x1, y0, y1 in STRAPS:  # the boards behind the straps, which the drawing hides: the planks next to them, carried over
    x0, x1, y0, y1 = x0 - 9, x1 + 9, y0 - 12, y1 + 12; w = x1 - x0; soft = nd.gaussian_filter(np.pad(np.ones((y1 - y0 - 12, w - 12)), 6), 3)[..., None]
    plain[y0:y1, x0:x1] = plain[y0:y1, x0:x1] * (1 - soft) + back[y0:y1, x0 + 107:x1 + 107] * soft
cut = lambda a: np.asarray(Image.fromarray(np.uint8(np.clip(a, 0, 255))).resize((TILE, AH), Image.LANCZOS, box=(X0, Y0, X1, Y1))).astype(float)
col = np.zeros((AH, AW, 3)); col[:, :TILE] = cut(fill(front, inside(front))); col[:, TILE:2 * TILE] = cut(fill(plain, inside(back))); col[:, 2 * TILE:] = (70, 38, 22)
for i, (x0, x1, y0, y1) in enumerate(STRAPS):
    s = Image.fromarray(np.uint8(back)).resize((140, 1024), Image.LANCZOS, box=(x0 + 2, y0 + 8, x1 - 2, y1 - 8)); col[:, 2 * TILE + 4 + i * 140:2 * TILE + 144 + i * 140] = np.asarray(s)
sat = np.ptp(nd.gaussian_filter(col, (1.2, 1.2, 0)), 2); lum = col.mean(2); iron = np.clip((34 - sat) / 14, 0, 1); iron[:, TILE:][lum[:, TILE:] < 26] = 0
iron = nd.gaussian_filter(nd.grey_opening(iron, 3), 0.8)
# the drawings' own light and shade would be lit twice: take the broad part of it out of the iron, and lift the dark metal
flat = lum / np.maximum(nd.gaussian_filter(lum, 40), 1); col = col * (1 + iron * 0.35)[..., None]
rough = np.where(iron > 0.5, 0.58 - 0.16 * np.clip(flat - 1, -1, 1), 0.82 - 0.1 * np.clip(flat - 1, -1, 1)); rough[:, 2 * TILE:] = 0.7
# fine relief: cracks, chips, gaps and nail holes are the dark marks; the broad shapes are in the mesh already
fine = np.clip(lum - nd.gaussian_filter(lum, 7), -34, 20); hgt = nd.gaussian_filter(fine, 1.0) * (0.05 - 0.034 * nd.gaussian_filter(iron, 2))  # the redrawn 3/4 view shows its iron much calmer than its wood
nx, ny = -nd.sobel(hgt, 1) / 4, nd.sobel(hgt, 0) / 4; nor = np.stack([nx, ny, np.ones_like(nx)], 2); nor /= np.linalg.norm(nor, axis=2, keepdims=True)
for n, a, q in (('color', col, 86), ('normal', nor * 127.5 + 127.5, 84), ('metal', np.stack([np.zeros_like(rough), rough * 255, iron * 255], 2), 82)):
    Image.fromarray(np.uint8(np.clip(a, 0, 255))).save(os.path.join(ROOT, 'textures', f'shield-{n}.jpg'), quality=q, subsampling=0 if n == 'normal' else 2)

# ------------------------------------------------------------------ glTF
blob = b''; views, acc = [], []
for a, kind, comp, tgt in ((P, 'VEC3', 5126, 34962), (N, 'VEC3', 5126, 34962), (T, 'VEC2', 5126, 34962), (IDX.ravel(), 'SCALAR', 5123, 34963)):
    d = a.tobytes(); views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(d), target=tgt)); acc.append(dict(bufferView=len(acc), componentType=comp, count=len(a), type=kind)); blob += d + b'\0' * (-len(d) % 4)
acc[0].update(min=P.min(0).tolist(), max=P.max(0).tolist())
j = json.dumps(dict(asset=dict(version='2.0', generator='build_shield.py'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(name='Shield', mesh=0, extras=dict(grip=round(float(GRIP), 4)))],
                    meshes=[dict(name='Shield', primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2), indices=3, material=0)])], materials=[dict(name='Shield')],
                    buffers=[dict(byteLength=len(blob))], bufferViews=views, accessors=acc)).encode(); j += b' ' * (-len(j) % 4)
out = os.path.join(ROOT, 'models', 'shield.glb')
open(out, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(blob)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
print('SHIELD: %d triangles, %d points, %d bytes, grip %.3f, size %s' % (len(IDX), len(P), os.path.getsize(out), GRIP, np.ptp(P, axis=0).round(3)))
