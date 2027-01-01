"""Builds the swordsman's shield, a small targe of battered steel, from its drawings (art/shield) and exports glTF.

Run:  pip install numpy scipy Pillow && python3 tools/build_shield.py

Like the hero, it is made from drawings: its rings, boss, rivets and straps lie where front.jpg and back.jpg show them (drawn
over one template, so both share every outline), and the same drawings are projected back on as its textures. What a flat
drawing can't show, how deep the plate is dished and how far the boss and straps stand out, was settled against the side and 3/4 views.

Model space, in metres: +X to the right seen from the front, +Y up, +Z out of the front. The origin is where the forearm
runs, along X: the elbow's strap at +GRIP, the fist's at -GRIP. Writes models/shield.glb, textures/shield-color, -normal and -metal.jpg.
"""
import json, os, struct
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, C, RAD = 1024, 512, 440   # the drawings' size, middle and the plate's radius, in pixels
M = 0.17 / RAD               # metres per pixel: 34 cm across
DISH, ARM = 0.026, 0.058     # how far the rim lies behind the middle, and the forearm behind that
AW, AH, TILE, PAD = 2048, 1024, 880, 26  # the atlas: front, back, then the two arm straps
load = lambda n: np.asarray(Image.open(os.path.join(ROOT, 'art', 'shield', n + '.jpg')).convert('RGB')).astype(float)
front, back = load('front'), load('back')
yy, xx = np.mgrid[0:W, 0:W]; rr = np.hypot(xx - C, yy - C)


def rivets(a, where):
    """The bright round heads in a drawing: where they are."""
    lum = a.mean(2); hot = nd.binary_opening((lum > nd.gaussian_filter(lum, 20) + 22) & (np.ptp(a, 2) < 50) & where, iterations=2); k, n = nd.label(hot); out = []
    for i, s in enumerate(nd.find_objects(k)):
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start; area = (k[s] == i + 1).sum()
        if 7 <= h <= 34 and 7 <= w <= 34 and 0.55 < h / w < 1.8 and area > 0.5 * h * w: out.append((s[1].start + w / 2, s[0].start + h / 2))
    return out


# ------------------------------------------------------------------ the mesh
POS, UV, TRI = [], [], []


def bend(p, h):
    """A place on a drawing (pixels), h metres in front of the plate, to model space: dished, and knocked about a little."""
    p = np.asarray(p, float); x, y = (p[..., 0] - C) / RAD, (C - p[..., 1]) / RAD; r = np.hypot(x, y); a = np.arctan2(y, x)
    dent = 0.0022 * r ** 2 * (np.sin(3 * a + 0.7) + 0.8 * np.sin(5 * a + 2.1) + 0.5 * np.sin(9 * a)) - 0.004 * np.exp(-((x - 0.42) ** 2 + (y - 0.5) ** 2) / 0.03) - 0.003 * np.exp(-((x + 0.55) ** 2 + (y + 0.3) ** 2) / 0.02)
    k = 1 + 0.004 * r ** 4 * (np.sin(4 * a + 1) + 0.7 * np.sin(7 * a + 2))
    return np.stack([x * k * RAD * M, y * k * RAD * M, ARM - DISH * r ** 2 + dent + h], -1)


uvs = lambda u, v, t: np.stack([(u - PAD) / (W - 2 * PAD) * TILE / AW + t * TILE / AW, (v - PAD) / (W - 2 * PAD)], -1)
fuv = lambda p: uvs(np.asarray(p)[..., 0], np.asarray(p)[..., 1], 0)
buv = lambda p: uvs(2 * C - np.asarray(p)[..., 0], np.asarray(p)[..., 1], 1)  # seen from behind


def add(grid, uv, flip=False, crease=40, closed=False):
    """A grid of points (rows, columns, 3) as triangles, its edges sharp where it turns by more than `crease` degrees."""
    r, c = grid.shape[:2]; I = np.arange(r * c).reshape(r, c); a, b, d, e = I[:-1, :-1].ravel(), I[:-1, 1:].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel()
    t = np.r_[np.stack([a, d, b], 1), np.stack([b, d, e], 1)]; t = t[:, ::-1] if flip else t; p = grid.reshape(-1, 3); POS.append((p, t, crease)); UV.append(uv.reshape(-1, 2))


def turned(c, profile, uv, sgn, n=28):
    """Something round, from its rim to its middle: (radius in pixels, height, and where its picture is taken from if elsewhere)."""
    a = np.linspace(0, 2 * np.pi, n + 1); ring = lambda r: np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)
    add(np.array([bend(ring(q[0]), q[1] * 0.85) for q in profile]), uv(np.array([ring(q[-1] if len(q) > 2 else q[0]) for q in profile])), sgn < 0, 42)


# the front in one piece, from the rolled rim in: rim, plate, raised ring, plate, the boss's plinth, its drum and its steel knob
turned((C, C), [(440, -0.0015, 435), (441, 0.0025, 436), (437, 0.0058, 436), (424, 0.0068), (411, 0.0055), (406, 0.0022), (370, 0), (335, 0), (303, 0), (301, 0.0045), (296, 0.0066), (285, 0.0066), (280, 0.0045), (278, 0),
                (240, 0.0008), (200, 0.0016), (160, 0.0024), (128, 0.003), (126, 0.0075), (121, 0.009), (90, 0.0095), (87, 0.0135), (83, 0.0185), (76, 0.0215), (60, 0.0235), (44, 0.0245), (40, 0.0275), (34, 0.0335), (24, 0.0385), (12, 0.0412), (0.01, 0.042)], fuv, 1, 96)
turned((C, C), [(440, -0.0015, 435), (439, -0.0045, 436), (432, -0.0062), (416, -0.0062), (408, -0.0042), (404, -0.002), (350, -0.002), (290, -0.002), (230, -0.002), (170, -0.002), (110, -0.002), (50, -0.002), (0.01, -0.002)], buv, -1, 96)
dome = lambda h, s, k: [(k, h - s * 0.001), (k * 0.93, h + s * 0.0020), (k * 0.66, h + s * 0.0040), (k * 0.3, h + s * 0.0050), (0.01, h + s * 0.0053)]
FR, BR = rivets(front, (rr < 436) & (rr > 60)), rivets(back, (rr < 436) & (rr > 404))
for x, y in FR:
    r = np.hypot(x - C, y - C); turned((x, y), dome(0.0062 if r > 400 else 0.0092 if r < 130 else 0.0012, 1, 8 if r < 130 else 13), fuv, 1, 10)
for x, y in BR: turned((2 * C - x, y), dome(-0.0058, -1, 11), buv, -1, 8)

# the two straps the arm goes through: riveted at both ends, standing off the plate between them
STRAPS = [(283, 362, 254, 772), (663, 742, 254, 772)]; GRIP = (STRAPS[1][0] - STRAPS[0][0]) / 2 * M
strip = lambda i, u, v: np.stack([(2 * TILE + 8 + i * 140 + u * 132) / AW, (20 + v * 984) / AH], -1)
for i, (x0, x1, y0, y1) in enumerate(STRAPS):
    t = np.linspace(0, 1, 30); pull = np.clip((t - 0.12) / 0.76, 0, 1); off = -0.0035 - 0.096 * np.sin(np.pi * pull) ** 0.75; a, b = 2 * C - x0, 2 * C - x1  # its left edge behind is right in front
    c = np.array([a, a, b, b, a]); g, uv = [], []
    for k, h, q in zip(t, off, pull):
        y = C + (y0 + (y1 - y0) * k - C) * (1 - 0.16 * np.sin(np.pi * q))
        g.append(bend(np.stack([c, np.full(5, y)], 1), np.array([h, h - 0.0038, h - 0.0038, h, h]))); uv.append(strip(i, np.array([0.03, 0, 1, 0.97, 0.03]), np.full(5, k)))
    add(np.array(g), np.array(uv))
    for y in (290, 734): turned(((a + b) / 2, y), dome(-0.0068, -1, 14), lambda p, i=i, y=y, m=(a + b) / 2: strip(i, 0.5 - (p[..., 0] - m) / (x1 - x0), (p[..., 1] - y0) / (y1 - y0)), -1, 10)
print('rivets: %d in front, %d behind' % (len(FR), len(BR)))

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
def fill(a):  # carry the plate's own colours out past its edge, so that no background bleeds in
    i = nd.distance_transform_edt(rr > 435, return_distances=False, return_indices=True); return a[tuple(i)]


plain = back.copy()
for x0, x1, y0, y1 in STRAPS:  # the plate behind the straps, which the drawing hides: what lies between them, carried over
    x0, x1, y0, y1 = x0 - 24, x1 + 24, y0 - 22, y1 + 22; w = x1 - x0; d = (w + 10) * (1 if x0 < C else -1); soft = nd.gaussian_filter(np.pad(np.ones((y1 - y0 - 16, w - 16)), 8), 4)[..., None]
    plain[y0:y1, x0:x1] = plain[y0:y1, x0:x1] * (1 - soft) + back[y0:y1, x0 + d:x1 + d] * soft
img = lambda a: Image.fromarray(np.uint8(np.clip(a, 0, 255)))
cut = lambda a: np.asarray(img(a).resize((TILE, AH), Image.LANCZOS, box=(PAD, PAD, W - PAD, W - PAD))).astype(float)
col = np.zeros((AH, AW, 3)); col[:, :TILE] = cut(fill(front)); col[:, TILE:2 * TILE] = cut(fill(plain)); col[:, 2 * TILE:] = (70, 38, 22)
for i, (x0, x1, y0, y1) in enumerate(STRAPS):
    s = np.asarray(img(back).resize((140, 1024), Image.LANCZOS, box=(x0 + 4, y0 + 6, x1 - 4, y1 - 6))).astype(float); g = s.mean(2, keepdims=True); steel = np.clip((40 - np.ptp(s, 2)) / 15, 0, 1)[..., None]
    col[:, 2 * TILE + 4 + i * 140:2 * TILE + 144 + i * 140] = s * steel + (1 - steel) * (g * 0.62 + (s - g) * 0.36)  # old dark leather, not rust
# rust is brown and dull, bare steel grey: that is what tells them apart
sat = np.ptp(nd.gaussian_filter(col, (1.5, 1.5, 0)), 2); lum = col.mean(2); iron = nd.gaussian_filter(np.clip((21 - sat) / 8, 0, 1), 0.8); iron[:, 2 * TILE:] = nd.gaussian_filter(np.clip((30 - sat[:, 2 * TILE:]) / 10, 0, 1) * (lum[:, 2 * TILE:] > 90), 0.8)
rng = np.random.default_rng(1); noise = lambda s: (lambda n: n / n.std())(nd.gaussian_filter(rng.normal(size=lum.shape), s))
flat = np.clip(lum / np.maximum(nd.gaussian_filter(lum, 30), 1) - 1, -1, 1)
# steel: what it reflects makes its look, so its own colour is light and even, and its polish is worn in patches, with hammer marks
# under it and scratches across it
col = lum[..., None] + (col - lum[..., None]) * np.where(np.arange(AW) < 2 * TILE, 1.7, 1)[None, :, None]; col[:, :2 * TILE] *= 1.3
steel = np.clip(178 + (lum - nd.gaussian_filter(lum, 40)) * 1.15, 40, 245)[..., None] * np.array([0.97, 0.985, 1.0]); col = col * (1 - iron[..., None]) + steel * iron[..., None]
scratch = Image.new('L', (AW, AH)); pen = ImageDraw.Draw(scratch)
for _ in range(420):
    x, y, a, l = rng.uniform(0, 2 * TILE), rng.uniform(0, AH), rng.normal(0.9, 0.7), rng.exponential(45) + 10; pen.line((x, y, x + l * np.cos(a), y + l * np.sin(a)), fill=int(rng.uniform(60, 220)), width=1)
scratch = nd.gaussian_filter(np.asarray(scratch).astype(float), 0.6) / 255
polish = np.clip(0.4 + 0.07 * noise(28) + 0.03 * noise(5) + 0.16 * scratch, 0.2, 0.62); rough = (0.9 * (1 - iron) + polish * iron) * (1 - 0.12 * flat)
# fine relief: pits, cuts and seams are the dark marks, and rust stands up in a crust; the broad shapes are in the mesh already
hgt = nd.gaussian_filter(np.clip(lum - nd.gaussian_filter(lum, 7), -34, 20), 0.9) * 0.026 + (noise(1.3) * 0.35 + noise(3.5) * 0.3) * (1 - iron) + iron * (noise(13) * 0.34 - scratch * 0.5); hgt[:, 2 * TILE:] *= 0.3
nx, ny = -nd.sobel(hgt, 1) / 4, nd.sobel(hgt, 0) / 4; nor = np.stack([nx, ny, np.ones_like(nx)], 2); nor /= np.linalg.norm(nor, axis=2, keepdims=True)
for n, a, q in (('color', col, 86), ('normal', nor * 127.5 + 127.5, 82), ('metal', np.stack([np.zeros_like(rough), rough * 255, iron * 255], 2), 80)):
    img(a).save(os.path.join(ROOT, 'textures', f'shield-{n}.jpg'), quality=q, subsampling=0 if n == 'normal' else 2)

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
