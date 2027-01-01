"""The ogre's shape: signed distances (rounded cones and ellipsoids melted together), meshed by marching cubes.

Units: he stands 2.2 tall here, feet on y = 0, facing +z, his left is +x; the game scales him up. He is modelled in the
pose he is painted in, arms held out. `body(p)` and `club(p)` give one distance per material, in the order of MATS; the
surface is the nearest of them, and that one names the material.
"""
import numpy as np
from scipy import ndimage as nd
from skimage import measure

MATS = ['skin', 'mouth', 'eye', 'bone', 'leather', 'fur', 'iron', 'cloth']
CLUB = ['wood', 'iron', 'leather']
V = lambda *a: np.array(a, np.float32)
_lat = np.random.default_rng(7).random((32, 32, 32)).astype(np.float32)


def noise(p, f):
    """smooth noise, -1..1, f features per unit"""
    return nd.map_coordinates(_lat, (p * f).T, order=1, mode='grid-wrap') * 2 - 1


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


smax = lambda a, b, k: -smin(-a, -b, k)


def ell(p, c, r):
    q = p - V(*c); r = V(*r)
    k0 = np.sqrt(((q / r) ** 2).sum(1)); k1 = np.sqrt(((q / r ** 2) ** 2).sum(1))
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def ball(p, c, r):
    return np.sqrt(((p - V(*c)) ** 2).sum(1)) - r


def cap(p, a, b, ra, rb=None):
    """a capsule from a to b whose radius runs from ra to rb"""
    a, b = V(*a), V(*b); rb = ra if rb is None else rb
    d = b - a; q = p - a; t = np.clip(q @ d / (d @ d), 0, 1)
    return np.sqrt(((q - t[:, None] * d) ** 2).sum(1)) - (ra + (rb - ra) * t)


def chain(p, pts, rs, k=0.0):
    d = None
    for i in range(len(pts) - 1):
        e = cap(p, pts[i], pts[i + 1], rs[i], rs[i + 1]); d = e if d is None else (smin(d, e, k) if k else np.minimum(d, e))
    return d


# ---- the joints, in this pose
SH, EL, WR = (0.56, 1.66, -0.02), (0.90, 1.30, -0.05), (1.20, 0.96, 0.05)
HIP, KN, AN = (0.27, 0.84, 0.0), (0.31, 0.47, 0.05), (0.33, 0.13, -0.02)
_d = V(*WR) - V(*EL); _d /= np.linalg.norm(_d)
_z = V(0, 0, 1) - _d * _d[2]; _z /= np.linalg.norm(_z)
_n = np.cross(_d, _z); _n *= -np.sign(_n[0])                  # towards his body
GRIP = V(*WR) + _d * 0.125 + _n * 0.02
JOINTS = {'Body': (0, 0.95, 0), 'Chest': (0, 1.32, -0.05), 'Belly': (0, 1.18, 0.05), 'Head': (0, 1.82, 0.10), 'Jaw': (0, 1.915, 0.24),
          'ShoulderL': SH, 'ElbowL': EL, 'HandL': WR, 'ShoulderR': (-SH[0], *SH[1:]), 'ElbowR': (-EL[0], *EL[1:]), 'HandR': (-WR[0], *WR[1:]),
          'HipL': HIP, 'KneeL': KN, 'AnkleL': AN, 'HipR': (-HIP[0], *HIP[1:]), 'KneeR': (-KN[0], *KN[1:]), 'AnkleR': (-AN[0], *AN[1:])}


def head(q):
    s = ell(q, (0, 2.00, 0.19), (0.165, 0.185, 0.19))                                   # a small skull
    s = smin(s, ell(q, (0, 1.875, 0.25), (0.215, 0.135, 0.20)), 0.08)                   # a great jaw
    s = smin(s, ell(q, (0.135, 1.915, 0.32), (0.075, 0.065, 0.085)), 0.04)              # cheeks
    s = smin(s, chain(q, [(0, 2.022, 0.395), (0.060, 2.026, 0.402), (0.120, 2.046, 0.355), (0.155, 2.02, 0.29)], [0.036, 0.041, 0.038, 0.026]), 0.022)  # the brow
    s = smin(s, cap(q, (0, 2.02, 0.385), (0, 1.955, 0.455), 0.03, 0.045), 0.02)         # a broad flat nose
    s = smin(s, ell(q, (0.045, 1.94, 0.435), (0.036, 0.029, 0.038)), 0.014)
    s = smax(s, -ell(q, (0.030, 1.920, 0.468), (0.015, 0.012, 0.018)), 0.012)
    s = smax(s, -ell(q, (0.076, 1.994, 0.405), (0.036, 0.023, 0.04)), 0.02)             # eye sockets
    s = smin(s, chain(q, [(0.035, 1.972, 0.395), (0.078, 1.962, 0.395), (0.115, 1.974, 0.36)], [0.013, 0.017, 0.012]), 0.016)  # bags under them
    s = smin(s, chain(q, [(0, 1.890, 0.447), (0.06, 1.888, 0.432), (0.125, 1.862, 0.365)], [0.022, 0.024, 0.016]), 0.018)   # lips
    s = smin(s, chain(q, [(0, 1.832, 0.458), (0.065, 1.836, 0.442), (0.13, 1.852, 0.365)], [0.030, 0.030, 0.016]), 0.018)
    s = smin(s, ell(q, (0, 1.775, 0.395), (0.10, 0.055, 0.065)), 0.04)                  # the chin
    s = smin(s, ell(q, (0, 1.735, 0.265), (0.205, 0.085, 0.185)), 0.045)                   # and two more
    s = smin(s, ell(q, (0, 1.675, 0.235), (0.205, 0.085, 0.175)), 0.07)
    slot = ell(q, (0, 1.861 , 0.39), (0.125, 0.0165, 0.12)); s = smax(s, -slot, 0.008)
    # nicked, drooping ears
    e = chain(q, [(0.155, 1.985, 0.19), (0.26, 2.035, 0.14), (0.375, 2.02, 0.075)], [0.070, 0.066, 0.008], 0.03)
    w = np.array([0.32, 0.30, -0.9]); w /= np.linalg.norm(w); off = (q - V(0.155, 1.985, 0.19)) @ w.astype(np.float32)
    e = smax(e, np.abs(off) - 0.016, 0.015); e = smax(e, -ell(q, (0.245, 2.022, 0.185), (0.065, 0.036, 0.03)), 0.015)
    e = smax(e, -ball(q, (0.290, 1.968, 0.12), 0.024), 0.01)
    return smin(s, e, 0.02), slot


def fist(q):
    at = lambda d, n, z: GRIP + _d * d + _n * n + _z * z
    s = ell(q, at(-0.045, -0.035, 0), (0.095, 0.095, 0.095)); s = smin(s, cap(q, WR, at(-0.02, -0.03, 0), 0.085, 0.085), 0.05)
    for i, z in enumerate((0.085, 0.029, -0.027, -0.080)):
        r = (0.032, 0.034, 0.032, 0.028)[i]
        f = chain(q, [at(-0.02, -0.075, z), at(0.058, -0.064, z), at(0.088, 0.008, z * 0.97), at(0.045, 0.068, z * 0.95), at(-0.012, 0.060, z * 0.93)], [r, r * 1.08, r, r * 0.95, r * 0.85], 0.01)
        s = smin(s, f, 0.012)
    t = chain(q, [at(-0.11, 0.0, 0.055), at(-0.065, 0.055, 0.105), at(-0.005, 0.098, 0.085), at(0.045, 0.108, 0.045)], [0.04, 0.038, 0.032, 0.026], 0.01)
    return smin(s, t, 0.015)


def body(p):
    q = p.copy(); q[:, 0] = np.abs(q[:, 0]); x, y, z = q.T; n1 = noise(p, 5.0); n2 = noise(p + 3.1, 14.0)
    # ---- the torso: one great belly under a fat chest and a humped back
    t = ell(q, (0, 1.50, -0.06), (0.50, 0.36, 0.33))
    t = smin(t, ell(q, (0, 1.66, -0.14), (0.44, 0.22, 0.24)), 0.12)
    t = smin(t, ell(q, (0, 0.98, -0.04), (0.47, 0.32, 0.37)), 0.14)
    t = smin(t, ell(q, (0.33, 1.13, -0.13), (0.24, 0.13, 0.24)), 0.05)                  # folds at the flanks
    t = smin(t, ell(q, (0.30, 1.35, -0.18), (0.25, 0.12, 0.20)), 0.05)
    gut = ell(q, (0, 1.14, 0.19), (0.565, 0.43, 0.50)); gut = smin(gut, ell(q, (0, 0.985, 0.30), (0.48, 0.30, 0.45)), 0.10)
    gut = smax(gut, -ell(q, (0, 1.075, 0.72), (0.034, 0.026, 0.07)), 0.03)
    t = smin(t, gut, 0.055)
    t = smin(t, ell(q, (0.215, 1.50, 0.20), (0.225, 0.135, 0.165)), 0.045)              # a sagging chest
    t = smin(t, cap(q, (0.0, 1.74, -0.10), (0.46, 1.72, -0.06), 0.17, 0.16), 0.10)      # neck and shoulders are one
    t = smin(t, cap(q, (0, 1.72, -0.02), (0, 1.88, 0.14), 0.20, 0.17), 0.08)
    # ---- arms: slabs of fat over muscle
    a = ell(q, (0.60, 1.645, -0.03), (0.21, 0.20, 0.20))
    a = smin(a, chain(q, [(0.60, 1.60, -0.03), (0.76, 1.45, -0.035), (0.89, 1.31, -0.045)], [0.175, 0.170, 0.135], 0.03), 0.08)
    a = smin(a, ell(q, (0.70, 1.42, -0.09), (0.15, 0.14, 0.12)), 0.05)                  # what hangs from the upper arm
    fa = chain(q, [(0.90, 1.30, -0.05), (0.985, 1.205, -0.02), (1.10, 1.075, 0.02), (1.20, 0.96, 0.05)], [0.13, 0.152, 0.13, 0.092], 0.03)
    a = smin(a, fa, 0.045); a = smin(a, ball(q, (0.905, 1.315, -0.15), 0.05), 0.05)
    a = smin(a, fist(q), 0.03)
    s = smin(t, a, 0.07)
    # ---- short thick legs, broad flat feet
    l = chain(q, [HIP, (0.30, 0.64, 0.03), KN, (0.32, 0.33, 0.0), (0.33, 0.14, -0.02)], [0.17, 0.165, 0.155, 0.165, 0.12], 0.04)
    l = smin(l, ell(q, (0.315, 0.475, 0.145), (0.10, 0.085, 0.07)), 0.05)
    f = ell(q, (0.345, 0.055, 0.10), (0.135, 0.085, 0.215)); f = smin(f, ell(q, (0.33, 0.07, -0.08), (0.10, 0.09, 0.10)), 0.05)
    for i, (tx, tz, r) in enumerate([(0.262, 0.300, 0.052), (0.338, 0.315, 0.042), (0.400, 0.290, 0.038), (0.450, 0.250, 0.034)]):
        f = smin(f, ell(q, (tx, r * 0.78, tz), (r * 0.9, r * 0.85, r * 1.25)), 0.014)
    l = smin(l, f, 0.05); l = np.maximum(l, 0.004 - y)
    legs = l; s = smin(s, l, 0.05)
    bare = s.copy(); hd, slot = head(q)
    s = smin(s, hd, 0.045)
    # warts and lumps, none on the face's fine parts
    calm = np.clip((ball(q, (0, 1.93, 0.36), 0.12)) / 0.1, 0, 1)
    s = s - 0.005 * n1 * calm - 0.0045 * np.clip(noise(p + 9.7, 17.0) - 0.45, 0, 1) * 2 * calm
    nails = np.minimum.reduce([ell(q, (tx, r * 1.05, tz + r * 0.85), (r * 0.62, r * 0.42, r * 0.62)) for tx, tz, r in [(0.262, 0.300, 0.052), (0.338, 0.315, 0.042), (0.400, 0.290, 0.038), (0.450, 0.250, 0.034)]])
    # ---- eyes, teeth, tusks (the left one is broken off)
    eye = ball(q, (0.076, 1.992, 0.372), 0.031)
    mouth = np.where(slot < 0.006, np.abs(slot) + 0.0005, 9)
    tk = chain(q, [(0.088, 1.835, 0.428), (0.100, 1.893, 0.458), (0.106, 1.945, 0.452), (0.101, 1.985, 0.436)], [0.021, 0.020, 0.014, 0.003], 0.01)
    tk = np.where(p[:, 0] > 0, np.maximum(tk, y - 1.925 + 0.5 * (x - 0.1)), tk)
    bone = np.minimum(tk, nails)
    for tx, r in [(0.018, 0.0125), (0.050, 0.011)]:
        bone = np.minimum(bone, ell(q, (tx, 1.850, 0.447 - tx * 0.18), (r, 0.018, 0.009)))
    # ---- belt, slung under the belly; a hide kilt; bracers; foot wraps; a strap to an iron shoulder plate
    hips = smin(ell(q, (0, 0.93, 0.0), (0.485, 0.36, 0.445)), ell(q, (0, 0.98, -0.04), (0.50, 0.32, 0.385)), 0.05)
    tilt = y - (0.895 - 0.36 * z); belt = smax(np.abs(hips - 0.012) - 0.020, np.abs(tilt) - 0.062, 0.02)
    th = np.arctan2(p[:, 0], p[:, 2]); drop = np.clip((0.895 - 0.36 * z) - y, 0, 1)
    wave = np.cos(th * 11 + 1.3 * np.sin(th * 3)) * 0.022 * np.clip(drop * 4, 0, 1)
    rk = np.sqrt((x / 1.10) ** 2 + (z / 0.94) ** 2); kilt = np.abs(rk - (0.452 + 0.26 * drop - 0.10 * drop ** 2 + wave + 0.008 * n2)) - 0.017
    hem = 0.44 + 0.050 * np.sin(th * 7 + 0.7) + 0.035 * np.sin(th * 17 + 2) + 0.03 * n1
    fur = smax(smax(kilt, hem - y, 0.02), tilt - 0.02, 0.02)
    roll = smax(hips - 0.050 - 0.014 * n2, np.abs(tilt - 0.070 - 0.01 * n1) - 0.040, 0.05)   # its fur turned over the belt at the top
    fur = smin(fur, roll, 0.02)
    ta = ((q - V(*EL)) @ _d) / np.linalg.norm(V(*WR) - V(*EL))
    brace = smax(np.abs(fa - 0.010) - 0.014, np.abs(ta - 0.60) - 0.27, 0.01)
    brace = np.minimum(brace, smax(np.abs(fa - 0.022) - 0.013, np.minimum(np.abs(ta - 0.38), np.abs(ta - 0.80)) - 0.045, 0.01))
    wy = (y - 0.20 + 0.25 * x) % 0.066 - 0.033
    wrap = smax(legs - 0.017 + 0.22 * np.maximum(np.abs(wy) - 0.022, 0), np.abs(y - 0.225) - 0.115, 0.015)
    dist = (p - V(0.40, 1.72, 0.0)) @ np.array([0.70, -0.715, 0], np.float32)
    chest = smin(t, bare + 0.0, 0.01)
    strap = smax(np.abs(chest - 0.008) - 0.014, np.abs(dist + 0.02) - 0.050, 0.01); strap = np.where((y < 0.72) | (y > 1.86), 9, strap)
    pl = ell(p, (0.60, 1.665, -0.03), (0.255, 0.235, 0.245)); cut = (p - V(0.60, 1.665, -0.03)) @ np.array([0.64, 0.77, 0], np.float32)
    plate = smax(np.abs(pl) - 0.014, -(cut - 0.045), 0.01)
    plate = np.minimum(plate, smax(np.abs(pl - 0.012) - 0.018, np.abs(cut - 0.065) - 0.022, 0.01))   # its rolled rim
    for c, tip in [((0.72, 1.85, -0.03), (0.80, 2.01, -0.03)), ((0.645, 1.845, 0.115), (0.70, 1.97, 0.19)), ((0.645, 1.845, -0.175), (0.70, 1.97, -0.25)), ((0.83, 1.735, 0.06), (0.95, 1.80, 0.09)), ((0.83, 1.735, -0.12), (0.95, 1.80, -0.15))]:
        plate = np.minimum(plate, smin(cap(p, c, tip, 0.036, 0.004), ball(p, c, 0.045), 0.01))
    leather = np.minimum.reduce([belt, brace, strap]); cloth = wrap
    r = np.maximum(np.abs(x) - 0.06, 0); by = np.maximum(np.abs(tilt) - 0.05, 0)
    buckle = smax(np.abs(np.sqrt(r * r + by * by) - 0.028) - 0.014, np.abs(hips - 0.035) - 0.016, 0.008); buckle = np.where(z > 0, buckle, 9)
    iron = np.minimum(plate, buckle)
    return np.stack([s, mouth, eye, bone, leather, fur, iron, cloth], 1).astype(np.float32)


def pale(p):
    """how far the skin goes over into the paler belly, 0..1"""
    d = ell(p, (0, 1.12, 0.45), (0.50, 0.44, 0.45)) + 0.03 * noise(p, 6.0)
    t = np.clip(0.5 - d / 0.16, 0, 1); return t * t * (3 - 2 * t)


CLUB_LEN = 1.52


def club(p):
    """A young tree torn out by the roots. The fist closes at the origin and it points along +z."""
    x, y, z = p.T; u = np.clip(z / CLUB_LEN, -0.3, 1); q = p.copy()
    q[:, 0] -= 0.035 * np.sin(u * 4.2); q[:, 1] -= 0.030 * np.sin(u * 3.1 + 0.4) - 0.012; r = np.hypot(q[:, 0], q[:, 1]); th = np.arctan2(q[:, 1], q[:, 0])
    rad = np.interp(z, [-0.30, -0.22, 0.0, 0.16, 0.45, 0.85, 1.20, 1.42, 1.54], [0.062, 0.060, 0.043, 0.046, 0.085, 0.150, 0.190, 0.185, 0.115])
    big = np.clip((z - 0.25) / 0.5, 0, 1)
    rad = rad * (1 + big * (0.05 * np.cos(th * 5 + z * 3) + 0.035 * np.cos(th * 9 - z * 5))) + 0.010 * big * noise(p * V(1, 1, 0.35), 11)
    w = smax((r - rad) * 0.85, np.maximum(z - 1.53 - 0.03 * noise(p, 9), -0.29 - z), 0.06)
    for c, tip, a, b in [((0.12, 0.05, 0.72), (0.23, 0.09, 0.80), 0.06, 0.042), ((-0.12, 0.09, 1.02), (-0.25, 0.16, 1.10), 0.07, 0.05), ((0.03, -0.14, 0.92), (0.05, -0.24, 0.98), 0.055, 0.04)]:
        w = smin(w, smax(cap(p, c, tip, a, b), (p - V(*tip)) @ (V(*tip) - V(*c)) / np.linalg.norm(V(*tip) - V(*c)) - 0.01, 0.01), 0.04)   # stumps of branches
    iron = np.full(len(p), 9, np.float32)
    for c, h in [(0.62, 0.028), (1.17, 0.036), (1.40, 0.030)]:
        iron = np.minimum(iron, smax(np.abs(r - rad - 0.004) - 0.014, np.abs(z - c) - h, 0.008))
    for i in range(14):
        zc = [0.80, 0.98, 1.285][i % 3]; an = i * 2.399; rr = float(np.interp(zc, [0.85, 1.20, 1.42], [0.150, 0.190, 0.185])); d = V(np.cos(an), np.sin(an), 0)
        c = d * rr + V(0.035 * np.sin(zc / CLUB_LEN * 4.2), 0.030 * np.sin(zc / CLUB_LEN * 3.1 + 0.4) - 0.012, zc)
        iron = np.minimum(iron, smin(cap(p, c - d * 0.03, c + d * 0.105, 0.026, 0.004), ell(p, c, (0.04, 0.04, 0.04)), 0.012))
    wy = (z + th * 0.05 / np.pi / 2) % 0.05 - 0.025
    wrap = smax(r - rad - 0.008 + 0.25 * np.maximum(np.abs(wy) - 0.017, 0), np.abs(z + 0.02) - 0.17, 0.01)
    return np.stack([w, iron, wrap], 1).astype(np.float32)


def mesh(fn, lo, hi, h):
    """Marching cubes, worked out finely only near the surface. → vertices, faces, material of each vertex"""
    lo = np.array(lo, np.float32); n = (np.ceil((np.array(hi) - lo) / h / 8) * 8).astype(int); H = h * 8
    g = np.stack(np.meshgrid(*[np.arange(k // 8) for k in n], indexing='ij'), -1).reshape(-1, 3)
    d = fn((lo + (g + 0.5) * H).astype(np.float32)).min(1); F = np.repeat(np.repeat(np.repeat(np.sign(d).reshape(n // 8) * H, 8, 0), 8, 1), 8, 2).astype(np.float32)
    near = g[np.abs(d) < H * 1.35]; o = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing='ij'), -1).reshape(-1, 3)
    for k in range(0, len(near), 1500):
        i = (near[k:k + 1500, None] * 8 + o[None]).reshape(-1, 3); F[i[:, 0], i[:, 1], i[:, 2]] = fn((lo + i * h).astype(np.float32)).min(1)
    v, f, _, _ = measure.marching_cubes(F, 0, spacing=(h,) * 3); v = (v + lo).astype(np.float32)
    f = f[:, ::-1] if np.einsum('ij,ij->', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) < 0 else f
    m = np.concatenate([fn(v[k:k + 400000]).argmin(1) for k in range(0, len(v), 400000)])
    return v, f.astype(np.int32), m


BOX = (-1.5, -0.03, -0.72), (1.5, 2.28, 0.86)
CLUB_BOX = (-0.42, -0.42, -0.36), (0.42, 0.42, 1.62)
