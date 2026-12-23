"""The hero's own body where it shows: head, face, hair, beard and hands. Used by build_hero.py; needs only numpy.

The flesh is sculpted as a distance field: every bone, muscle and fold is a simple shape, and they are blended into each
other the way clay is, or cut out (eye sockets, nostrils, the line of the mouth). The surface is then taken off the field
as one closed mesh. Hair and beard are locks that grow out of that surface and lie along it.

Head space: metres, +Y up, +Z the way he faces, origin at the Head joint; chin at y = -0.045, crown at y = 0.2.
Hand space: the Hand joint; the sword's grip runs along Z, 14 mm under it (FIST; setSwordInHand in game.js matches). Left hand; the right one is its mirror image.
"""
import numpy as np

A = lambda *v: np.array(v, np.float32)


# ------------------------------------------------------------------ distance-field clay
def ell(p, c, r, rot=None):
    q = p - A(*c)
    if rot is not None:
        q = q @ rot  # world to local
    r = A(*r); k0 = np.linalg.norm(q / r, axis=-1); k1 = np.linalg.norm(q / (r * r), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def cap(p, a, b, ra, rb=None):
    """Capsule from a to b, its radius going from ra to rb."""
    a, b = A(*a), A(*b); d = b - a
    t = np.clip(((p - a) @ d) / max(float(d @ d), 1e-12), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * d, axis=-1) - (ra + ((ra if rb is None else rb) - ra) * t)


def join(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def cut(a, b, k):
    return -join(-a, b, k)


def turn(axis, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array({'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]], 'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], np.float32)


def surface(field, lo, hi, step):
    """The field's zero surface as a quad mesh (naive surface nets)."""
    ax = [np.arange(l, h, step, np.float32) for l, h in zip(lo, hi)]
    n = [len(a) for a in ax]; f = np.empty(n, np.float32)
    for i in range(0, n[0], 16):  # in slabs, to keep the memory small
        f[i:i + 16] = field(np.stack(np.meshgrid(ax[0][i:i + 16], ax[1], ax[2], indexing='ij'), -1))
    s = f < 0
    corner = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    at = lambda g, c: g[c[0]:n[0] - 1 + c[0], c[1]:n[1] - 1 + c[1], c[2]:n[2] - 1 + c[2]]
    cnt = sum(at(s, c).astype(np.int8) for c in corner)
    cells = np.argwhere((cnt > 0) & (cnt < 8))
    ids = np.full([m - 1 for m in n], -1, np.int32); ids[tuple(cells.T)] = np.arange(len(cells))
    tot = np.zeros((len(cells), 3), np.float32); num = np.zeros(len(cells), np.float32)
    for c in corner:
        for d in range(3):
            if c[d]:
                continue
            e = list(c); e[d] = 1
            fa = f[tuple((cells + c).T)]; fb = f[tuple((cells + e).T)]; m = (fa < 0) != (fb < 0)
            t = np.where(m, fa / np.where(m, fa - fb, 1), 0); q = np.tile(np.array(c, np.float32), (len(cells), 1)); q[:, d] = t
            tot += q * m[:, None]; num += m
    verts = (cells + tot / num[:, None]) * step + A(*lo)
    faces = []
    for d in range(3):  # one quad round every grid edge that crosses the surface
        u, v = (d + 1) % 3, (d + 2) % 3
        a = [slice(1, -1)] * 3; a[d] = slice(0, n[d] - 1); b = list(a); b[d] = slice(1, n[d])
        s0, s1 = s[tuple(a)], s[tuple(b)]; e = np.argwhere(s0 != s1)
        o = np.ones(3, int); o[d] = 0; e = e + o; inside = s[tuple(e.T)]
        U = np.eye(3, dtype=int)[u]; W = np.eye(3, dtype=int)[v]
        q = np.stack([ids[tuple((e - U - W).T)], ids[tuple((e - W).T)], ids[tuple(e.T)], ids[tuple((e - U).T)]], 1)
        q[~inside] = q[~inside][:, ::-1]; faces.append(q)
    return verts, np.concatenate(faces)


def slope(field, p, e=5e-4):
    g = np.stack([field(p + A(*(e * np.eye(3)[k]))) - field(p - A(*(e * np.eye(3)[k]))) for k in range(3)], -1)
    return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)


# ------------------------------------------------------------------ the head: a weathered man near forty
EYE = (0.0315, 0.0775, 0.0665); EYE_R = 0.0122


def side(p):
    q = p.copy(); q[..., 0] = np.abs(q[..., 0]); return q


def head_field(p):
    m = side(p)  # both halves alike; what differs between them is added from p at the end
    d = ell(p, (0, 0.118, -0.018), (0.0755, 0.080, 0.096))                                       # cranium
    d = join(d, ell(p, (0, 0.118, 0.026), (0.062, 0.050, 0.054)), 0.020)                         # forehead
    d = join(d, ell(p, (0, 0.045, 0.026), (0.058, 0.072, 0.053)), 0.020)                         # the mass of the face
    d = join(d, cap(m, (0.0545, 0.012, -0.004), (0.017, -0.029, 0.062), 0.0150, 0.0135), 0.018)  # jaw, squared at the corner
    d = join(d, cap(m, (0.0565, 0.055, -0.006), (0.0545, 0.012, -0.004), 0.013, 0.015), 0.016)
    d = join(d, ell(m, (0.007, -0.030, 0.0715), (0.0150, 0.0125, 0.0125)), 0.012)                # chin
    d = join(d, ell(p, (0, 0.010, 0.058), (0.030, 0.026, 0.026)), 0.016)                         # the teeth behind the lips
    d = join(d, cap(m, (0.038, 0.0530, 0.0610), (0.0590, 0.0610, 0.030), 0.0125, 0.0090), 0.022)   # cheekbone
    d = join(d, cap(m, (0.010, 0.0945, 0.0795), (0.0455, 0.1015, 0.0610), 0.0092, 0.0078), 0.012)  # brow ridge
    d = cut(d, ell(m, (0.086, 0.105, 0.028), (0.014, 0.034, 0.034)), 0.020)                      # temples
    d = cut(d, ell(m, (0.062, 0.020, 0.066), (0.012, 0.022, 0.020)), 0.026)                      # hollow under the cheekbone
    # neck
    n = cap(p, (0, 0.02, -0.032), (0, -0.13, -0.034), 0.052, 0.060)
    n = join(n, cap(m, (0.054, 0.018, -0.030), (0.016, -0.125, 0.026), 0.0105, 0.012), 0.012)
    n = join(n, ell(p, (0, -0.066, 0.024), (0.010, 0.016, 0.012)), 0.012)                        # larynx
    d = join(d, n, 0.016)
    # eye sockets, then lids: a thin shell over each eyeball, slit open
    d = cut(d, ell(m, (0.0335, 0.0785, 0.0875), (0.0205, 0.0125, 0.0165)), 0.012)
    d = join(d, ell(m, EYE, (EYE_R + 0.0021,) * 3), 0.0045)
    d = join(d, cap(m, (0.0185, 0.0865, 0.0785), (0.0475, 0.0890, 0.0640), 0.0036, 0.0044), 0.006)  # heavy fold above
    d = join(d, cap(m, (0.0220, 0.0645, 0.0775), (0.0420, 0.0645, 0.0695), 0.0022, 0.0020), 0.007)  # bag below
    slit = ell(m, (0.0318, 0.0772, 0.0800), (0.0138, 0.0037, 0.0150), turn('z', 0.06))
    d = cut(d, slit, 0.0012)
    d = np.maximum(d, -ell(m, EYE, (EYE_R - 0.0002,) * 3))
    # nose, broken once
    b = p.copy(); b[..., 0] -= 0.0022 * np.exp(-((p[..., 1] - 0.066) / 0.012) ** 2)
    d = join(d, cap(b, (0, 0.096, 0.0790), (0, 0.068, 0.0905), 0.0074, 0.0088), 0.0095)
    d = join(d, cap(b, (0, 0.068, 0.0905), (0, 0.0440, 0.0980), 0.0088, 0.0105), 0.007)
    d = join(d, ell(p, (0, 0.0410, 0.1000), (0.0112, 0.0095, 0.0105)), 0.005)
    d = join(d, ell(m, (0.0118, 0.0375, 0.0900), (0.0070, 0.0070, 0.0095)), 0.0045)              # wings
    d = cut(d, ell(m, (0.0062, 0.0300, 0.0950), (0.0034, 0.0045, 0.0060), turn('x', -0.35)), 0.003)
    d = cut(d, cap(m, (0.0165, 0.0385, 0.0900), (0.0310, 0.0100, 0.0800), 0.0022, 0.0030), 0.011)  # fold from nose to mouth
    d = cut(d, cap(p, (0, 0.0275, 0.0920), (0, 0.0190, 0.0920), 0.0013, 0.0018), 0.005)           # philtrum
    # lips
    d = join(d, cap(m, (0.0040, 0.0138, 0.0828), (0.0205, 0.0098, 0.0755), 0.0036, 0.0020), 0.0050)
    d = join(d, cap(m, (0.0010, 0.0050, 0.0825), (0.0175, 0.0064, 0.0758), 0.0046, 0.0022), 0.0050)
    d = cut(d, cap(m, (0, 0.0098, 0.0895), (0.0230, 0.0083, 0.0795), 0.0010, 0.0008), 0.0028)
    d = cut(d, ell(p, (0, -0.0095, 0.0935), (0.017, 0.0045, 0.0070)), 0.008)                      # dip above the chin
    # ears
    er = turn('y', -0.38) @ turn('x', -0.20); eq = (m - A(0.0765, 0.066, -0.014)) @ er
    ear = np.maximum(ell(eq, (0, 0, 0), (0.0085, 0.0325, 0.0200)), -(eq[..., 0] + 0.0050))
    ear = join(ear, ell(eq, (0, -0.024, 0.005), (0.0055, 0.0095, 0.0080)), 0.006)
    ear = cut(ear, ell(eq, (0.0095, 0.004, 0.001), (0.0078, 0.0235, 0.0125)), 0.0025)
    ear = join(ear, cap(eq, (0.002, -0.012, -0.004), (0.002, 0.016, -0.005), 0.0028), 0.003)
    ear = cut(ear, ell(eq, (0.004, -0.004, 0.006), (0.0070, 0.0085, 0.0060)), 0.002)
    d = join(d, ear, 0.004)
    # an old scar down the left cheek
    return cut(d, cap(p, (0.0420, 0.0600, 0.0850), (0.0555, 0.0220, 0.0640), 0.0009, 0.0006), 0.0032)


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def grain(p, s):
    """Cheap smooth noise, about -1 .. 1."""
    q = p * s
    return (np.sin(q[..., 0] * 1.7 + np.sin(q[..., 1] * 2.3) * 1.3) + np.sin(q[..., 1] * 1.9 + np.sin(q[..., 2] * 2.1 + 1) * 1.4) + np.sin(q[..., 2] * 2.2 + np.sin(q[..., 0] * 1.8 + 2) * 1.2)) / 3


def hair_mask(p):
    """1 where hair grows out of the scalp: a hairline that recedes a little at the temples and runs round the ears."""
    x, y, z = np.abs(p[..., 0]), p[..., 1], p[..., 2]
    line = np.where(z > 0.012, 0.140 - 0.008 * np.exp(-(x / 0.014) ** 2) + 0.010 * np.exp(-((x - 0.040) / 0.014) ** 2) - 0.9 * np.maximum(x - 0.053, 0) * 2.2, 0)
    line = np.where(z <= 0.012, np.where(z > -0.036, 0.098, 0.098 - (-0.036 - z) * 4.6), np.maximum(line, 0.070))
    line = np.maximum(line, -0.012)
    return ramp(y - line, -0.002, 0.005)


def beard_mask(p):
    x, y, z = np.abs(p[..., 0]), p[..., 1], p[..., 2]
    cheek = 0.012 + 0.040 * ramp(x, 0.030, 0.068)                    # its upper edge climbs to the sideburns
    m = ramp(cheek - y, -0.002, 0.007) * ramp(y, -0.054, -0.044) * ramp(z, -0.012, 0.004)
    tache = ramp(y, 0.0125, 0.0160) * ramp(0.0290 - y, 0, 0.003) * ramp(0.034 - x, 0, 0.006) * ramp(z, 0.06, 0.07)
    burn = ramp(z, -0.006, 0.000) * ramp(0.018 - z, 0, 0.006) * ramp(x, 0.058, 0.064) * ramp(y, 0.03, 0.04) * ramp(0.105 - y, 0, 0.01)
    lips = ramp(1 - np.hypot(x / 0.0215, (y - 0.0070) / 0.0075), -0.05, 0.10) * ramp(z, 0.06, 0.07)
    return np.maximum(np.maximum(m, tache), burn) * (1 - lips)


HAIR = A(0.034, 0.018, 0.010)


def head_colour(p):
    """Linear RGB of the skin."""
    m = side(p); x, y, z = m[..., 0], m[..., 1], m[..., 2]
    c = np.tile(A(0.40, 0.205, 0.128), (len(p), 1))
    def tint(w, col):
        nonlocal c
        c = c + (A(*col) - c) * np.clip(w, 0, 1)[:, None]
    blob = lambda c0, r: np.exp(-(((m - A(*c0)) / A(*r)) ** 2).sum(-1))
    c *= (1 + 0.05 * grain(p, 90) + 0.04 * grain(p, 260))[:, None]
    tint(0.45 * blob((0.043, 0.048, 0.07), (0.022, 0.016, 0.03)), (0.42, 0.155, 0.098))      # weathered cheeks
    tint(0.50 * blob((0, 0.041, 0.105), (0.016, 0.014, 0.016)), (0.43, 0.150, 0.098))       # nose
    tint(0.45 * blob((0.078, 0.066, -0.014), (0.012, 0.035, 0.03)), (0.41, 0.140, 0.09))    # ears
    tint(0.50 * blob((0.032, 0.071, 0.078), (0.018, 0.012, 0.014)), (0.30, 0.13, 0.095))   # tired round the eyes
    lip = ramp(1 - np.hypot(x / 0.0215, (y - 0.0088) / 0.0085), 0.0, 0.25) * ramp(z, 0.06, 0.07)
    tint(0.75 * lip, (0.25, 0.085, 0.062))
    slit = np.abs(ell(m, (0.0318, 0.0772, 0.0800), (0.0138, 0.0037, 0.0150), turn('z', 0.06)))
    tint(ramp(0.0016 - slit, 0, 0.0010) * ramp(z, 0.066, 0.070), (0.06, 0.025, 0.018))     # lashes and lid rims
    tint(ramp(0.0022 - cap(p, (0.0420, 0.0600, 0.0850), (0.0555, 0.0220, 0.0640), 0.0009), 0, 0.0022) * 0.8, (0.60, 0.36, 0.28))  # scar
    tint(ramp(0.0035 - ell(m, (0.0062, 0.0300, 0.0950), (0.0034, 0.0045, 0.0060)), 0, 0.004) * 0.8, (0.05, 0.015, 0.01))
    tint(0.80 * beard_mask(p), HAIR * 1.8)                                                 # stubble under the beard
    tint(0.97 * hair_mask(p), HAIR * 0.9)                                                  # scalp under the hair
    return c


def locks(roots, flow, length, width, lift, segs, rng, field=head_field):
    """Locks of hair: strips that start at the roots, follow flow(p) along the skin at the height lift(t), and taper off.
    Returns verts, quads, a shade per vertex and texture coordinates (repeats: across the lock, along it)."""
    n = len(roots); p = roots.copy(); rows = []
    ds = length / segs
    for i in range(segs + 1):
        t = i / segs; g = slope(field, p); d = field(p)
        q = p + g * (lift(t) - d)[:, None]
        f = flow(q, t); f -= g * (f * g).sum(-1, keepdims=True); f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-6)
        s = np.cross(f, g); w = width * (0.35 + 0.65 * min(1, t * 4)) * (1 - t ** 2.2) ** 0.8 + 0.0002
        rows.append(np.stack([q - s * w[:, None] - g * (w * 0.55)[:, None], q + g * 0.0003, q + s * w[:, None] - g * (w * 0.55)[:, None]], 1))
        p = q + f * ds[:, None]
    V = np.stack(rows, 1)  # lock, row, 3, xyz
    idx = np.arange(n * (segs + 1) * 3).reshape(n, segs + 1, 3); F, T = [], []
    u0 = rng.random(n); v0 = rng.random(n)
    for i in range(segs):
        for k in (0, 1):
            F.append(np.stack([idx[:, i, k], idx[:, i, k + 1], idx[:, i + 1, k + 1], idx[:, i + 1, k]], 1))
            U = lambda r, c: np.stack([u0 + (c - 1) * width * 11, v0 - r * ds * 6], 1)
            T.append(np.stack([U(i, k), U(i, k + 1), U(i + 1, k + 1), U(i + 1, k)], 1))
    shade = np.repeat((0.75 + 0.5 * rng.random(n))[:, None], (segs + 1) * 3, 1) * np.tile(np.linspace(0.75, 1.25, segs + 1)[None, :, None], (1, 1, 3)).reshape(1, -1)
    return V.reshape(-1, 3), np.concatenate(F), shade.reshape(-1), np.concatenate(T)


def pick(verts, weight, n, rng, gap):
    """n points of the surface, chosen by weight, no two closer than gap."""
    order = rng.permutation(len(verts))[:60000]; order = order[rng.random(len(order)) < weight[order]]
    out, grid = [], {}
    for i in order:
        key = tuple((verts[i] // gap).astype(int))
        if any(np.linalg.norm(verts[i] - q) < gap for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) for q in grid.get((key[0] + a, key[1] + b, key[2] + c), ())):
            continue
        grid.setdefault(key, []).append(verts[i]); out.append(verts[i])
        if len(out) == n:
            break
    return np.array(out, np.float32)


def head(step=0.0014):
    """-> skin (verts, quads, colours) and hair (list of (verts, quads, shade, uvs))"""
    rng = np.random.default_rng(11)
    v, f = surface(head_field, (-0.10, -0.10, -0.125), (0.10, 0.205, 0.127), step)
    skin = (v, f, head_colour(v)); hair = []
    # the hair: swept back off the forehead, falling behind the ears to the nape. Two layers, the upper one longer
    def flow(p, t):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        d = np.stack([np.sign(x) * (0.10 + 0.25 * ramp(z, 0.02, 0.08)) + 0.22 * grain(p, 55), -0.15 - 1.5 * ramp(-z, 0.0, 0.085) - 0.35 * ramp(np.abs(x), 0.04, 0.075), -1.0 + 0.55 * ramp(-z, 0.06, 0.10) + 0.18 * grain(p + 3, 48)], 1)
        return d.astype(np.float32)
    w = hair_mask(v)
    for n, gap, L, W, H in ((230, 0.0085, (0.050, 0.075), (0.0060, 0.0085), 0.0050), (190, 0.0100, (0.070, 0.105), (0.0060, 0.0095), 0.0105)):
        r = pick(v, w, n, rng, gap); L = rng.uniform(*L, len(r)).astype(np.float32); hh = H * rng.uniform(0.75, 1.25, len(r)).astype(np.float32)
        low = ramp(r[:, 1], -0.01, 0.07); L = L * (0.35 + 0.65 * low)  # short at the nape
        front = ramp(r[:, 2], 0.03, 0.075); hh = hh * (1 + 0.25 * front)
        hair.append(locks(r, flow, L, rng.uniform(*W, len(r)).astype(np.float32), lambda t, hh=hh: 0.0008 + hh * np.sin(np.pi * min(1, 0.12 + 0.62 * t)), 8, rng))
    # beard: short locks combed down and toward the chin
    def bflow(p, t):
        x = p[:, 0]; up = ramp(p[:, 1], 0.011, 0.016) * ramp(0.036 - np.abs(x), 0, 0.006) * ramp(p[:, 2], 0.06, 0.07)
        return np.stack([-0.25 * np.sign(x) * (1 - up) + 1.1 * np.sign(x) * up + 0.35 * grain(p, 120), -np.ones_like(x), 0.35 + 0.2 * grain(p + 5, 100)], 1).astype(np.float32)
    r = pick(v, beard_mask(v) ** 1.5, 700, rng, 0.0036); chin = ramp(-r[:, 1], 0.0, 0.035) * ramp(r[:, 2], 0.03, 0.06)
    tache = ramp(r[:, 1], 0.012, 0.015) * ramp(r[:, 2], 0.06, 0.07)
    hair.append(locks(r, bflow, (rng.uniform(0.011, 0.017, len(r)) * (1 + 0.8 * chin) * (1 - 0.25 * tache)).astype(np.float32), rng.uniform(0.0021, 0.0032, len(r)).astype(np.float32),
                      lambda t, k=(0.0022 + 0.0045 * chin).astype(np.float32): 0.0002 + k * min(1, t * 1.6 + 0.15), 3, rng))
    # moustache, combed out from the middle and just over the lip
    mm = side(v); w = ramp(mm[:, 1], 0.0165, 0.019) * ramp(0.0285 - mm[:, 1], 0, 0.002) * ramp(0.030 - mm[:, 0], 0, 0.004) * ramp(v[:, 2], 0.06, 0.07)
    r = pick(v, w, 170, rng, 0.0026)
    hair.append(locks(r, lambda p, t: np.stack([np.sign(p[:, 0]) * (0.35 + 26 * np.abs(p[:, 0])), -np.ones(len(p)), 0.2 * np.ones(len(p))], 1).astype(np.float32), rng.uniform(0.011, 0.016, len(r)).astype(np.float32),
                      rng.uniform(0.0018, 0.0026, len(r)).astype(np.float32), lambda t, z=np.zeros(len(r), np.float32): z + 0.0008 + 0.0024 * min(1, t * 2.5), 4, rng))
    # eyebrows
    m = side(v); brow = ramp(0.0050 - np.abs(m[:, 1] - 0.0925 - 0.24 * (m[:, 0] - 0.012) + 0.55 * np.maximum(m[:, 0] - 0.039, 0)), 0, 0.002) * ramp(m[:, 0], 0.008, 0.012) * ramp(0.053 - m[:, 0], 0, 0.004) * (v[:, 2] > 0.04)
    r = pick(v, brow, 130, rng, 0.0020)
    hair.append(locks(r, lambda p, t: np.stack([np.sign(p[:, 0]), 0.30 - 0.7 * ramp(np.abs(p[:, 0]), 0.034, 0.044), -0.3 * np.ones(len(p))], 1).astype(np.float32),
                      rng.uniform(0.007, 0.010, len(r)).astype(np.float32), rng.uniform(0.0011, 0.0016, len(r)).astype(np.float32), lambda t, z=np.zeros(len(r), np.float32): z + 0.0004 + 0.0012 * min(1, t * 2), 3, rng))
    return skin, hair


# ------------------------------------------------------------------ the hand: a loose fist that fits the sword's grip
FIST = A(0, -0.014, 0)
KNUCKLES = [(0.0335, 0.0100, 0.92), (0.0115, 0.0106, 1.0), (-0.0110, 0.0101, 0.97), (-0.0325, 0.0088, 0.84)]  # along the grip (index first), thickness, length


def finger(z, r, s):
    """Its joints: from the knuckle on the outside of the hand, round under the grip, back to the palm."""
    k = 0.0285 * (0.90 + 0.10 * s)
    pts = [(0.0290, 0.030), (k * 1.10, 0.002), (k * 0.62, -0.0285 * s), (-k * 0.42, -0.0275 * s), (-k * 0.80, -0.008)]
    return [A(x, y, z * (1 - 0.04 * i)) + FIST for i, (x, y) in enumerate(pts)]


THUMB = [A(-0.006, 0.040, 0.030), A(-0.020, 0.018, 0.047), A(-0.026, -0.010, 0.046), A(-0.0215, -0.034, 0.036)]


def hand_field(p):
    d = cap(p, (0, 0.066, 0.0), (0, 0.055, 0.0), 0.0285, 0.0280)                                # wrist, rounded off to turn in the vambrace
    d = join(d, ell(p, (0.010, 0.043, 0.0), (0.0185, 0.037, 0.0400)), 0.016)                     # back of the hand
    d = join(d, ell(p, (-0.010, 0.040, 0.020), (0.0165, 0.029, 0.0195)), 0.012)                  # the ball of the thumb
    d = join(d, ell(p, (-0.009, 0.037, -0.022), (0.0135, 0.029, 0.0155)), 0.012)                 # heel of the palm
    for z, r, s in KNUCKLES:
        j = finger(z, r, s); f = None
        for i in range(4):
            c = cap(p, j[i], j[i + 1], r * (1.05 - 0.06 * i), r * (0.99 - 0.06 * i)); f = c if f is None else join(f, c, 0.0022)
        for i in (1, 2, 3):
            f = join(f, ell(p, j[i], (r * 1.09 - 0.0005 * i,) * 3), 0.003)                        # knuckles
        f = cut(f, cap(p, j[1] + A(r * 1.05, 0.0, -0.006), j[1] + A(r * 1.05, 0.0, 0.006), 0.0006), 0.0025)
        d = join(d, f, 0.0035)
        d = join(d, cap(p, A(0.0185, 0.062, z * 0.45), j[0] + A(0.0015, 0.004, 0), 0.0030, 0.0040), 0.007)  # tendon
    t = join(cap(p, THUMB[0], THUMB[1], 0.0150, 0.0118), cap(p, THUMB[1], THUMB[2], 0.0115, 0.0102), 0.004)
    t = join(t, cap(p, THUMB[2], THUMB[3], 0.0102, 0.0088), 0.003)
    return join(d, t, 0.0060)


def hand(step=0.0014):
    v, f = surface(hand_field, (-0.056, -0.066, -0.056), (0.056, 0.135, 0.068), step)
    c = np.tile(A(0.39, 0.198, 0.124), (len(v), 1)) * (1 + 0.06 * grain(v, 110) + 0.04 * grain(v, 300))[:, None]
    for z, r, s in KNUCKLES:
        for i, q in enumerate(finger(z, r, s)[:4]):
            w = np.exp(-((v - q - A(r * 0.7, 0, 0)) ** 2).sum(-1) / (r * 1.1) ** 2) * 0.45; c += (A(0.38, 0.135, 0.088) - c) * w[:, None]
    return v, f, c
