"""The shapes of the archer and the wizard, sculpted in the pose the hero was drawn in, and the pictures taken of them.
Used by cast_sheets.py and build_cast.py; needs numpy, scipy, numba, Pillow.

The hero's body was measured from drawings (hero_maps.py). These two share his head, fists and feet, and his joints, and wear
clothes built around them as distance fields, one part per garment. Every point of the surface knows the part it belongs to,
so cloth can later follow the right joint. A turnaround drawing of each is then painted over pictures of this shape
(cast_sheets.py), which is why drawing and shape agree without being fitted to each other.

Space: metres, +Y up with the soles at 0, +Z the way they face, +X their left.
"""
import pathlib
import numpy as np
from numba import njit
from scipy import ndimage as nd
import hero_maps as maps

S = maps.S
A, B, H, F = np.array((0.222, 1.465, -0.020)), np.array((0.366, 1.216, -0.010)), np.array((0.452, 1.050, 0.012)), np.array((0.492, 0.978, 0.036))  # shoulder, elbow, wrist, fist
HIP, KNEE, ANKLE = np.array((0.100, 0.895, 0.0)), np.array((0.112, 0.495, -0.005)), np.array((0.118, 0.10, -0.035))


def hero_field():
    """The hero's distance field, on a grid with room for a hat and a wide robe: the field, and its axes."""
    c = maps.calibrate(); box = {}; nets = maps.nets
    def spy(f, lo, step):
        box.update(f=f[1:-1, 1:-1, 1:-1], lo=np.array(lo) + step); return nets(f, lo, step)
    maps.nets = spy
    try:
        maps.mesh(c, maps.solve(c))
    finally:
        maps.nets = nets
    up, deep = 120, 32
    f = np.pad(box['f'], ((0, 0), (0, up), (deep, deep)), constant_values=4 * S).astype(np.float32); lo = box['lo'] - [0, 0, deep * S]
    return f, [lo[k] + np.arange(f.shape[k]) * S for k in range(3)]


ease = lambda v, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
def both(a, b, k=0.02):  # union with a soft seam k wide
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)


class Shape:
    def __init__(self, hero):
        self.hero, (x, y, z) = hero
        self.x, self.y, self.z = (a.astype(np.float32) for a in np.meshgrid(x, y, z, indexing='ij', sparse=True)); self.axes = (x, y, z); self.step = float(x[1] - x[0])
        self.ax = np.abs(self.x); self.names = []; self.full = self.own = None

    def put(self, name, f):
        k = len(self.names); self.names.append(name)
        if k == 0:
            self.full = np.broadcast_to(f, self.hero.shape).astype(np.float32); self.own = np.zeros(self.hero.shape, np.uint8); return
        m = f < self.full; self.own[m] = k; np.minimum(self.full, f, out=self.full, casting='same_kind')

    def cone(self, a, b, ra, rb, flat=1.0):
        """A limb from a to b on both sides of the body, its radius going from ra to rb."""
        a, d = [float(k) for k in a], [float(k) for k in b - a]; l2 = sum(k * k for k in d); px, py, pz = self.ax - a[0], self.y - a[1], self.z - a[2]
        t = np.clip((px * d[0] + py * d[1] + pz * d[2]) / l2, 0, 1); r = np.sqrt((px - t * d[0]) ** 2 + (py - t * d[1]) ** 2 + ((pz - t * d[2]) * flat) ** 2)
        return r - (ra + (rb - ra) * t)

    def along(self, a, b):
        d = [float(k) for k in (b - a) / np.linalg.norm(b - a)]; a = [float(k) for k in a]; return (self.ax - a[0]) * d[0] + (self.y - a[1]) * d[1] + (self.z - a[2]) * d[2]

    def loft(self, rows, wave=None, sharp=2.0):
        """An upright body of oval slices: rows of (height, half width, front, back)."""
        r = np.array(sorted(rows)); w, f, b = (nd.gaussian_filter1d(np.interp(self.axes[1], r[:, 0], r[:, k]), 0.014 / self.step, mode='nearest').astype(np.float32)[None, :, None] for k in (1, 2, 3))
        mid, dep = (f + b) / 2, (f - b) / 2; u, v = self.x / w, (self.z - mid) / dep; R = (np.abs(u) ** sharp + np.abs(v) ** sharp) ** (1 / sharp)
        if wave is not None:
            R = R / (1 + wave(np.arctan2(u, v)))
        return (R - 1) * np.minimum(w, dep) * 0.9

    def ball(self, c, r):
        u = np.sqrt(((self.x - c[0]) / r[0]) ** 2 + ((self.y - c[1]) / r[1]) ** 2 + ((self.z - c[2]) / r[2]) ** 2); return (u - 1) * min(r)

    def mesh(self):
        """-> verts, quads, the part each vertex belongs to."""
        step = self.step; f = nd.gaussian_filter(np.clip(self.full, -4 * step, 4 * step), 0.75); lo = [a[0] for a in self.axes]; self.full = None
        v, q = maps.nets(np.pad(f, 1, constant_values=step), np.array(lo) - step, step)
        i = tuple(np.clip(np.round((v[:, k] - lo[k]) / step).astype(int), 0, f.shape[k] - 1) for k in range(3))
        return v, q, self.own[i], self.names


def folds(s, top, hem, n, deep, seed):
    """Folds hanging from `top`, deepest at the hem, of uneven width."""
    g = np.random.default_rng(seed); p = g.uniform(0, 6.28, 4); grow = ease(-s.y, -top, -hem)
    return lambda a: deep * grow * (0.6 * np.sin(n * a + p[0] + 1.3 * np.sin(2 * a + p[1])) + 0.4 * np.sin((n + 4) * a + p[2] + 0.9 * np.sin(3 * a + p[3])))


def common(s, jaw=None, lift=0.0, head_from=1.585):
    """What both keep of the hero: face, fists and the boots' feet."""
    h = s.hero; gate = lambda f: np.maximum(h, f)
    skull = s.ball((0, 1.735, 0.005), (0.108, 0.16, 0.15))
    k = int(round(lift / s.step)); raised = np.roll(h, k, 1) if k else h; face = np.maximum(np.maximum(raised, head_from + lift - s.y), skull); s.put('head', face if jaw is None else np.maximum(face, jaw))
    s.put('hand', gate(np.maximum(-(s.along(H, F) - 0.040), 0.40 - s.ax)))
    s.put('foot', gate(s.y - 0.115))
    s.put('neck', np.maximum(s.cone(np.array((0, 1.45, -0.035)), np.array((0, 1.66, -0.01)), 0.070, 0.062), s.y - 1.66))


def archer(hero):
    s = Shape(hero)
    # a cleaner jaw than the hero's full beard: the beard is cut back to a short one
    jaw = s.loft([(1.57, 0.004, 0.080, 0.03), (1.583, 0.022, 0.098, 0.0), (1.60, 0.036, 0.106, -0.03), (1.62, 0.049, 0.110, -0.06), (1.65, 0.062, 0.116, -0.09), (1.69, 0.073, 0.14, -0.12), (1.90, 0.11, 0.16, -0.15)])
    common(s, jaw, 0.030)
    torso = s.loft([(0.60, 0.205, 0.140, -0.150), (0.74, 0.192, 0.130, -0.142), (0.90, 0.176, 0.118, -0.128), (1.02, 0.156, 0.106, -0.116), (1.12, 0.156, 0.108, -0.118), (1.26, 0.176, 0.118, -0.130), (1.38, 0.190, 0.114, -0.132), (1.46, 0.172, 0.082, -0.118), (1.52, 0.10, 0.045, -0.095), (1.56, 0.05, 0.02, -0.07)], folds(s, 0.98, 0.62, 11, 0.045, 3))
    cut = lambda f, lo, hi: np.maximum(f, np.maximum(lo - s.y, s.y - hi))
    hollow = lambda f, t, top: np.maximum(f, np.minimum(-(f + t), 9) * (s.y < top) - 9 * (s.y >= top))
    s.put('jerkin', hollow(cut(torso - 0.004, 0.70, 1.56), 0.014, 0.84))
    s.put('tunic', hollow(cut(torso + 0.006, 0.605, 1.0), 0.012, 0.82))
    s.put('belt', cut(torso - 0.013, 0.985, 1.037)); s.put('buckle', np.maximum(s.ball((0.0, 1.011, 0.118), (0.034, 0.034, 0.014)), -s.ball((0.0, 1.011, 0.128), (0.018, 0.018, 0.02))))
    up, fore = s.cone(A - [0.022, 0.048, 0], B, 0.062, 0.054), s.cone(B, H + (F - H) * 0.55, 0.053, 0.036); t = s.along(B, H)
    s.put('sleeve', both(up, fore, 0.02) + 0.0022 * np.sin(s.along(A, B) * 120 + 2.2 * np.sin(s.z * 45 + s.x * 9)) * ease(s.along(A, B), 0.05, 0.25))
    s.put('bracer', np.maximum(s.cone(B, H, 0.061, 0.048), np.maximum(0.045 - t, t - 0.178)))
    s.put('hose', both(s.cone(HIP - [0.012, 0.03, 0], KNEE, 0.074, 0.060), s.cone(KNEE, ANKLE, 0.058, 0.045), 0.02))
    shin = s.cone(KNEE - [0, 0.02, 0.004], ANKLE, 0.070, 0.052); s.put('boot', np.maximum(shin + 0.0022 * np.sin(s.y * 120 + 2 * np.sin(s.x * 40)), np.maximum(s.y - 0.475, 0.06 - s.y)))
    s.put('cuff', np.maximum(shin - 0.009, np.maximum(s.y - 0.468, 0.405 - s.y))); s.put('bootstrap', np.maximum(s.cone(KNEE, ANKLE, 0.068, 0.056) - 0.003, np.abs(s.y - 0.145) - 0.011))
    # the hood, up, and the mantle it grows out of
    rows = [(1.50, 0.170, 0.088, -0.135), (1.58, 0.126, 0.098, -0.142), (1.68, 0.126, 0.112, -0.168), (1.77, 0.114, 0.118, -0.184), (1.84, 0.078, 0.108, -0.158), (1.885, 0.046, 0.065, -0.120), (1.92, 0.012, 0.0, -0.06)]
    cowl = np.maximum(s.loft(rows, sharp=2.7) - 0.004 * np.sin(s.y * 55 + 9 * s.z) * ease(-s.z, 0.0, 0.1), s.y - 1.918); inside = s.loft([(y - 0.014, max(w - 0.013, 0.003), f - 0.013, b + 0.014) for y, w, f, b in rows], sharp=2.7)
    half = np.interp(s.axes[1], [1.535, 1.57, 1.62, 1.68, 1.74, 1.80, 1.84, 1.86], [0, 0.040, 0.074, 0.089, 0.089, 0.069, 0.030, 0]).astype(np.float32)[None, :, None]
    cowl = np.maximum(cowl, -np.maximum(inside, 1.50 - s.y)); cowl = np.maximum(cowl, -np.maximum(s.ax - half, 0.03 - s.z))
    slope = s.cone(np.array((0.03, 1.525, -0.045)), A - [0.004, 0.058, 0], 0.056, 0.056); over = both(both(torso, up, 0.03), slope, 0.04) - 0.014 - 0.002 * np.sin(np.arctan2(s.x, s.z) * 13 + 1)
    edge = 1.330 + 0.085 * ease(s.ax, 0.02, 0.32)
    s.put('hood', np.maximum(cowl, 1.51 - s.y)); s.put('mantle', np.maximum(np.maximum(over, np.maximum(edge - s.y, s.y - 1.56)), -np.maximum(s.ax - half, 0.0 - s.z)))
    return s


def wizard(hero):
    s = Shape(hero); common(s, lift=0.005)
    cut = lambda f, lo, hi: np.maximum(f, np.maximum(lo - s.y, s.y - hi))
    HEM = 0.235
    robe = s.loft([(0.20, 0.285, 0.235, -0.250), (0.45, 0.245, 0.195, -0.212), (0.70, 0.212, 0.160, -0.176), (0.90, 0.184, 0.134, -0.144), (1.03, 0.166, 0.120, -0.126), (1.14, 0.168, 0.122, -0.126), (1.28, 0.184, 0.126, -0.136), (1.39, 0.192, 0.116, -0.136), (1.46, 0.172, 0.085, -0.120), (1.52, 0.10, 0.05, -0.098), (1.56, 0.05, 0.02, -0.07)], folds(s, 1.0, 0.25, 9, 0.075, 8))
    shell = lambda f, t, top: np.maximum(f, np.where(s.y < top, -(f + t), -9))
    s.put('robe', shell(cut(robe, HEM, 1.56), 0.014, 0.80)); s.put('hem', shell(cut(robe - 0.004, HEM - 0.002, HEM + 0.062), 0.020, 0.80))
    s.put('stole', np.maximum(cut(robe - 0.007, HEM, 1.40), np.maximum(np.abs(s.ax - 0.062) - 0.030, -s.z)) * 1.0)
    s.put('belt', cut(robe - 0.014, 1.030, 1.090)); s.put('buckle', np.maximum(s.ball((0, 1.06, 0.133), (0.040, 0.040, 0.014)), -s.ball((0, 1.06, 0.143), (0.022, 0.022, 0.02))))
    s.put('pouch', np.maximum(np.maximum(np.abs(s.y - 0.925) - 0.072, np.abs(s.z - 0.012) - 0.050 - 0.10 * (0.99 - s.y) * 0.5), np.abs(s.ax - 0.200) - 0.020))
    up, fore = s.cone(A - [0.022, 0.046, 0], B, 0.066, 0.066), s.cone(B, H - (H - B) * 0.02, 0.064, 0.086); t = s.along(B, H)
    bell = both(up, fore, 0.03) + 0.0026 * np.sin(s.along(A, B) * 105 + 2.4 * np.sin(s.z * 38 + s.x * 8)) * ease(s.along(A, B), 0.05, 0.25); mouth = np.maximum(s.cone(B, H + (H - B) * 0.05, 0.030, 0.076), 0.10 - t)
    s.put('sleeve', np.maximum(np.maximum(bell, t - 0.180), -mouth)); s.put('cuffband', np.maximum(np.maximum(fore - 0.004, np.abs(t - 0.166) - 0.016), -mouth)); s.put('wrist', np.maximum(s.cone(B, H + (F - H) * 0.55, 0.045, 0.033), 0.02 - t))
    s.put('hose', both(s.cone(HIP, KNEE, 0.080, 0.060), s.cone(KNEE, ANKLE, 0.060, 0.050), 0.02)); s.put('boot', np.maximum(s.cone(KNEE, ANKLE, 0.070, 0.054), np.maximum(s.y - 0.36, 0.06 - s.y)))
    slope = s.cone(np.array((0.03, 1.535, -0.045)), A - [0.004, 0.055, 0], 0.055, 0.060); over = both(both(robe, up, 0.03), slope, 0.04) - 0.016 - 0.006 * np.sin(np.arctan2(s.x, s.z) * 13 + 0.6) * ease(-s.y, -1.5, -1.3); edge = 1.265 + 0.12 * ease(s.ax, 0.20, 0.36)
    s.put('cape', np.maximum(over, np.maximum(edge - s.y, s.y - 1.545))); s.put('capeband', np.maximum(over - 0.004, np.maximum(edge - s.y, s.y - edge - 0.022)))
    s.put('collar', np.maximum(np.maximum(s.loft([(1.48, 0.115, 0.075, -0.125), (1.60, 0.098, 0.050, -0.118)]), np.maximum(1.49 - s.y, s.y - 1.575 + 0.3 * (s.z + 0.1))), -s.loft([(1.48, 0.1, 0.06, -0.11), (1.60, 0.082, 0.035, -0.102)])))
    # beard down to the breastbone, hair to the shoulders, and the hat
    sway = 0.003 * np.sin(s.y * 30); strands = lambda a: 0.05 * np.sin(19 * a + 3 * np.sin(s.y * 14)) * np.ones_like(s.y)
    s.x = s.x - sway; beard = s.loft([(1.185, 0.004, 0.160, 0.146), (1.225, 0.026, 0.172, 0.122), (1.30, 0.056, 0.176, 0.098), (1.42, 0.078, 0.162, 0.066), (1.53, 0.083, 0.138, 0.020), (1.60, 0.080, 0.118, -0.02), (1.645, 0.074, 0.101, -0.03), (1.70, 0.070, 0.070, -0.03)], strands); s.x = s.x + sway; s.put('beard', np.maximum(beard, np.maximum(1.190 - s.y, s.y - 1.70)))
    lock = s.loft([(1.35, 0.045, -0.150, -0.172), (1.40, 0.074, -0.120, -0.178), (1.46, 0.094, -0.080, -0.178), (1.56, 0.106, -0.010, -0.160), (1.66, 0.108, 0.030, -0.150), (1.80, 0.104, 0.050, -0.140)], lambda a: 0.045 * np.sin(23 * a + 2 * np.sin(s.y * 17)) * np.ones_like(s.y))
    s.put('hair', cut(lock, 1.352, 1.80))
    hy = s.y - 0.10 * s.z + 0.016 * np.cos(2 * np.arctan2(s.x, s.z)) * ease(np.sqrt(s.x ** 2 + s.z ** 2), 0.12, 0.24); d = np.sqrt(s.x ** 2 + (s.z + 0.005) ** 2)
    s.put('brim', np.maximum(d - 0.262 - 0.006 * np.sin(np.arctan2(s.x, s.z) * 5), np.abs(hy - 1.800 + 0.10 * np.maximum(d - 0.14, 0)) - 0.0065))
    pts = [(1.795, -0.008, 0.000, 0.126), (1.882, -0.010, 0.010, 0.107), (1.974, -0.032, 0.010, 0.080), (2.060, -0.072, 0.018, 0.050), (2.115, -0.125, 0.034, 0.022), (2.128, -0.150, 0.038, 0.006)]; hat = None
    for (ya, za, xa, ra), (yb, zb, xb, rb) in zip(pts, pts[1:]):
        a, e = (xa, ya, za), (xb - xa, yb - ya, zb - za); tt = np.clip(((s.x - a[0]) * e[0] + (s.y - a[1]) * e[1] + (s.z - a[2]) * e[2]) / sum(k * k for k in e), 0, 1)
        r = np.sqrt((s.x - a[0] - tt * e[0]) ** 2 + (s.y - a[1] - tt * e[1]) ** 2 + (s.z - a[2] - tt * e[2]) ** 2) - (ra + (rb - ra) * tt); hat = r if hat is None else both(hat, r, 0.012)
    crease = 0.0035 * np.sin(s.y * 62 + 3 * s.x / 0.1) * ease(s.y, 1.87, 1.95); s.put('hat', np.maximum(hat + crease, 1.795 - hy)); s.put('hatband', np.maximum(hat - 0.005, np.abs(hy - 1.828) - 0.020))
    return s


# ------------------------------------------------------------------ pictures of a mesh, straight on
@njit(cache=True)
def _fill(p, tri, w, h):
    ids = np.full((h, w), -1, np.int32); dep = np.full((h, w), -1e9, np.float32); bar = np.zeros((h, w, 3), np.float32)
    for i in range(len(tri)):
        a, b, c = p[tri[i, 0]], p[tri[i, 1]], p[tri[i, 2]]; area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-12:
            continue
        x0, x1 = max(0, int(np.ceil(min(a[0], b[0], c[0])))), min(w - 1, int(np.floor(max(a[0], b[0], c[0])))); y0, y1 = max(0, int(np.ceil(min(a[1], b[1], c[1])))), min(h - 1, int(np.floor(max(a[1], b[1], c[1]))))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                v = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / area; u = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / area; t = 1 - u - v
                if t >= -1e-5 and u >= -1e-5 and v >= -1e-5:
                    z = t * a[2] + v * b[2] + u * c[2]
                    if z > dep[y, x]:
                        dep[y, x] = z; ids[y, x] = i; bar[y, x, 0] = t; bar[y, x, 1] = v; bar[y, x, 2] = u
    return ids, dep, bar


def turned(yaw):
    """Right, up and toward the eye, for an eye that stands `yaw` round from straight in front, toward their left."""
    c, s = np.cos(yaw), np.sin(yaw); return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def shoot(v, tri, yaw, px, w, h, base):
    """A level picture: px metres per pixel, the soles on row `base`, their middle in the middle."""
    p = v @ turned(yaw).T; p = np.stack([p[:, 0] / px + w / 2, base - p[:, 1] / px, p[:, 2]], 1); return _fill(p.astype(np.float64), tri.astype(np.int64), w, h)
