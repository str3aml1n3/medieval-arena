"""The clothes and hair of the archer and the wizard, measured off their drawings (art/<who>). Used by build_cast.py.

Each garment is a distance field whose slices were read off the drawings in centimetres: its width from the front and back
view, its depth from the side view (`loft`). What hangs apart is meshed apart (`LAYERS`), so a raised arm leaves the coat and
the cape alone. Every point of the surface knows the garment it belongs to. Folds and locks of hair come last, from light
and dark in the drawings (build_cast.py, `emboss`).

Space: metres, +Y up with the soles at 0, +Z ahead, +X his left. The tables are in centimetres.
"""
import numpy as np
from numba import njit
from scipy import ndimage as nd
import hero_maps as maps

ease = lambda v, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
def both(a, b, k=0.02):  # union with a soft seam k wide
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)


class Layer:
    """distance fields on a grid, joined; each put() works on its own box of it"""
    def __init__(self, lo, hi, step=.0026):
        self.step = step; self.lo = np.array(lo, float); n = np.ceil((np.array(hi) - self.lo) / step).astype(int) + 1
        self.axes = [self.lo[k] + np.arange(n[k]) * step for k in range(3)]; self.full = np.full(n, .05, np.float32); self.own = np.zeros(n, np.uint8); self.names = []

    def box(self, lo, hi):
        """work here from now on: corners in cm"""
        self.cut_ = tuple(slice(*np.clip(np.searchsorted(a, [l / 100, h / 100]), 0, len(a))) for a, l, h in zip(self.axes, lo, hi))
        self.x, self.y, self.z = (a[c].astype(np.float32).reshape([-1 if i == k else 1 for i in range(3)]) for k, (a, c) in enumerate(zip(self.axes, self.cut_))); self.ax = np.abs(self.x); return self

    def put(self, name, f):
        if name not in self.names: self.names.append(name)
        k = self.names.index(name); a, o = self.full[self.cut_], self.own[self.cut_]; f = np.broadcast_to(f, a.shape); m = f < a; o[m] = k; np.minimum(a, f, out=a, casting='same_kind')

    def loft(self, rows, sharp=2.2, both_sides=False, wave=None, tilt=0.0, grow=0.0):
        """oval slices: (height, middle, half width, front, back) in cm; both_sides: the same on his right"""
        r = np.array(sorted(rows), float) / 100; h = np.linspace(r[0, 0], r[-1, 0], 600); y = self.y - tilt * self.z
        t = [np.interp(h, r[:, 0], r[:, k]) for k in range(1, 5)]; s = .010 / (h[1] - h[0]); t = [nd.gaussian_filter1d(a, s, mode='nearest') for a in t]; cx, w, f, b = (np.interp(y, h, a).astype(np.float32) for a in t)
        w = np.maximum(w, .002); mid, dep = (f + b) / 2, np.maximum((f - b) / 2, .002); u, v = ((self.ax if both_sides else self.x) - cx) / w, (self.z - mid) / dep; R = (np.abs(u) ** sharp + np.abs(v) ** sharp) ** (1 / sharp)
        if wave is not None: R = R / (1 + wave(np.arctan2(u, v), y))
        return np.maximum((R - 1) * np.minimum(w, dep) * .9 - grow, np.maximum(h[0] - grow - y, y - h[-1] - grow))

    def between(self, f, lo, hi): return np.maximum(f, np.maximum(lo / 100 - self.y, self.y - hi / 100))
    def ball(self, c, r):
        c, r = np.array(c) / 100, np.array(r) / 100; return (np.sqrt(((self.x - c[0]) / r[0]) ** 2 + ((self.y - c[1]) / r[1]) ** 2 + ((self.z - c[2]) / r[2]) ** 2) - 1) * r.min()
    def rod(self, pts, k=0.0):
        """a rope through points (x, y, z, radius) in cm"""
        out = None; P = np.array(pts, float) / 100
        for a, b in zip(P, P[1:]):
            d = b[:3] - a[:3]; t = np.clip(((self.x - a[0]) * d[0] + (self.y - a[1]) * d[1] + (self.z - a[2]) * d[2]) / max(d @ d, 1e-12), 0, 1)
            f = np.sqrt((self.x - a[0] - t * d[0]) ** 2 + (self.y - a[1] - t * d[1]) ** 2 + (self.z - a[2] - t * d[2]) ** 2) - (a[3] + (b[3] - a[3]) * t); out = f if out is None else (both(out, f, k) if k else np.minimum(out, f))
        return out
    def slab(self, c, half, round_=.3):
        c, h, q = np.array(c) / 100, np.array(half) / 100, round_ / 100; d = [np.abs(a - m) - e + q for a, m, e in zip((self.x, self.y, self.z), c, h)]
        return np.sqrt(sum(np.maximum(k, 0) ** 2 for k in d)) + np.minimum(np.maximum(np.maximum(d[0], d[1]), d[2]), 0) - q

    def locks(self, name, f, n, flow, long, thick, seed=1, keep=None, off=.0, curl=0.0, tip=.3):
        """strands lying on the surface f = 0 of the box at hand, each following flow(points, normals, its random numbers); cm"""
        g = np.random.default_rng(seed); lo = np.array([a[c][0] for a, c in zip(self.axes, self.cut_)]); G = np.gradient(nd.gaussian_filter(np.broadcast_to(f, self.full[self.cut_].shape).astype(np.float32), 1.5), self.step); at = lambda F, P: nd.map_coordinates(F, ((P - lo) / self.step).T, order=1, mode='nearest')
        i = np.argwhere(np.abs(f) < self.step * .6); P = lo + i[g.choice(len(i), n * 3)] * self.step
        if keep is not None: P = P[keep(P)]
        P = P[:n]; L = g.uniform(.65, 1.25, len(P)) * long / 100; R = g.uniform(.7, 1.2, len(P)) * thick / 100; rnd = g.normal(size=(len(P), 3)); path = [P]; steps = 7; unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)
        for k in range(steps):
            N = unit(np.stack([at(c, P) for c in G], 1)); d = flow(P, N, rnd); d = unit(d - N * (d * N).sum(1, keepdims=True)); side = np.cross(N, d); w = curl * np.cos(k * 1.7 + rnd[:, :1] * 3); P = P + unit(d + side * w) * (L / steps)[:, None]; P = P - N * (at(np.broadcast_to(f, self.full[self.cut_].shape), P) - off / 100 - max(0, k - 3) * tip / 400)[:, None]; path.append(P)
        prof = np.array([.35, .8, 1, 1, .95, .8, .5, .12]); keepbox = self.cut_
        for j in range(len(R)):
            q = np.array([[*(path[k][j] * 100), R[j] * 100 * prof[k]] for k in range(steps + 1)]); self.box(q[:, :3].min(0) - 1.6, q[:, :3].max(0) + 1.6); self.put(name, self.rod(q, .002))
        self.cut_ = keepbox; self.x, self.y, self.z = (a[c].astype(np.float32).reshape([-1 if i == k else 1 for i in range(3)]) for k, (a, c) in enumerate(zip(self.axes, self.cut_))); self.ax = np.abs(self.x)

    def mesh(self):
        """-> points, quads, the garment each point belongs to"""
        f = nd.gaussian_filter(np.clip(self.full, -4 * self.step, 4 * self.step), .7); self.full = None; v, q = maps.nets(np.pad(f, 1, constant_values=self.step), self.lo - self.step, self.step)
        i = tuple(np.clip(np.round((v[:, k] - self.lo[k]) / self.step).astype(int), 0, f.shape[k] - 1) for k in range(3)); return v, q, np.array(self.names)[self.own[i]]


def folds(n, deep, top, hem, seed):
    p = np.random.default_rng(seed).uniform(0, 6.28, 4)
    return lambda a, y: deep * ease(-y, -top / 100, -hem / 100) * (.6 * np.sin(n * a + p[0] + 1.3 * np.sin(2 * a + p[1])) + .4 * np.sin((n + 4) * a + p[2] + .9 * np.sin(3 * a + p[3])))


def deeper(rows, d): return [(y, c, w, f + d, b + d) for y, c, w, f, b in rows]


def shell(s, f, thick, top, soft=3):
    """hollow below `top`"""
    return np.maximum(f, np.where(s.y < top / 100, -(f + thick / 100), -9))


# ------------------------------------------------------------------ the archer
def archer():
    D = 5.4; out = {}                                            # the side drawing's zero lies this far behind the body's
    s = Layer((-.30, 0, -.20), (.30, 1.58, .21))
    coat = deeper([(156, 0, 7, 2, -9), (152, 0, 12, 4, -12.5), (147, 0, 17, 8, -14.5), (143, 0, 18.5, 9, -15.5), (135, .2, 18.6, 10, -15.5), (127, .3, 17.6, 10.4, -15), (120, .3, 17.4, 10.2, -14.2), (116, .3, 16.6, 9.7, -13.6), (110, .4, 16.3, 9.4, -13.2), (105, .4, 17, 9.8, -13.6), (95, .5, 18.6, 10.1, -14.4), (85, .6, 20.6, 10.8, -15), (75, .6, 23, 11.4, -15.4), (69, .6, 24, 11.7, -15.6)], D)
    s.box((-29, 68, -16), (29, 158, 21)); body = s.loft(coat, 2.35, wave=folds(9, .035, 100, 70, 3)); hem = .742 - .032 * ease(-s.ax, -.19, -.01) * (s.z > 0)
    slit = np.maximum(np.abs(s.x - .004) - .010 * ease(-s.y, -.88, -.70) + .001, np.maximum(-s.z, s.y - .88)); neck = np.maximum(1.452 + .95 * np.maximum(s.ax - .006, 0) - s.y, -.02 - s.z); s.put('jerkin', np.maximum(np.maximum(shell(s, np.maximum(body, hem - s.y), .9, 100), -slit), -neck))
    s.put('belt', s.between(body - .009, 107.3, 113.2)); s.put('belt', s.between(body - .006, 102.5, 108) + .02 * ease(-np.abs(s.ax - .17), -.07, -.01) * 0 + np.maximum(0, np.abs(s.y - 1.085 + .28 * (s.ax - .05)) - .017))
    s.box((-6, 104, 8), (8, 116, 21)); s.put('buckle', np.maximum(s.slab((1.3, 110.1, D + 10.8), (4.7, 3.7, 1.0), .5), -s.slab((1.3, 110.1, D + 11.6), (3.3, 2.4, 1.4), .3))); s.put('buckle', s.rod([(-3, 110, D + 11.4, .32), (4.5, 110.2, D + 11.5, .32)]))
    # the knives in their sheaths, hanging from the belt
    s.box((-29, 78, -6), (29, 120, 20)); s.put('sheath', s.rod([(-19.8, 105, 7, 1.7), (-22.2, 83, 6.5, 1.5)])); s.put('handle', s.rod([(-19.2, 116, 7.6, 1.25), (-19.8, 105, 7.3, 1.05)])); s.put('handle', s.rod([(18.3, 115, 9.0, .95), (19.3, 104, 8.6, .95)])); s.put('handle', s.rod([(21.6, 113.5, 7.0, .95), (20.5, 103, 7.0, .95)])); s.put('sheath', s.rod([(20, 103.5, 7.8, 1.9), (24.4, 80, 6.6, 1.0)]))
    # legs: trousers bloused over turned-down boots
    s.box((-30, 0, -14), (30, 92, 18))
    hose = deeper([(92, 8.5, 7.0, 4, -11), (80, 11.0, 7.7, 5.4, -12), (70, 12.8, 7.9, 5.6, -13.4), (60, 13.4, 7.8, 4.0, -14), (54, 14.0, 7.9, 2.8, -15.6), (50, 14.7, 8.2, 1.4, -16.6), (47, 14.9, 7.7, .4, -16.2), (44, 15.4, 6.6, -1.2, -15.6), (38, 16, 6, -2, -15.5)], D); s.put('hose', np.maximum(s.loft(hose, 2.1, True), .40 - s.y))
    shaft = deeper([(46, 15.9, 7.2, -1.2, -17.3), (38, 16.6, 6.9, -2, -17.4), (33, 16.9, 6.6, -2.8, -17.2), (26, 17.5, 6.0, -3.8, -16.7), (19, 18.8, 4.9, -4.6, -16.5), (15, 18.6, 5.5, -4.2, -16.4), (11, 19.3, 5.3, -3.8, -16.6), (6, 19.6, 5.2, -3.6, -16.6)], D); leg = s.loft(shaft, 2.1, True); s.put('boot', np.maximum(s.between(leg, 6, 42), -9))
    cuff = deeper([(46, 15.8, 7.5, -.9, -17.5), (40, 16.3, 8.0, -1.2, -18.6), (33, 17.0, 8.5, -1.8, -19.8)], D); cf = s.between(s.loft(cuff, 2.1, True), 33.4, 45); s.put('cuff', np.maximum(cf, np.where(s.y < .42, -(cf + .007), -9)))
    feet(s, 20.6, D - 16.6, D + 11.2, 5.9, 4.7, 19.5, 11, 1.8)
    out['core'] = s
    # arms, held out as drawn
    s = Layer((-.45, .97, -.15), (.45, 1.56, .07)); s.box((-45, 97, -15), (45, 156, 7))
    slv = SLEEVE = deeper([(154, 16.5, 2, -6, -11), (152, 18, 6, -2.5, -15), (147, 21, 7, -2, -16), (141, 23.4, 7, -1.9, -16.4), (135, 25.2, 6.2, -2.4, -16.7), (129, 27, 6.4, -3, -17), (124, 29.5, 7.1, -3.4, -17.8), (120.5, 30.6, 7.3, -3.2, -18), (117.5, 31, 6.9, -3.6, -17.6), (114, 32, 5.6, -5, -15.5)], D)
    f = s.loft(slv, 2.05, True); s.put('sleeve', s.between(f, 115 , 151) + .0022 * np.sin(s.y * 210 + 2.2 * np.sin(s.z * 45 + s.x * 9)) * ease(-s.y, -1.34, -1.22))
    brc = deeper([(119.5, 31.6, 7.2, -3.0, -16.4), (114, 33.0, 6.7, -3.2, -15.8), (108, 34.9, 5.7, -2.8, -14), (103, 36.4, 4.9, -1.6, -11.4), (98, 37.9, 4.7, -.4, -9.4)], D); cut = s.y + .36 * (s.ax - .33); g = s.loft(brc, 2.1, True); s.put('bracer', np.maximum(np.maximum(np.maximum(g, cut - 1.172), .985 - s.y - .2 * (s.ax - .37)), np.where(s.y < 1.03, -(g + .006), -9)))
    for lo, hi, gr, c in ((139.2, 148.5, .011, 'pauldron'), (145.5, 152, .012, 'pauldron')):   # two leather plates over the shoulder
        slant = s.y + .30 * (s.ax - .27) + .9 * (s.z + .045) ** 2 * 3; p = s.loft(slv, 2.05, True, grow=gr) - .010 * ease(-slant, -hi / 100, -lo / 100); s.put(c, np.maximum(np.maximum(np.maximum(p, -(p + .0065)), np.maximum(lo / 100 - slant, slant - hi / 100)), .195 - s.ax))
    out['arms'] = s
    # the cloak: shoulder piece, back, hood lying open, and its brooches
    s = Layer((-.34, .48, -.30), (.34, 1.66, .17)); s.box((-34, 48, -30), (34, 163, 17))
    mant = deeper([(157.5, 0, 12, 1, -14), (155, 0, 18.5, 3.4, -17), (152, 0, 26.5, 6, -19.5), (148.5, 0, 32, 7.6, -20.8), (145, 0, 33, 8.3, -21.4), (141, 0, 33, 8.6, -22)], D); m = both(s.loft(SLEEVE, 2.05, True, grow=.022), s.loft(mant, 2.15, wave=lambda a, y: .012 * np.sin(13 * a + 1) * ease(-y, -1.55, -1.44)), .03)
    rim = np.interp(s.ax, [0, .05, .10, .21, .29, .33], [1.53, 1.505, 1.475, 1.424, 1.452, 1.46]).astype(np.float32); rim = rim + .040 * np.exp(-((s.z + .045) / .055) ** 2) * ease(s.ax, .20, .27); open_ = np.maximum(s.ax - .075 - .5 * np.maximum(s.y - 1.52, 0), .0 - s.z); b_ = ease(-s.z, .085, .15); rim = rim * (1 - b_) + 1.475 * b_; mantle = np.maximum(np.maximum(shell(s, m, .9 + 2.2 * ease(s.y, 1.47, 1.51), 156), rim - s.y), -open_); s.put('mantle', mantle)
    k = ease(-s.y, -1.46, -.55); hw = np.interp(s.y, [.5, .65, .95, 1.10, 1.30, 1.46], [.315, .312, .29, .27, .258, .25]).astype(np.float32); back = np.interp(s.y, [.5, .6, .8, 1.0, 1.2, 1.4, 1.5], np.array([-26.6, -26.4, -25.3, -23.8, -22, -21.2, -21]) / 100 + D / 100).astype(np.float32); edge = np.interp(s.y, [.6, 1.0, 1.3, 1.40, 1.46, 1.50], np.array([-15.6, -16, -17.4, -16.8, -14.6, -12]) / 100 + D / 100).astype(np.float32)
    u = np.clip(s.ax / hw, 0, 1.05); sheet = back + (edge - back) * u ** 2.6 + .0165 * k * (np.sin(s.x * 62 + .6) * .6 + np.sin(s.x * 37 + 2.2) * .5); low = np.interp(s.ax, [0, .10, .20, .315], [.502, .53, .585, .632]).astype(np.float32)
    cape = np.maximum(np.maximum((np.abs(s.z - sheet) - .0045) * .75, s.ax - hw), np.maximum(np.maximum(low - s.y, s.y - 1.50), s.z + .03)); s.put('cape', np.maximum(both(cape, mantle, .035), s.z + .06))
    s.box((-24, 136, -26), (24, 166, 14)); bag = [(161.6, 0, 9.5, -8, -18), (159, 0, 14, -8, -23), (156, 0, 17, -8, -25.6), (154, 0, 17.3, -9, -24.8), (151.2, 0, 15.5, -10, -22.6), (148, 0, 13.6, -11, -25.8), (145, 0, 12.4, -12, -27.2), (141.5, 0, 9, -14, -26), (139, 0, 5.5, -16, -24.5), (137.4, 0, 1, -19, -22)]
    hole = s.ball((0, 164.5, D - 10.5), (9.0, 7.5, 9))
    f = None
    for w, r in ((0, 1.9), (1, 1.8), (2, 1.5)):                  # the opening's rolled edge, falling in folds to the brooches
        for q in (1, -1):
            g = s.rod([(q * a, b, c, e) for a, b, c, e in [(7.0 + w * 2.0, 151.2 + w * .9, D + 5.0 - w * 1.0, 1.3), (9.3 + w * 2.6, 154.4 + w * .2, D + 1.6 - w, r), (10.6 + w * 3.0, 157.8 - w * 1.3, D - 4, r), (9.4 + w * 3.3, 160.2 - w * 2.2, D - 11 - w, r), (0, 160.8 - w * 3.2, D - 16.0 - w * 3.6, r)]], .03); f = g if f is None else both(f, g, .016)
    s.put('hood', np.maximum(both(f, s.loft(deeper(bag, D), 2.1), .022), -hole))
    s.box((-12, 146, 4), (12, 156, 17))
    for q in (1, -1): s.put('brooch', s.ball((q * 7.4, 150.6, D + 6.6), (2.5, 2.5, 1.0)))
    s.put('strap', s.rod([(-7, 150.5, D + 6.3, .55), (0, 149.9, D + 7.2, .55), (7, 150.5, D + 6.3, .55)]))
    out['drape'] = s
    s = Layer((-.12, 1.38, -.10), (.12, 1.63, .17)); s.box((-12, 138, -10), (12, 163, 17))   # the shirt's collar, open at the throat, and what shows of it in the neckline
    co = s.loft(deeper([(162, 0, 8.2, 1.6, -11), (158, 0, 8.5, 2.6, -11.6), (154, 0, 9.6, 4.6, -12), (150, 0, 11.2, 7.0, -12.6), (143, 0, 12, 9.6, -12.6)], D), 2.1); top = 1.608 - .35 * np.maximum(s.z - .01, 0); vee = np.maximum(s.ax - np.interp(s.y, [1.465, 1.49, 1.60], [-.012, .003, .034]).astype(np.float32), .02 - s.z)
    s.put('shirt', np.maximum(np.maximum(np.maximum(co, -(co + .006)), s.y - top), np.maximum(-vee, 1.42 - s.y))); s.put('neck', s.rod([(0, 141, D - 7.5, 5.4), (0, 158, D - 6.6, 5.3), (0, 163, D - 6.0, 5.0)])); out['collar'] = s
    # hair: its outline, parted from the face along the drawn hairline, with loose tufts
    s = Layer((-.125, 1.62, -.10), (.125, 1.925, .18), .0019); s.box((-12.5, 162, -10), (12.5, 192.5, 18))
    h = s.loft([(188.3, -.3, 1, 7, 2), (187.4, -.3, 4.6, 10.4, -.4), (186.6, -.4, 6.6, 12, -2.6), (185, -.5, 8.2, 13.6, -4.6), (181.5, -.6, 9.2, 14, -6.6), (178, -.7, 9.5, 12, -7.3), (175, -.7, 9.0, 9, -7.2), (171, -.6, 8.3, 6, -6.2), (168, -.5, 7.0, 3, -5.0), (165.8, -.4, 5.2, 1, -3.8)], 2.1); line = np.interp(s.y, [1.64, 1.70, 1.725, 1.75, 1.768, 1.785, 1.80, 1.815, 1.826, 1.836], [-.005, .008, .012, .062, .068, .080, .084, .095, .118, .3]).astype(np.float32)
    s.put('hair', np.maximum(h, s.z - line))
    def comb(P, N, q):                                          # from the crown down, over the brow up and to his left
        d = P - [-.005, 1.88, .005]; d[:, 1] -= .02; front = (ease(P[:, 2], .05, .09) * ease(P[:, 1], 1.79, 1.83))[:, None]; return d / np.linalg.norm(d, axis=1, keepdims=True) * (1 - front) + front * np.array([.45, .25, 1.0]) + q * [.28, .16, .28]
    h2 = np.maximum(h, s.z - line); s.locks('hair', h2, 420, comb, 5.0, .40, 3, off=-.18, curl=.16, tip=1.3)
    out['hair'] = s; return out


def feet(s, toe, heel_z, toe_z, ball, heel, heel_x, ankle, sole):
    """a pair of boots' feet: heel, instep and toe, on a flat sole"""
    L = toe_z - heel_z; f = None
    for c, r in (((toe, 3.6, toe_z - 7.6), (ball, 3.9, 7.6)), ((heel_x, 4.6, heel_z + heel + .6), (heel, 5.6, heel + .6))):
        for q in (1, -1): b = s.ball((q * c[0], c[1], c[2]), r); f = b if f is None else both(f, b, .03)
    for q in (1, -1): f = both(f, s.rod([(q * heel_x, ankle, heel_z + 5.6, 4.6), (q * (heel_x + toe) / 2, 6.3, heel_z + L * .45, 4.5), (q * toe, 3.6, heel_z + L * .72, 3.9)], .02), .03)
    s.put('foot', np.maximum(f, .012 - s.y)); s.put('sole', np.maximum(np.maximum(f - .0045, s.y - sole / 100), .0 - s.y))


# ------------------------------------------------------------------ the wizard
def wizard():
    Z = lambda rows: [(y, c, w, -f - 1, -b - 1) for y, c, w, f, b in rows]; out = {}        # his side drawing looks the other way
    s = Layer((-.34, 0, -.25), (.34, 1.58, .245)); s.box((-34, 20, -25), (34, 158, 24.5))
    robe = Z([(157, 0, 7, -7, 6), (152, 0, 13, -10, 9), (146, 0, 17, -14.5, 11), (140, 0, 18, -16.4, 12), (130, 0, 17.4, -18.5, 12.7), (121, 0, 17.9, -19, 12.5), (116.5, 0, 17.2, -18.4, 11.6), (111, 0, 16.7, -17.8, 11), (106.5, .2, 17.6, -18.3, 11.4), (100, .2, 19.4, -18.7, 13.5), (85, 0, 22.5, -19, 15.6), (65, 0, 25.3, -19.9, 17), (45, 0, 27.9, -20.8, 18.9), (30, 0, 29.9, -21.7, 20.4), (20, 0, 30.6, -22, 20.9)])
    f = s.loft(robe, 2.35, wave=folds(8, .055, 108, 28, 8)); low = .214 + .04 * ease(s.ax, .17, .30); s.put('robe', shell(s, np.maximum(f, low - s.y), .9, 100)); h = shell(s, np.maximum(f - .003, low - .001 - s.y), 1.3, 100); s.put('hem', np.maximum(h, s.y - low - .058))
    st = np.maximum(np.maximum(f - .0035, np.abs(s.ax - .083) - .014), np.maximum(-s.z, low - s.y)); s.put('stole', np.maximum(st, s.y - 1.46))
    s.put('belt', s.between(f - .010, 107.6, 113.8)); drop = np.maximum(np.maximum(f - .019, np.abs(s.x - .146 - .01 * (s.y - 1.0)) - .027), np.maximum(-s.z, np.maximum(.755 + np.abs(s.x - .146) * .9 - s.y, s.y - 1.136))); s.put('strap', drop)
    s.box((-8, 102, 10), (22, 116, 24.5)); s.put('buckle', np.maximum(s.slab((.4, 109, 18.7), (4.5, 4.5, 1.0), .5), -s.slab((.4, 109, 19.6), (3.2, 3.2, 4), .3))); s.put('buckle', s.rod([(-4, 109.5, 19.5, .45), (1, 109.4, 19.5, .4)])); s.put('buckle', s.ball((14.8, 100.5, 17.0), (2.4, 2.4, 1.5))) if False else None
    s.box((8, 96, 8), (22, 106, 24.5)); s.put('stud', s.ball((15.0, 100.3, 17.2), (2.5, 2.6, 1.7)))
    s.box((-30, 0, -14), (30, 95, 24)); s.put('hose', np.maximum(s.rod([(10, 92, -1, 7.5), (13, 50, -1, 6.4), (15, 22, -1, 5.6)]), np.minimum(s.ax, 9))); s.put('hose', s.rod([(-10, 92, -1, 7.5), (-13, 50, -1, 6.4), (-15, 22, -1, 5.6)]))
    bt = s.loft(Z([(36, 14.5, 6.3, -7, 7.2), (22, 14.8, 6.0, -7.2, 7), (17, 15.0, 5.9, -7.4, 6.6), (13.5, 15.2, 6.3, -7.8, 6.8), (10, 15.4, 5.8, -8, 6.4), (6, 15.6, 5.4, -8, 6.3)]), 2.1, True); s.put('boot', s.between(bt, 6, 35) + .0022 * np.sin(s.y * 190 + 2 * np.sin(s.x * 40)) * ease(s.y, .11, .14)); s.put('bootstrap', s.between(bt - .005, 9.6, 12))
    feet(s, 18.9, -7.4, 21.0, 6.0, 4.9, 15.5, 10, 1.9); out['core'] = s
    s = Layer((-.43, .86, -.14), (.43, 1.56, .17)); s.box((-43, 86, -14), (43, 156, 17))
    slv = Z([(151, 17, 6.5, -6, 7), (146, 19.6, 7.6, -7.5, 9), (140, 21.4, 7.2, -8.6, 9.5), (130, 24, 6.9, -9, 9), (120, 26.3, 7.4, -9.5, 8.2), (110, 28.4, 8.3, -11.4, 7.2), (100, 30.4, 9.2, -14.6, 6.2), (90, 31.8, 9.7, -16.2, 5.6), (84, 32, 9.8, -16.6, 5.4)]); f = s.loft(slv, 2.1, True); end = .937 + .47 * (s.ax - .31) + .22 * (s.z - .04); t = s.y - end
    inner = np.maximum(f + .008, s.y - 1.16); s.put('sleeve', np.maximum(np.maximum(s.between(f, 86, 148.5), -t), -inner)); s.put('cuffband', np.maximum(np.maximum(np.maximum(f - .0035, -t), t - .047), -inner + .002))
    for q in (1, -1): s.put('wrist', s.rod([(q * 27, 112, 4, 5), (q * 28.6, 92.5, 6.6, 3.9)]))
    out['arms'] = s
    s = Layer((-.31, 1.31, -.235), (.31, 1.64, .165)); s.box((-31, 134, -23), (31, 162, 16.5))
    cp = Z([(157.5, 0, 10, -5, 9), (155.5, 0, 16, -8, 11), (153, 0, 22, -10.6, 12.8), (149.5, 0, 27.4, -12.8, 13.4), (146, 0, 29.4, -14.2, 13.8), (142, 0, 30, -15, 14)]); m = s.loft(cp, 2.2, wave=lambda a, y: .010 * np.sin(11 * a + .7) * ease(-y, -1.53, -1.44)); rim = np.interp(s.ax, [0, .09, .17, .24, .29], [1.475, 1.468, 1.431, 1.432, 1.447]).astype(np.float32); b_ = ease(-s.z, -.03, .05); rim = rim * (1 - b_) + 1.425 * b_; op = np.maximum(s.ax - .086, .03 - s.z)
    s.put('cape', np.maximum(np.maximum(shell(s, m, .9, 159), rim - s.y), -op)); s.put('capeband', np.maximum(np.maximum(shell(s, m - .003, 1.2, 159), np.maximum(rim - .001 - s.y, s.y - rim - .027)), -op))
    s.box((-26, 131, -23.5), (26, 164, 12)); bag = Z([(158.6, 0, 14.5, -2, 15), (157.4, 0, 16.6, -2, 17.6), (155.5, 0, 20, -2, 17), (152.5, 0, 20.6, 0, 17.4), (149, 0, 17.5, 3, 18.8), (145.5, 0, 15, 5, 20.2), (141, 0, 12.5, 7, 20), (137.5, 0, 8.6, 9, 18.8), (135.2, 0, 4.5, 11.5, 17.4), (133.8, 0, .8, 14, 15.2)]); 
    f = None
    for w, r in ((0, 1.9), (1, 1.9), (2, 1.6)):
        for q in (1, -1):
            g = s.rod([(q * a, b, c, e) for a, b, c, e in [(7.6 + w * 2.2, 148.9 + w * .5, 11.2 - w * 1.2, 1.2), (11.6 + w * 2.7, 152.2 - w * .5, 7.2 - w, r), (14.4 + w * 2.8, 155.6 - w * 1.9, 1, r), (14.0 + w * 3.2, 157.2 - w * 2.6, -7, r), (8 + w * 2, 157.6 - w * 3.3, -14.0 - w, r), (0, 157.6 - w * 3.8, -15.6 - w * 1.4, r)]], .03); f = g if f is None else both(f, g, .016)
    s.put('hood', np.maximum(both(f, s.loft(bag, 2.15), .022), -s.ball((0, 161.5, -3), (13, 8.0, 11.0))))
    s.box((-12, 143, 6), (12, 150, 16.5)); [s.put('brooch', s.ball((q * 9.2, 146.4, 12.8), (1.5, 1.6, 1.4))) for q in (1, -1)]; out['drape'] = s
    s = Layer((-.215, 1.66, -.16), (.215, 2.0, .255), .0022); s.box((-21.5, 166, -16), (21.5, 200, 25.5)); base = 1.7425 + .295 * (s.z - .05); d = np.sqrt((s.x / .203) ** 2 + ((s.z - .05) / .197) ** 2); up = s.y - base - .012 * np.sin(np.arctan2(s.x, s.z) * 2 + 1.57) * ease(d, .5, 1)
    s.put('brim', np.maximum((d - 1) * .19, np.abs(up) - .0048)); cone = s.loft(Z([(170, 0, 9.6, -15.6, 5.2), (176, 0, 9.5, -15.4, 5.1), (180, 0, 9.0, -14.6, 5.0), (185, 0, 7.5, -11.6, 4.8), (190, 0, 5.8, -7.4, 4.9), (194, 0, 3.9, -3, 5.2), (197, 0, 2.3, .4, 5.2), (198.8, 0, .8, 3, 4.8)]), 2.05); s.put('hat', np.maximum(np.maximum(cone, -up), -np.maximum(cone + .012, up - .03))); s.put('hatband', np.maximum(cone - .0045, np.abs(up - .047) - .0085)); s.put('hatbuckle', s.ball((0, 182.3, 13.0), (1.8, 1.8, 1.1))); out['hat'] = s
    s = Layer((-.155, 1.30, -.14), (.155, 1.80, .23), .0021); s.box((-15, 155, -14), (15, 180, 10)); hr = s.loft(Z([(175.5, 0, 9, -9, 5), (171, 0, 11, -8, 7.4), (168, 0, 12, -7, 8.6), (165, -.2, 12.9, -6, 10), (161, -.3, 12.9, -5, 11.4), (157, 0, 11.6, -4, 10.6), (155, 0, 10, -3, 9)]), 2.1, wave=lambda a, y: .035 * np.sin(17 * a + 2 * np.sin(y * 40))); s.put('hair', np.maximum(np.maximum(hr, s.y - 1.738 - .295 * (s.z - .05)), s.z - np.interp(s.y, [1.60, 1.66, 1.70, 1.73, 1.75], [.02, .03, .035, .085, .095]).astype(np.float32)))
    fall = lambda P, N, q: np.array([0, -1, 0]) + q * [.14, .05, .14]
    s.locks('hair', np.maximum(hr, s.z - np.interp(s.y, [1.60, 1.66, 1.70, 1.73, 1.75], [.02, .03, .035, .085, .095]).astype(np.float32)), 200, fall, 10, .55, 4, off=-.25, curl=.45, tip=.9, keep=lambda P: P[:, 1] < 1.705 + .295 * (P[:, 2] - .05))
    s.box((-15, 127, 0), (15, 171, 23)); R = Z([(168, 0, 4.6, -16.3, -9), (166, 0, 7.4, -17.2, -7), (163, 0, 9.5, -17.2, -6.5), (160, 0, 10.5, -18.6, -7.5), (156, 0, 10.4, -20.4, -10), (152, .1, 9.9, -21.5, -12.5), (148, .2, 8.6, -22.6, -15), (144, .6, 6.8, -22.8, -16.6), (140, 1.1, 4.6, -22, -17.4), (136.5, 1.0, 2.6, -20.9, -17.8), (133, .2, .5, -19.8, -18.6)]); b = s.loft(R, 2.1, wave=lambda a, y: .05 * np.sin(13 * a + 2.2 * np.sin(y * 45)))
    cheek = np.maximum(s.y - np.interp(s.ax, [0, .02, .045, .07, .09], [1.672, 1.668, 1.652, 1.672, 1.70]).astype(np.float32), -9); s.put('beard', np.maximum(np.maximum(b, cheek), -s.ball((0, 163.5, 17.5), (2.6, .75, 3.4))))
    for q in (1, -1):                                           # moustache, side locks and brows
        s.put('beard', s.rod([(q * .9, 166.1, 16.6, .9), (q * 3.4, 165.7, 16.4, 1.25), (q * 5.8, 163.4, 15.6, 1.2), (q * 7.2, 160, 15.8, .9), (q * 7.8, 156.5, 16.6, .25)], .006))
    s.locks('beard', np.maximum(b, cheek), 420, lambda P, N, q: np.stack([-P[:, 0] * 3.0, -np.ones(len(P)), 0 * P[:, 0]], 1) + q * [.16, .05, .1], 10, .42, 6, off=-.2, curl=.5, tip=1.2, keep=lambda P: (P[:, 2] > .05) & ((P[:, 1] < 1.625) | (np.abs(P[:, 0]) > .05)) & (P[:, 1] < 1.69))
    s.box((-10, 171, 8), (10, 179, 20)); [s.put('brow', s.rod([(q * 1.7, 174.3, 15.3, .42), (q * 3.7, 175.1, 15.2, .55), (q * 5.6, 175.2, 14.1, .5), (q * 7.4, 174.0, 12.6, .2)], .004)) for q in (1, -1)]
    out['hair'] = s; return out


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
