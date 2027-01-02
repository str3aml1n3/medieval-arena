"""The shapes of the goblin, the cave elf and the skeleton, measured off their drawings (art/<who>, made by foe_sheets.py).

Every limb is a stack of oval slices: how wide each one is comes row by row from the outline of the front drawing, how deep from
the side drawing. Only what one picture can't tell (an arm in front of the body, the curve of an ear) is given as points read off
the grid. build_foe.py then presses in the relief that the depth of the drawings shows, and paints them on.
Metres, soles at 0, facing +z, the creature's left is +x. `SHAPES[who]()` returns a description: see `goblin`.
"""
import pathlib, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from matplotlib.path import Path as Lasso
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ogre_shape import smin, smax, ell, ball, cap, chain, noise, mesh, V
from foe_sheets import SHEET, PX, HALF, ABOVE
ART = pathlib.Path(__file__).resolve().parent.parent / 'art'
ease = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


class Drawn:
    """the outlines of a creature's three drawings"""
    def __init__(self, who):
        self.px, self.half, self.top = PX[who], HALF * SHEET[who][3], SHEET[who][3] + ABOVE; self.mask = {v: np.asarray(Image.open(ART / who / f'{v}-mask.png')) for v in ('front', 'side', 'back')}

    def span(self, view, lasso, soft=.004):
        """-> heights, and the first and last drawn point of each row inside the lasso (cm)"""
        m = self.mask[view]; L = np.array(lasso, float) / 100; h, w = m.shape; y = self.top - np.arange(h) * self.px; x = np.arange(w) * self.px - self.half; X, Y = np.meshgrid(x, y)
        m = m & Lasso(L).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(h, w); on = m.sum(1) > 2; a = np.where(on, x[np.argmax(m, 1)], np.nan); b = np.where(on, x[w - 1 - np.argmax(m[:, ::-1], 1)], np.nan)
        i = np.flatnonzero(on)[::-1]; y, a, b = y[i], a[i], b[i]; g = soft / self.px; f = lambda t: nd.gaussian_filter1d(nd.median_filter(t, int(g * 3) | 1, mode='nearest'), g, mode='nearest'); return y, f(a), f(b)

    def both(self, lasso, soft=.004):
        """a limb of the front drawing, his left and right one averaged"""
        y, a, b = self.span('front', lasso, soft); y2, a2, b2 = self.span('front', [(-x, h) for x, h in lasso], soft); return y, (a - np.interp(y, y2, b2)) / 2, (b - np.interp(y, y2, a2)) / 2


class Loft:
    """oval slices: x from `wide` (heights, from, to), z from `deep` (the same, or a table in cm: height, back, front)"""
    def __init__(self, wide, deep, sharp=2.15, y=None, mid=False):
        tab = lambda t: t if isinstance(t, tuple) else (lambda r: (r[:, 0], r[:, 1], r[:, 2]))(np.array(sorted(t), float) / 100)
        wide, deep = tab(wide), tab(deep); lo, hi = (max(wide[0].min(), deep[0].min()), min(wide[0].max(), deep[0].max())) if y is None else (y[0] / 100, y[1] / 100); self.y = np.linspace(lo, hi, 400); g = lambda t, k: nd.gaussian_filter1d(np.interp(self.y, t[0], t[k]), 4, mode='nearest')
        self.a, self.b, self.z0, self.z1, self.sharp = g(wide, 1), g(wide, 2), g(deep, 1), g(deep, 2), sharp
        if mid: w = (self.b - self.a) / 2; self.a, self.b = -w, w

    def __call__(self, p, grow=0.):
        x, y, z = p.T; a, b, c, d = (np.interp(y, self.y, t).astype(np.float32) for t in (self.a, self.b, self.z0, self.z1)); w, t = np.maximum((b - a) / 2 + grow, .002), np.maximum((d - c) / 2 + grow, .002); n = self.sharp
        R = (np.abs((x - (a + b) / 2) / w) ** n + np.abs((z - (c + d) / 2) / t) ** n) ** (1 / n); return np.maximum((R - 1) * np.minimum(w, t) * .92, np.maximum(self.y[0] - y, y - self.y[-1]))


def leaf(q, c, u, w, half, widths, cup, thick):
    """a pointed ear: a curved leaf round c, u towards its tip, w across it, `widths` its half width along the way"""
    u = V(*u); u /= np.linalg.norm(u); w = V(*w); w -= u * (u @ w); w /= np.linalg.norm(w); n = np.cross(u, w); d = q - V(*c); a, b, h = d @ u, d @ w, d @ n; hw = np.interp(a / half, np.linspace(-1, 1, len(widths)), widths).astype(np.float32)
    return smax(np.abs(h - cup * b * b) - thick, np.maximum(np.abs(b) - hw, np.abs(a) - half), .006)


flip = lambda p: p * V(-1, 1, 1)
mirror = lambda J: J | {k[:-1] + 'R': (-v[0], v[1], v[2]) for k, v in J.items() if k.endswith('L')}


def fist(who, size, flesh, wrist=.7, most=2600):
    """MakeHuman's left hand closed round a handle -> points, triangles and the handle's middle, in the hand's own frame"""
    def make():
        import cast_hand, fast_simplification; v, q = cast_hand.hand(who, flesh=flesh); f = np.concatenate([q[:, :3], q[:, [0, 2, 3]]]).astype(np.int32)
        if len(f) > most: v, f = fast_simplification.simplify(v.astype(np.float32), f, target_count=most, agg=3)
        k = 1 - (1 - wrist) * ease(-.02, .012, v[:, 1]); v = v * np.stack([k, k * 0 + 1, k], 1); return v * size, f, cast_hand.GRIP * size
    return make


# ------------------------------------------------------------------ the goblin
def goblin():
    """-> mats, the names of its materials; body(p), one distance for each; box; joints, in the drawn pose; eyes (x, y, z, radius); hand: where the fists go"""
    D = Drawn('goblin'); side = lambda l, s=.004: D.span('side', l, s)
    trunk = Loft([(104.5, -5, 5), (103, -8.5, 8.5), (100.5, -12, 12), (97, -14.6, 14.6), (92, -14, 14), (85, -13.6, 13.6), (76, -13.7, 13.7), (71, -13.6, 13.6), (69, -12.2, 12.2), (64, -12.4, 12.4), (56, -12.4, 12.4), (48, -11, 11), (42, -9, 9)],
                 [(104.5, -8.5, 0), (103, -10.5, .5), (100.5, -11, 3), (97, -11.2, 6), (92, -11, 9.6), (88, -10.8, 10.6), (80, -10.8, 11), (74, -10.8, 12.8), (69, -10, 14.6), (65, -9.3, 14.2), (61, -9.2, 12), (54, -9.2, 10.5), (48, -8, 9), (42, -5, 7)], 2.35)
    arm = Loft(D.both([(13.2, 96), (17, 97.5), (20, 88), (30, 72), (30, 54), (19, 54), (20, 62), (15.8, 74), (13.9, 81)]), [(96, -5.5, 3.6), (90, -6.8, 3.4), (85, -7.6, 1.6), (80, -8.4, .8), (76, -9.6, 0), (73, -9.9, 0), (69, -9.2, .6), (64, -7, 1.8), (59, -4.4, 3), (55, -3.2, 4), (50, -2.5, 4)], 2.05, y=(55.5, 96))
    leg = Loft(D.both([(5, 50), (14.4, 50), (17, 30), (15, 9), (6, 9)]), [(50, -3.5, 7), (42, -2, 7.2), (36, -.9, 7), (32, -1.6, 6.8), (29, -3.6, 5.8), (26, -5, 4), (21, -5, 2.2), (15, -4.8, 1.2), (11, -6, 2.4), (8.5, -6.8, 4)], 2.05, y=(8, 50))
    head = Loft(D.both([(-.1, 126), (9.4, 126), (9.4, 106), (5.6, 103), (2.5, 100.3), (-.1, 100.3)]), side([(-2.6, 126), (20.2, 126), (20.2, 114.5), (18.4, 113.2), (18.2, 110), (18.8, 107.6), (19.8, 106), (19.8, 101), (14, 99.8), (5.5, 101.5), (3.5, 104), (-1, 108)]), 2.25, mid=False)
    head.a = -head.b                                         # `both` measured one half of it
    kilt = Loft([(66, -13, 13), (60, -13.6, 13.6), (52, -14.4, 14.4), (45, -15, 15), (30, -15.4, 15.4)], [(66, -9.6, 13.4), (60, -9.8, 12.6), (52, -9.7, 11.6), (44, -9.7, 11.2), (30, -9.9, 11.6)], 2.4)
    mats = ['skin', 'kilt', 'rope', 'iron', 'pouch', 'claw']; toes = [(.093, .130, .0165), (.128, .162, .0185), (.163, .150, .0170), (.190, .118, .0145)]

    def body(p):
        q = p.copy(); q[:, 0] = np.abs(q[:, 0]); x, y, z = q.T; t = trunk(p); t = smin(t, chain(q, [(0, .94, -.035), (0, 1.02, .005), (0, 1.09, .045)], [.060, .048, .050]), .05); a = arm(q); a = smin(a, ball(q, (.142, .922, -.012), .043), .03); s = smin(t, a, .012); l = leg(q)
        f = ell(q, (.118, .030, .040), (.038, .034, .085)); f = smin(f, ell(q, (.103, .038, -.040), (.034, .040, .042)), .03); f = smin(f, cap(q, (.103, .09, -.018), (.118, .045, .05), .034, .026), .03); c = np.full(len(p), 9, np.float32)
        for tx, tz, r in toes: f = smin(f, chain(q, [(.085 + (tx - .085) * .62, .034, .065), (tx - .002, .034, tz - .018), (tx, .020, tz)], [r * 1.1, r, r * .82], .008), .012); c = np.minimum(c, chain(q, [(tx, .024, tz + .006), (tx + .002, .016, tz + .022), (tx + .002, .005, tz + .032)], [r * .62, r * .42, .002]))
        l = np.maximum(smin(l, f, .035), .002 - y); s = smin(s, l, .03)
        # the head: brow, cheekbones, the long hooked nose, the grin, the ears
        h = smin(head(p), ell(q, (0, 1.163, .078), (.092, .087, .104)), .01); jaw = np.clip((1.10 - y) / .09, 0, 1) * np.clip(z / .19, 0, 1); h = h + jaw * .9 * np.maximum(x - .050, 0)
        h = smin(h, chain(q, [(0, 1.160, .183), (.030, 1.165, .188), (.062, 1.177, .170), (.085, 1.160, .125)], [.012, .016, .017, .010]), .014); h = smin(h, ell(q, (.064, 1.118, .152), (.028, .020, .026)), .018)
        h = smax(h, -ell(q, (.0475, 1.1435, .196), (.0225, .0150, .024)), .007); h = smin(h, chain(q, [(0, 1.148, .165), (0, 1.128, .190), (0, 1.113, .218), (0, 1.086, .243), (0, 1.050, .254), (0, 1.018, .250)], [.016, .024, .0235, .0185, .0125, .0030], .01), .012)
        h = smin(h, ell(q, (.020, 1.121, .196), (.014, .013, .018)), .008); h = smax(h, -ell(q, (.0125, 1.122, .222), (.006, .009, .014)), .005)
        grin = y - (1.058 + 1.4 * np.maximum(x - .01, 0) ** 1.6); h = h + .006 * np.exp(-(grin / .012) ** 2) * (z > .09) * np.clip((.066 - x) / .01, 0, 1); h = smin(h, ell(q, (0, 1.022, .172), (.036, .020, .024)), .016)
        e = leaf(q, (.1285, 1.134, .006), (.57, .55, -.61), (.10, -.87, -.43), .068, [.018, .034, .038, .034, .025, .014, .001], 5.5, .0052); h = smin(h, e, .012); s = smin(s, h, .030); s = s - .0016 * noise(p, 26.) * (y > .05)
        # kilt, ropes, buckle, pouch, cuffs
        th = np.arctan2(p[:, 0], p[:, 2]); k = kilt(p); saw = np.abs((th * 13 / np.pi + .4 * noise(p, 9.)) % 1 - .5) * 2; saw2 = np.abs((th * 31 / np.pi) % 1 - .5) * 2; hem = .455 - np.where(z > 0, .085, .075) * np.exp(-(p[:, 0] / .055) ** 2) + .022 * np.exp(-((x - .088) / .03) ** 2) + .030 * (saw - .5) + .014 * (saw2 - .5)
        fold = .006 * np.sin(th * 7 + 1.3) * np.clip((.60 - y) * 6, 0, 1); cloth = smax(smax(np.abs(k + .004 - fold) - .0055, (hem - y) * .8, .006), y - .655, .008)
        band = k - .002; rope = np.full(len(p), 9, np.float32)
        for h0, dip, r in ((.652, .030, .0115), (.622, .020, .0105)): u = y - (h0 - dip * np.clip(z / .13, 0, 1) ** 2); rope = np.minimum(rope, np.hypot(band, u) - r - .0016 * np.sin(th * 46 + u * 300))
        bx, by, bz = p[:, 0] - .014, y - .602, z - .128; rr = np.hypot(bx, by); iron = np.minimum(np.hypot(rr - .026, bz) - .0085, ell(p, (.014, .602, .130), (.015, .015, .012)))
        o = np.abs(p - V(-.143, .573, -.012)) - V(.022, .056, .044); pouch = np.linalg.norm(np.maximum(o + .012, 0), axis=1) + np.minimum(o.max(1) + .012, 0) - .012
        return np.stack([s, cloth, rope, iron, pouch, c], 1).astype(np.float32)

    def wrong(mat, c, p, M):
        r, g, b = np.maximum(c, .01).T; lum = c.mean(1); is_ = lambda *a: np.isin(mat, [M[k] for k in a]); return is_('kilt', 'rope', 'pouch') & (g > r * .93) | is_('claw') & (lum > .4) | is_('skin') & (np.abs(p[:, 0]) > .15) & (p[:, 1] > .62) & (p[:, 1] < .9) & (r > g * 1.02) & (lum < .27) | is_('iron') & (r > 1.5 * b) | is_('skin') & (c.max(1) - c.min(1) < .075) & (lum > .2)

    def finish(c, mat, p, M):
        r, g, b = np.maximum(c, .01).T; hide = (p[:, 1] > .68) & (p[:, 1] < 1.03) & (r > g * 1.0) & (c.mean(1) < .33); rough = np.select([mat == M['iron'], mat == M['claw'], np.isin(mat, [M['kilt'], M['pouch']]) | hide, mat == M['rope']], [.45, .35, .62, .95], .56); return rough, np.where(mat == M['iron'], .8, 0.)

    J = mirror({'Body': (0, .64, 0), 'Chest': (0, .80, -.02), 'Head': (0, 1.05, .035), 'ShoulderL': (.145, .925, -.012), 'ElbowL': (.215, .735, -.046), 'HandL': (.248, .572, .004), 'HipL': (.085, .56, .01), 'KneeL': (.103, .31, .020), 'AnkleL': (.103, .085, -.022)})
    return dict(who='goblin', mats=mats, body=body, box=((-.33, -.01, -.16), (.33, 1.28, .29)), joints=J, eyes=(.0475, 1.1425, .1665, .0175), pupils=True, kilt=('kilt',), belt=('rope', 'iron', 'pouch'), step=.0032, wrong=wrong, finish=finish,
                head=(0, 1.11, .08, .17, 1.2), heads=dict(front=-.1986, side=-.0961, back=-.1973), limbs=dict(trunk=trunk, arm=lambda q: np.minimum(arm(q), ball(q, (.142, .922, -.012), .043)), leg=leg), arm_low=.66, arm_x=.17, neck=(.99, 1.05, .25),
                hidden=[(-4, 58), (5, 58), (9, 50), (8, 36), (-4, 36)], hidden_x=.145, skip=[('side', [(-5, 119), (1, 118), (6.5, 114), (6, 108), (3, 105.5), (-5, 109)], lambda p: np.abs(p[:, 0]) < .098)], fist=fist('archer', .98, .0105, .72), patch=('front', 18.7, 71.5, 4.5, 1.05))


# ------------------------------------------------------------------ the cave elf
def elf():
    import cast_head
    D = Drawn('elf'); both, side = D.both, lambda l, s=.004: D.span('side', l, s); sym = lambda rows: [(y, -w, w) for y, w in rows]
    trunk = Loft(sym([(147, 6), (146, 6.6), (143, 12), (138, 14), (130, 12.5), (125, 11.5), (120, 10.5), (115, 9.6), (110, 10), (105, 12.5), (100, 15.3), (95, 16.6), (88, 16.5), (80, 15)]),
                 [(147, -7, 4), (146, -8, 5), (140, -9.5, 6.5), (135, -10, 8.5), (130, -9, 10.5), (127, -9, 11), (123, -8, 11.6), (118, -7, 11.8), (113, -6.5, 12), (108, -7.5, 12.4), (104, -9, 12.6), (100, -10.3, 12), (95, -12, 10.5), (88, -12, 9.5), (80, -10, 9)], 2.3)
    arm = Loft([(141, 9, 17), (136, 11.5, 18.5), (128, 12.2, 19), (120, 12.5, 19.5), (115, 14, 21.3), (110, 15.6, 22.8), (106, 17, 24.8), (100, 19, 26), (95, 20.5, 26.3), (90, 22, 27), (85.5, 22.4, 27.4)],
               [(141, -8, 2), (125, -9.5, 2), (115, -9.5, 1), (110, -10, 1.5), (105, -9.5, 2.5), (100, -7, 3), (95, -4.8, 3.5), (90, -3.2, 4), (85.5, -2.2, 4.3)], 2.1)
    pad = Loft([(146.9, 11.2, 11.8), (146.2, 10.4, 12.9), (143, 9.6, 16), (140, 9.8, 19), (136, 10.5, 21), (132, 11.5, 20.8), (128, 12, 20.6), (124.5, 12.6, 19.8)], [(146.9, -3.5, -2), (146.2, -6, .6), (143, -10, 3), (138, -11.8, 5), (133, -11.5, 5), (128, -10, 3.6), (124.5, -9.6, 2.6)], 2.2)
    leg = Loft([(86, 1.5, 16.5), (80, 2, 16.6), (70, 3.5, 17), (60, 5, 17.5), (50, 6.5, 18), (42, 7.5, 18.8), (38, 7.2, 19.4), (30, 9, 19), (20, 12.2, 19), (10, 12.9, 19.8), (5, 12.9, 20)], [(86, -11, 9.5), (80, -10, 9.5), (70, -9, 9), (60, -8.5, 8), (52, -8.5, 6.5), (45, -10, 4), (38, -10.5, 3.5), (30, -8.8, 3), (20, -7.5, 1.8), (10, -7.6, 2.5), (5, -8, 3.5)], 2.1)
    coat = Loft(sym([(106, 13), (100, 16.8), (97, 17.5), (90, 18), (80, 18.5), (70, 19.5), (60, 20.5), (50, 21.5), (43, 22.5), (34, 23.4)]), [(106, -8.5, 8), (100, -10.5, 9), (95, -12.8, 10), (90, -13.5, 10), (80, -14, 10), (70, -14.5, 10), (60, -15, 10), (50, -16, 10), (34, -17, 10)], 2.3)
    hair = Loft(sym([(174.2, 2), (173.4, 4.6), (172, 6.4), (169, 8.1), (165, 9.0), (161, 9.0), (157, 8.3), (153, 6.4), (150, 4)]), [(174.2, -3.5, 3), (173.4, -6, 6.5), (172, -8.3, 9), (170, -10, 10.6), (168.5, -10.8, 11.0), (167, -11.2, 10.9), (165, -11.6, 10.7), (160, -12, 10), (155, -11.3, 9), (151, -9.4, 5), (150, -8, 2)], 2.0)
    hv, hq, _ = cast_head.head('elf'); hf = np.concatenate([hq[:, :3], hq[:, [0, 2, 3]]]); t = ease(1.525, 1.495, hv[:, 1]); hv = hv.copy(); hv[:, 0] = hv[:, 0] * (1 - t) + np.clip(hv[:, 0], -.046, .046) * t; hv[:, 2] = hv[:, 2] * (1 - t) + np.clip(hv[:, 2], -.055, .035) * t
    mats = ['leather', 'coat', 'tabard', 'hair', 'metal', 'belt', 'boot', 'face']

    def body(p):
        q = p.copy(); q[:, 0] = np.abs(q[:, 0]); x, y, z = q.T; none = np.full(len(p), 9, np.float32)
        s = smin(trunk(p), ell(q, (.060, 1.285, .066), (.062, .060, .066)), .022); sleeve = arm(q); s = smin(s, sleeve, .010); l = leg(q); s = smin(s, smax(l, .40 - y, .004), .02)
        # the collar: a cone open in front
        r = np.hypot(x / 1.0, (z + .010 + (y - 1.45) * .10) / 1.06); up = (y - 1.44) / .075; col = np.abs(r - (.056 + .012 * up)) - .0035; top = 1.512 - .012 * np.clip(z / .06, -1, 1); col = smax(smax(col, y - top, .004), 1.425 - y, .004); col = np.maximum(col, np.where(z > 0, (.006 + .020 * np.clip(up, 0, 1)) - x, -1)); s = np.minimum(s, col)
        # boots
        b = l - .0045 + np.where(y > .405, 0, .002); foot = ell(q, (.172, .035, .070), (.042, .052, .092)); foot = smin(foot, ell(q, (.163, .055, -.030), (.038, .065, .052)), .03); b = smin(smax(b, y - .425, .004), foot, .03); rim = smax(l - .0085, np.abs(y - .405) - .014, .004); b = np.minimum(b, rim); b = np.maximum(b, .001 - y)
        # shoulder plates, four lames each hanging over the next, and bracers
        step = np.interp(y, [1.245, 1.272, 1.2725, 1.305, 1.3055, 1.340, 1.3405, 1.46], [.0065, 0, .0065, 0, .0065, .0, .004, .002]); m = pad(q) - step; m = smax(m, -(pad(q) + .010), .002) * (y < 1.30) + m * (y >= 1.30); m = np.maximum(m, np.where(y < 1.30, np.minimum(1.245 - y, 0), -9))
        brace = smax(sleeve - .0045 - .004 * ease(1.05, 1.10, y) - .005 * ease(.895, .860, y), np.maximum(y - 1.095 - .25 * np.clip(x - .195, -.03, .03), .857 - y), .003); m = np.minimum(m, brace)
        # the spider on her belt
        sp = smin(ell(q, (0, 1.018, .142), (.019, .024, .012)), ell(q, (0, 1.048, .142), (.011, .011, .009)), .004)
        for a, c in (((.030, 1.062, .146), (.024, 1.088, .138)), ((.038, 1.045, .144), (.047, 1.062, .132)), ((.038, 1.012, .144), (.047, .990, .132)), ((.028, .998, .146), (.030, .965, .138))): sp = np.minimum(sp, chain(q, [(.010, (a[1] + 1.03) / 2, .142), a, c], [.0042, .0036, .0018]))
        m = np.minimum(m, sp)
        # belts: one round her waist, one lower on the hips
        t_ = trunk(p); w1 = np.abs(y - (1.045 - .03 * np.clip(z / .12, -1, 1))) - .021; w2 = np.abs(y - (1.01 - .33 * x * (z > 0) - .05 * (z <= 0))) - .019; be = np.minimum(smax(t_ - .009, w1, .004), smax(t_ - .012, w2, .004)); be = np.minimum(be, smax(np.abs(ell(q, (.168, .975, .035), (.016, .036, .036))) - .004, -9 + 0 * x, .001))
        # coat behind and beside her, tabard in front
        th = np.arctan2(p[:, 0], -p[:, 2]); k = coat(p) + .004 * np.sin(th * 9) * np.clip((.95 - y) * 2, 0, 1); hem = .375 + .085 * ease(.0, .20, x) - .02 * ease(.17, .24, x); edge = np.interp(y, [.35, .6, .9, 1.05], [.050, .035, .020, .0]); slit = np.where(z < 0, .030 * np.clip((.86 - y) / .5, 0, 1) - x + .0005, -9); cloth = np.maximum.reduce([np.abs(k) - .0042, hem - y, y - 1.03, z - edge, slit])
        zf = np.interp(y, [.42, .6, .8, .95, 1.03], [.122, .124, .128, .131, .130]); ta = np.maximum.reduce([np.abs(z - (zf - 1.9 * x * x)) - .0045, x - .074, (.428 + .5 * x) - y, y - 1.03])
        # hair: drawn back from a peak on her forehead into one braid
        line = np.interp(y, [1.50, 1.52, 1.56, 1.60, 1.63, 1.66, 1.672, 1.684, 1.70], [-.02, -.010, .008, .018, .033, .060, .088, .125, .2]); h = np.maximum(hair(p) + .013 * ease(-.045, .0, z - line), z - line - .03 * np.exp(-(x / .012) ** 2) * (y > 1.655)); h = smax(h, -ell(q, (.104, 1.602, -.022), (.036, .052, .042)), .006); h = h - .0007 * np.sin(np.arctan2(p[:, 0], y - 1.56) * 30 + 9 * noise(p, 14.))
        u = (1.60 - y) / .120; wide = np.interp(y, [1.20, 1.26, 1.33, 1.45, 1.58], [.006, .012, .019, .024, .028]); zz = np.interp(y, [1.10, 1.17, 1.25, 1.32, 1.40, 1.48, 1.56, 1.60], [-.138, -.146, -.150, -.143, -.124, -.131, -.118, -.108]); br = none
        for phase in (0, 1/3, 2/3): a = (u + phase) * 2 * np.pi; cx, cz = wide * .62 * np.sin(a), wide * .42 * np.sin(2 * a); br = np.minimum(br, np.hypot(p[:, 0] - cx, p[:, 2] - zz - cz) - wide * .62)
        br = smax(br * .72, np.maximum(y - 1.60, 1.235 - y), .006); tail = chain(p, [(0, 1.25, -.150), (0, 1.19, -.148), (0, 1.10, -.138)], [.010, .013, .002]); h = smin(h, np.minimum(br, tail), .006); h = np.minimum(h, chain(q, [(.072, 1.655, .052), (.0745, 1.60, .046), (.071, 1.55, .046), (.069, 1.495, .052)], [.007, .006, .004, .0012]))
        return np.stack([s, cloth, ta, h, m, be, b, none], 1).astype(np.float32)

    def wrong(mat, c, p, M):
        r, g, b = np.maximum(c, .01).T; lum = c.mean(1); is_ = lambda *a: np.isin(mat, [M[k] for k in a]); purple = (b > g * 1.22) & (r > g * 1.02); return is_('face') & ((lum > .52) & ~purple | (lum > .3) & (b < r * .98)) & ((np.abs(p[:, 0]) > .055) | (p[:, 1] > 1.66)) | is_('hair') & ((lum < .34) | purple) | is_('coat') & ~(b > g * 1.12) | is_('leather', 'boot') & (p[:, 1] < 1.0) & purple | is_('metal', 'leather') & (lum > .55) & (p[:, 1] > 1.3) & (np.abs(p[:, 0]) < .06)

    def finish(c, mat, p, M):
        is_ = lambda *a: np.isin(mat, [M[k] for k in a]); return np.select([is_('metal'), is_('coat', 'tabard'), is_('hair'), is_('face'), is_('hand')], [.36, .72, .50, .48, .5], .46), np.where(is_('metal'), .75, 0.)

    def fix(W, p, mat, M, k):
        h = mat == M['hair']; W[h] = 0; a, b = ease(1.56, 1.49, p[:, 1]), ease(1.44, 1.34, p[:, 1]); tail = p[:, 2] < -.085; a, b = a * tail, b * tail; W[h, k['Head']] = (1 - a)[h]; W[h, k['Braid']] = (a * (1 - b))[h]; W[h, k['Braid2']] = (a * b)[h]
        m = (mat == M['metal']) & (p[:, 1] > 1.2); W[m] = 0; W[m, np.where(p[m, 0] > 0, k['ShoulderL'], k['ShoulderR'])] = .8; W[m, k['Chest']] = .2; return W, np.where(h | m, 1., 0)

    def touch(c, p, n, mat, M):                                 # thin strands caught the colour of her cheek
        h = mat == M['hair']; r, g, b = c.T; bad = h & ((b > g * 1.13) & (r > g * 1.04) | (c.mean(1) < .25)); l = np.clip(c.mean(1), .42, .6); c = np.where(bad[:, None], l[:, None] * V(1.0, .985, 1.02), c); lip = (mat == M['face']) & (np.abs(p[:, 0]) < .030) & (p[:, 1] > 1.530) & (p[:, 1] < 1.552) & (c.mean(1) > .30); return np.where(lip[:, None], V(.27, .17, .22), c)

    J = mirror({'Body': (0, 1.00, 0), 'Chest': (0, 1.18, -.01), 'Head': (0, 1.53, -.005), 'ShoulderL': (.145, 1.375, -.030), 'ElbowL': (.186, 1.105, -.042), 'HandL': (.249, .862, .010), 'HipL': (.090, .92, 0), 'KneeL': (.122, .50, -.015), 'AnkleL': (.155, .10, -.030)}) | {'Braid': (0, 1.53, -.125), 'Braid2': (0, 1.38, -.125)}
    return dict(who='elf', mats=mats, body=body, box=((-.33, -.01, -.20), (.33, 1.78, .20)), joints=J, more=['Braid', 'Braid2'], parent=dict(Braid='Head', Braid2='Braid'), eyes=(.0312, 1.6057, .0735, .0150), kilt=('coat', 'tabard'), belt=('belt',), step=.0036, wrong=wrong, finish=finish, fix=fix, touch=touch, bright=2.5, hard=('boot',), triangles=30000,
                extra=[dict(v=hv, f=hf, mat='face', kind='head')], head=(0, 1.63, 0, .15, .8), heads=dict(front=-.1684, side=-.1833, back=-.1695), limbs=dict(trunk=trunk, arm=lambda q: np.minimum(arm(q), pad(q)), leg=leg), arm_low=1.02, arm_x=.185, neck=(1.49, 1.55, 0), press=.0035, limit=.007,
                hidden=[(-3.5, 87), (6.5, 87), (6.5, 72), (-3.5, 72)], hidden_x=.23, skip=[('side', [(-6, 165.5), (-3, 163.5), (2.5, 160.5), (2.5, 156), (-.5, 155.5), (-3.5, 159)], lambda p: np.abs(p[:, 0]) < .078)], fist=fist('elf', .96, .0085, .8), patch=('side', .6, 81, 3.0, 1.25))


# ------------------------------------------------------------------ the skeleton
def bones(size=1.02):
    """a fist of bones: one for each of the real hand's, thick at the ends, closed round the same handle"""
    def make():
        import cast_hand; from ogre_shape import mesh as march; B = cast_hand.hand('archer', bones_only=True); fan = {}
        for n in range(1, 6): h = B[f'finger{n}-1.L'][0]; fan[n] = h
        def one(p, a, b, r): a, b = np.array(a), np.array(b); return np.minimum(cap(p, a, b, r * .62, r * .62), np.minimum(ball(p, a, r), ball(p, b, r * .92)))
        def sdf(p):
            d = np.full(len(p), 9, np.float32)
            for n in range(1, 6):
                r = .0086 if n > 1 else .0092; d = np.minimum(d, one(p, np.array([0, -.014, 0]) + np.array([.0, 0, 1]) * (fan[n][2] * .55) + np.array([1., 0, 0]) * fan[n][0] * .3, fan[n], r)) if n > 1 else d
                for k in range(3): a, b = B[f'finger{n}-{k + 1}.L']; d = np.minimum(d, one(p, a, b, r * (1 - .10 * k)))
            for z in (-.016, 0, .016): d = np.minimum(d, ball(p, (0, -.008, z), .0115)); d = np.minimum(d, ball(p, (.002, .008, z * .8), .0105))
            return np.minimum(d, cap(p, (0, .0, 0), (0, .05, 0), .012, .015))[:, None]
        import fast_simplification; v, f, _ = march(sdf, (-.10, -.14, -.08), (.06, .06, .09), .0016); v, f = fast_simplification.simplify(v, f, target_count=3200, agg=4); return v * size, f.astype(np.int32), cast_hand.GRIP * size
    return make


def skeleton():
    D = Drawn('skeleton'); sym = lambda rows: [(y, -w, w) for y, w in rows]; PXS = PX['skeleton']
    trunk = Loft(sym([(156, 9.5), (154, 11), (148, 16), (140, 16.5), (130, 16), (120, 15.5), (113, 15), (105, 15.5), (100, 16.5), (92, 17)]), [(156, -10, 5), (153, -14.5, 8), (148, -14.5, 10.5), (143, -14, 12), (138, -14, 14), (132, -13.5, 15.3), (125, -12, 15), (118, -9.8, 14.5), (112, -8.5, 14.5), (108, -9, 15), (103, -10, 14.5), (92, -12, 14)], 2.35)
    pad = Loft([(157, 16, 16.8), (156.2, 15, 18.2), (153, 13.6, 21.5), (150, 13.4, 25), (146, 14.2, 28.5), (142, 16, 29), (136, 18, 30), (131, 19, 30), (128, 20, 29.5)], [(157, -2, 0), (156.2, -5, 3), (153, -9.5, 7), (149, -12.3, 9.5), (144, -13.5, 11), (138, -12.5, 10.5), (133, -10, 9), (128, -8.6, 8)], 2.2)
    kilt = Loft(sym([(106, 15.8), (105, 16.5), (100, 17.5), (90, 20.5), (80, 22.5), (70, 24), (60, 24.5), (50, 24.8), (38, 25)]), [(106, -9.2, 15), (105, -9.5, 15.5), (90, -14, 16), (80, -14.5, 17), (70, -14.8, 17), (50, -15.5, 17.5), (38, -15.5, 17.5)], 2.3)
    shell = Loft(sym([(186.1, .6), (185.7, 2.4), (185, 4.3), (183, 6.5), (181, 8), (178, 9.2), (175, 10), (172, 10.3), (165, 10), (162, 10.8), (160, 11.7), (157, 12)]), [(186.1, 2, 4.5), (185.7, .6, 6), (184, -3.5, 10), (182, -5.5, 12.5), (180, -7, 14), (177, -8.2, 15.5), (175, -8.5, 16), (170, -8.2, 16), (168, -7.5, 16), (166, -7.8, 15.5), (164, -9.5, 15), (162.5, -11.8, 14.5), (157, -12.5, 14)], 2.15)
    # the ribs, as drawn: wherever the drawing has bone on the chest, bone stands out of the mail
    def bony(view, box):
        im = np.asarray(Image.open(ART / 'skeleton' / f'{view}.jpg').convert('RGB')).astype(np.float32) / 255; r, g, b = nd.gaussian_filter(im, (1, 1, 0)).transpose(2, 0, 1); h, w = r.shape; y = D.top - np.arange(h) * PXS; x = np.arange(w) * PXS - D.half; X, Y = np.meshgrid(x, y); m = (g > .36) & (r - b > .13) & (r < g * 1.45) & Lasso(np.array(box) / 100).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(h, w); lab, n = nd.label(m); m = np.isin(lab, 1 + np.flatnonzero(np.bincount(lab.ravel())[1:] > 90)); m = nd.binary_closing(m, iterations=2); d = nd.gaussian_filter((nd.distance_transform_edt(~m) - nd.distance_transform_edt(m)) * PXS, 1.2)
        return lambda a, b_: nd.map_coordinates(d.astype(np.float32), [(D.top - b_) / PXS, (a + D.half) / PXS], order=1, mode='nearest')
    front, flank = bony('front', [(-14.5, 143), (14.5, 143), (15.5, 113), (-15.5, 113)]), bony('side', [(3.5, 146), (16, 142), (17.5, 112), (-1, 112), (1.5, 128)])
    mats = ['bone', 'jaw', 'iron', 'plate', 'mail', 'leather', 'kilt']

    def limb(q): return np.minimum(chain(q, [(.200, 1.46, -.010), (.290, 1.15, -.015), (.342, .93, .055)], [.034, .034, .030]), pad(q))

    def body(p):
        q = p.copy(); q[:, 0] = np.abs(q[:, 0]); x, y, z = q.T; t = trunk(p)
        mail = smax(t, -ell(p, (0, 1.575, -.005), (.072, .085, .062)), .006); sl = np.maximum(pad(q) + .004, 1.285 + .006 * np.abs((np.arctan2(x - .25, z) * 9) % 2 - 1) - y); mail = smin(mail, sl, .006); mail = smin(mail, smax(np.abs(np.hypot(x / 1.12, (z + .020) / .95) - .088 - .25 * (1.555 - y)) - .006, np.abs(y - 1.553 + .18 * np.clip(z + .02, 0, 1)) - .026, .004), .01)
        # ribs
        dr = np.where(z * 1.0 > x * .95 - .01, front(p[:, 0], y), flank(z, y)) + np.where((y > 1.45) | (y < 1.11) | (z < .0), .05, 0); R = .0095; h = np.sqrt(np.maximum(R * R - np.maximum(R + np.minimum(dr, 0), 0) ** 2, 0)); b = np.maximum(t - h * 1.15, dr)
        # spine
        for k in range(5): a = k / 4; c = (0, 1.47 + .125 * a, -.020 + .05 * a); b = np.minimum(b, ell(p, c, (.0225, .0125, .0225))); b = np.minimum(b, chain(q, [c, (.036, c[1] - .004, c[2] - .012)], [.010, .007])); b = np.minimum(b, chain(p, [c, (0, c[1] - .008, c[2] - .044)], [.009, .006]))
        # skull
        k = ell(q, (0, 1.765, .030), (.076, .078, .098)); k = smin(k, ell(q, (0, 1.675, .085), (.058, .062, .066)), .02); k = smin(k, chain(q, [(0, 1.722, .148), (.030, 1.724, .146), (.062, 1.716, .118)], [.011, .011, .010]), .012); k = smin(k, chain(q, [(.032, 1.667, .136), (.058, 1.678, .118), (.073, 1.682, .070), (.072, 1.685, .03)], [.011, .0115, .008, .006]), .010); k = smin(k, ell(q, (0, 1.640, .108), (.034, .022, .042)), .012); k = smin(k, chain(q, [(.0, 1.705, .150), (.006, 1.690, .158)], [.0085, .0055]), .008)
        k = smax(k, -ell(q, (.0395, 1.701, .155), (.0245, .0195, .052)), .005); k = smax(k, -ell(q, (.0055, 1.664, .158), (.0085, .0145, .030)), .003); k = smax(k, -ell(q, (.052, 1.640, .100), (.018, .024, .05)), .006); teeth = .0032 * np.abs(np.sin(x * 480)) ** .6
        row = lambda y0, sgn: np.maximum(np.abs(np.hypot(x / .033, np.maximum(z - .080, 0) / .070) - 1) * .035 - .0062 + .0022 - teeth, np.abs(y - y0) - .0085) + (z < .09) * 1.; b = np.minimum(b, np.minimum(k, row(1.626, 1)))
        jaw = smin(chain(q, [(.065, 1.668, .030), (.060, 1.610, .050), (.040, 1.578, .112), (.0, 1.571, .134)], [.009, .0125, .0130, .0150], .01), row(1.6065, -1), .004); jaw = smin(jaw, ell(q, (0, 1.594, .100), (.038, .026, .036)), .014); jaw = smin(jaw, ell(q, (.060, 1.625, .050), (.006, .040, .022)), .010); jaw = np.maximum(jaw, 1.556 - y)
        # arm and leg bones, a little further out than they were first measured
        whole = q; q = q.copy(); q[:, 0] -= np.interp(y, [.0, .06, .12, .5, .8, .9, 1.16, 1.36], [.028, .026, .010, .008, .0, .0, .010, .004])
        b = np.minimum(b, smin(cap(q, (.225, 1.36, -.010), (.287, 1.168, -.015), .0165, .0165), np.minimum(ell(q, (.273, 1.157, -.030), (.022, .024, .022)), ell(q, (.302, 1.160, .004), (.022, .024, .022))), .018)); b = np.minimum(b, smin(chain(q, [(.284, 1.13, -.034), (.300, 1.09, -.022), (.341, .935, .050)], [.0200, .0135, .0120]), ball(q, (.284, 1.135, -.034), .020), .01)); b = np.minimum(b, chain(q, [(.312, 1.128, .004), (.320, 1.08, .014), (.353, .935, .074)], [.0185, .0120, .0135])); b = np.minimum(b, cap(q, (.345, .93, .062), (.345, .875, .075), .020, .016))
        b = np.minimum(b, chain(q, [(.110, .90, .0), (.120, .74, .010), (.134, .57, .016)], [.030, .024, .027])); b = np.minimum(b, smin(ell(q, (.118, .520, .005), (.032, .036, .038)), ell(q, (.166, .520, .005), (.032, .036, .038)), .012)); b = smin(b, ell(q, (.142, .530, .040), (.020, .024, .014)), .004)
        b = np.minimum(b, smin(smin(ell(q, (.142, .462, .002), (.049, .027, .038)), chain(q, [(.142, .44, 0), (.152, .33, -.005), (.166, .19, -.012), (.172, .115, -.014)], [.036, .021, .0195, .025]), .02), ell(q, (.160, .10, -.010), (.026, .028, .032)), .014)); b = np.minimum(b, chain(q, [(.184, .435, -.022), (.186, .30, -.036), (.188, .13, -.032)], [.0125, .0095, .0135]))
        b = np.minimum(b, smin(ell(q, (.172, .045, -.055), (.027, .032, .038)), ell(q, (.170, .066, .010), (.030, .026, .045)), .02))
        for i, (tx, tz) in enumerate(((.140, .158), (.168, .176), (.194, .170), (.219, .155), (.243, .130))): r = .0125 - .001 * i; a0 = (.150 + .010 * i, .058, .030); m1 = (.143 + .020 * i, .030, tz - .060); b = np.minimum(b, np.minimum.reduce([cap(q, a0, m1, r * .8, r * .68), ball(q, m1, r), cap(q, m1, (tx, .024, tz - .022), r * .75, r * .62), ball(q, (tx, .024, tz - .022), r * .86), cap(q, (tx, .024, tz - .022), (tx, .014, tz), r * .7, r * .40)]))
        b = np.maximum(b, .003 - y) - .0008 * noise(p, 40.); q = whole
        # helmet
        sh = shell(p); ir = smax(np.abs(sh + .003) - .0035, (1.602 - .155 * z) - y, .003); face = np.maximum.reduce([x - .080 - .012 * ease(1.67, 1.62, y), y - 1.736, .03 - z]); ir = smax(ir, -face, .003); ir = np.minimum(ir, np.maximum(np.abs(y - 1.752) - .007, np.abs(sh) - .0055)); ir = np.minimum(ir, np.maximum(np.abs(sh) - .0095, np.maximum(x - .009, 1.67 - y - 9 * (z > .1)) + np.where((z > .1) & (y < 1.736), 9, 0)))
        ir = np.minimum(ir, np.maximum.reduce([x - np.interp(y, [1.69, 1.73, 1.78], [.006, .010, .015]), np.abs(z - np.interp(y, [1.688, 1.75, 1.79], [.177, .168, .150])) - .004, 1.688 - y, y - 1.785])); ir = np.minimum(ir, smax(np.abs(y - 1.612 + .155 * z) - .006, np.abs(sh) - .0065, .003) + np.where(-face < 0, 0, 9) * (face < 0))
        # shoulder plates, two lames and a rolled rim, cuffs, buckle
        st = np.interp(y, [1.335, 1.415, 1.4155, 1.56], [.008, .001, .009, .003]); pl = np.maximum(pad(q) - st, 1.335 + .12 * np.maximum(x - .22, 0) * 0 - y); u = unit_(V(.057, -.21, .07)); d = q - V(.342, .913, .065); a = d @ u; rr = np.linalg.norm(d - a[:, None] * u, axis=1); pl = np.minimum(pl, smax(np.abs(rr - .036) - .004, np.abs(a) - .031, .003)); bu = np.maximum(np.abs(p[:, 0] - .008), np.abs(y - 1.075) * 1.0); pl = np.minimum(pl, smax(np.abs(bu - .030) - .0055, np.abs(z - .164) - .006, .003))
        # belts, straps, sandals, kilt
        be = smax(t - .010, np.abs(y - 1.082) - .030, .004); be = np.minimum(be, smax(t - .013, np.abs(y - (1.055 + .30 * (p[:, 0] + .02) * -1)) - .019 + np.where(z < .02, 9, 0), .004)); le = np.minimum(be, smax(np.minimum(np.abs(np.hypot((x - .154) / 1.18, z + .0) - .045) - .005, 9), np.abs(y - .445 + .1 * z) - .014, .003)); le = np.minimum(le, smax(np.abs(np.hypot((x - .183) / 1.02, (z + .008) / 1.15) - .036) - .0055, np.abs(y - .100) - .013, .003)); le = np.minimum(le, np.maximum(ell(q, (.208, .004, .040), (.056, .05, .135)), np.abs(y - .005) - .006)); le = np.minimum(le, cap(p, (-.205, 1.06, .03), (-.215, .93, .02), .017, .016)); le = np.minimum(le, cap(p, (.205, 1.04, .03), (.225, .84, .0), .012, .010))
        th = np.arctan2(p[:, 0], p[:, 2]); saw = np.abs((th * 11 / np.pi + .5 * noise(p, 9.)) % 1 - .5) * 2; saw2 = np.abs((th * 29 / np.pi) % 1 - .5) * 2; hem = np.where(z > 0, .62 - .09 * np.exp(-((p[:, 0] - .0) / .07) ** 2) - .06 * ease(.16, .22, x), .505 + .05 * np.abs(np.sin(p[:, 0] * 22))) + .055 * (saw - .5) + .018 * (saw2 - .5); fold = .006 * np.sin(th * 9 + 1) * np.clip((1.0 - y) * 4, 0, 1); ki = np.maximum(np.abs(kilt(p) + .004 - fold) - .0048, np.maximum((hem - y) * .8, y - 1.06))
        return np.stack([b, jaw, ir, pl, mail, le, ki], 1).astype(np.float32)

    def wrong(mat, c, p, M):
        r, g, b = np.maximum(c, .01).T; lum = c.mean(1); is_ = lambda *a: np.isin(mat, [M[k] for k in a]); bony_ = (r - b > .13) & (g > .36) & (r < g * 1.45); return is_('bone', 'jaw') & ((r - b < .07) | (g < .20) & (p[:, 1] < 1.5) | (r > g * 1.7)) | is_('mail', 'kilt', 'iron', 'plate') & bony_ | is_('leather') & (bony_ | (r < b * 1.08)) | is_('kilt') & (p[:, 2] < -.05) & (r < g * 1.25)

    def finish(c, mat, p, M):
        is_ = lambda *a: np.isin(mat, [M[k] for k in a]); rust = np.clip((c[:, 0] / np.maximum(c[:, 2], .02) - 1.35) * 1.6, 0, 1); return np.select([is_('iron', 'plate'), is_('mail'), is_('bone', 'jaw', 'hand'), is_('leather')], [.34 + .4 * rust, .55, .55, .6], .85), np.select([is_('iron', 'plate'), is_('mail')], [.9 - .7 * rust, .35], 0.)

    def touch(c, p, n, mat, M):                                 # no light gets into the eye sockets and under the helmet
        q = p * V(1, 1, 1); q[:, 0] = np.abs(q[:, 0]); deep = np.minimum(np.linalg.norm((q - V(.0395, 1.701, .125)) / V(.021, .017, .024), axis=1), np.linalg.norm((q - V(.0055, 1.664, .138)) / V(.008, .0125, .018), axis=1)); dark = ease(1.25, .8, deep) * (mat == M['bone']); inner = ((p[:, 1] > 1.57) & (mat == M['iron']) & ((n * (p - V(0, 1.72, .03))).sum(1) < -.01)); return c * (1 - .9 * dark)[:, None] * np.where(inner, .3, 1)[:, None]

    def fix(W, p, mat, M, k):
        left = p[:, 0] > 0; y = p[:, 1]; stiff = np.zeros(len(p)); 
        def set_(g, j, jr=None): W[g] = 0; W[g, np.where(left[g], k[j], k[jr or j])] = 1; stiff[g] = 1
        bone = mat == M['bone']; set_(mat == M['iron'], 'Head'); set_(mat == M['jaw'], 'Jaw'); set_(bone & (y > 1.60), 'Head'); pl = mat == M['plate']; set_(pl & (y > 1.25), 'ShoulderL', 'ShoulderR'); set_(pl & (y < 1.0) & (np.abs(p[:, 0]) > .2), 'ElbowL', 'ElbowR')
        arm = bone & (np.abs(p[:, 0]) > .20) & (y > .7); set_(arm & (y > 1.142), 'ShoulderL', 'ShoulderR'); set_(arm & (y <= 1.142), 'ElbowL', 'ElbowR'); leg = bone & (y < .9) & ~arm; set_(leg & (y > .493), 'HipL', 'HipR'); set_(leg & (y <= .493) & (y > .085), 'KneeL', 'KneeR'); set_(bone & (y <= .085), 'AnkleL', 'AnkleR'); le = mat == M['leather']; set_(le & (y < .5) & (y > .3), 'KneeL', 'KneeR'); set_(le & (y < .2), 'AnkleL', 'AnkleR'); return W, stiff

    J = mirror({'Body': (0, 1.00, 0), 'Chest': (0, 1.18, -.01), 'Head': (0, 1.58, .020), 'ShoulderL': (.200, 1.455, -.010), 'ElbowL': (.300, 1.145, -.014), 'HandL': (.347, .880, .074), 'HipL': (.120, .90, 0), 'KneeL': (.150, .493, .002), 'AnkleL': (.180, .085, -.014)}) | {'Jaw': (0, 1.665, .035)}
    return dict(who='skeleton', mats=mats, body=body, box=((-.40, -.01, -.19), (.40, 1.90, .21)), joints=J, more=['Jaw'], parent=dict(Jaw='Head'), eyes=(.0395, 1.700, .118, .0095), kilt=('kilt',), belt=(), step=.0036, wrong=wrong, finish=finish, touch=touch, fix=fix, triangles=36000, bright=2.1, rounds=5, press=.004, limit=.006, flow=.6,
                head=(0, 1.69, .06, .17, 1.0), heads=dict(front=-.2115, side=-.2080, back=-.2131), limbs=dict(trunk=trunk, arm=limb, leg=lambda q: q[:, 1]), arm_low=1.02, arm_x=.25, neck=(1.50, 1.60, 0),
                hidden=[(3, 88), (18, 88), (19, 68), (3, 68)], hidden_x=.26, fist=bones(), patch=('side', -1.2, 36, 2.6, 1.35))


unit_ = lambda a: a / np.linalg.norm(a)
SHAPES = dict(goblin=goblin, elf=elf, skeleton=skeleton)
