"""The ogre's shape, measured off his drawings (art/ogre/front, side, back.jpg), and his club.

Signed distances (rounded cones, ellipsoids and measured slices melted together), meshed by marching cubes. Units: he stands
2.2 tall here, feet on y = 0, facing +z, his left is +x; the game scales him up. `body(p)` and `club(p)` give one distance per
material, in the order of MATS and CLUB; the surface is the nearest of them, and that one names the material.
"""
import numpy as np
from scipy import ndimage as nd
from numba import njit, prange
from skimage import measure

MATS = ['skin', 'mouth', 'eye', 'bone', 'leather', 'fur', 'iron', 'bracer']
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


def loft(p, rows, sharp=2.2):
    """oval slices read off the drawings: (height, middle, half width, front, back)"""
    r = np.array(sorted(rows), np.float32); h = np.linspace(r[0, 0], r[-1, 0], 500); t = [nd.gaussian_filter1d(np.interp(h, r[:, 0], r[:, k]), 9, mode='nearest') for k in range(1, 5)]
    x, y, z = p.T; cx, w, f, b = (np.interp(y, h, a).astype(np.float32) for a in t); d = np.maximum((f - b) / 2, .002); R = (np.abs((x - cx) / w) ** sharp + np.abs((z - (f + b) / 2) / d) ** sharp) ** (1 / sharp)
    return np.maximum((R - 1) * np.minimum(w, d) * .9, np.maximum(h[0] - y, y - h[-1]))


def around(rows, y, a, sharp=2.2):
    """the point of such a loft at this height and angle (0 = ahead, towards his left)"""
    r = np.array(sorted(rows)); cx, w, f, b = (np.interp(y, r[:, 0], r[:, k]) for k in range(1, 5)); s, c = np.sin(a), np.cos(a); return np.array([cx + w * np.sign(s) * abs(s) ** (2 / sharp), y, (f + b) / 2 + (f - b) / 2 * np.sign(c) * abs(c) ** (2 / sharp)])


@njit(parallel=True, cache=True)
def _tufts(p, a, b, r):
    out = np.full(len(p), 9., np.float32)
    for i in prange(len(p)):
        for k in range(len(a)):
            d0, d1, d2 = b[k, 0] - a[k, 0], b[k, 1] - a[k, 1], b[k, 2] - a[k, 2]; q0, q1, q2 = p[i, 0] - a[k, 0], p[i, 1] - a[k, 1], p[i, 2] - a[k, 2]; t = (q0 * d0 + q1 * d1 + q2 * d2) / (d0 * d0 + d1 * d1 + d2 * d2); t = min(1., max(0., t)); rad = r[k] * (1 - .88 * t) * min(1., .55 + 1.8 * t)
            e = ((q0 - t * d0) ** 2 + (q1 - t * d1) ** 2 + (q2 - t * d2) ** 2) ** .5 - rad
            if e < out[i]: out[i] = e
    return out


def fur_tufts():
    """tapering tufts of fur: (roots, tips, thickness) of those on the kilt, and of those on his left bracer and boot"""
    g = np.random.default_rng(5); K, S = [], []
    for i in range(190):
        a = g.uniform(-np.pi, np.pi); y = g.uniform(.50, .92) if i > 60 else g.uniform(.50, .66); o = around(KILT, y, a, 2.25); h = float(hem_(o[None])[0]); l = g.uniform(.09, .16); m = around(KILT, max(y - l, h - .035), a + g.uniform(-.10, .10), 2.25)
        if y - h > .03: K.append((o * [.985, 1, .985], m + np.array([np.sin(a), 0, np.cos(a)]) * g.uniform(.004, .026), g.uniform(.014, .024)))
    for i in range(64): a = i * 2.399; y = 1.185 + g.uniform(-.02, .02); o = around(RUFF, y, a); d = np.array([np.sin(a), g.uniform(-.5, 1.0), np.cos(a)]); S.append((o, o + d * g.uniform(.018, .034), g.uniform(.011, .016)))
    for i in range(110): a = i * 2.399; y = g.uniform(.325, .425); o = around(BOOT, y, a); d = np.array([.7 * np.sin(a), g.uniform(-1.3, -.2) if y < .40 else g.uniform(-.4, .8), .7 * np.cos(a)]); S.append((o * [1, 1, 1], o + d * g.uniform(.022, .042), g.uniform(.013, .020)))
    return [tuple(np.array([t[k] for t in T], np.float32) for k in range(3)) for T in (K, S)]


def hem_(p):
    """the kilt's lower edge: a long point before and behind, notches beside it where his thighs show"""
    x = np.abs(p[:, 0]); ahead = p[:, 2] > 0; return .545 + .125 * np.exp(-((x - .215) / .065) ** 2) * (np.abs(p[:, 2]) > .12) - np.where(ahead, .165, .080) * np.exp(-(x / .115) ** 2)

KILT = [(1.04, 0, .374, .370, -.290), (.95, 0, .378, .360, -.295), (.84, 0, .396, .352, -.300), (.72, 0, .412, .355, -.305), (.58, 0, .420, .350, -.305), (.36, 0, .42, .345, -.30), (.10, 0, .42, .345, -.30)]
RUFF = [(1.26, .545, .143, .09, -.225), (1.17, .558, .141, .105, -.215), (1.08, .570, .136, .110, -.178), (.98, .580, .127, .116, -.140), (.90, .588, .122, .113, -.110), (.82, .594, .124, .11, -.105)]
BOOT = [(.50, .262, .172, .150, -.180), (.43, .262, .180, .158, -.195), (.36, .266, .178, .148, -.205), (.28, .276, .160, .115, -.20), (.24, .28, .146, .10, -.195)]


def line(p, pts):
    """how far from a path"""
    return chain(p, pts, [0] * len(pts))


# ---- the joints, in the drawn pose
SH, EL, WR = (0.43, 1.67, -0.065), (0.525, 1.245, -0.085), (0.590, 0.872, 0.025)
HIP, KN, AN = (0.22, 0.84, -0.02), (0.240, 0.47, 0.0), (0.285, 0.13, -0.035)
JOINTS = {'Body': (0, 0.95, 0), 'Chest': (0, 1.32, -0.05), 'Belly': (0, 1.18, 0.05), 'Head': (0, 1.84, 0.0), 'Jaw': (0, 1.945, 0.10),
          'ShoulderL': SH, 'ElbowL': EL, 'HandL': WR, 'ShoulderR': (-SH[0], *SH[1:]), 'ElbowR': (-EL[0], *EL[1:]), 'HandR': (-WR[0], *WR[1:]),
          'HipL': HIP, 'KneeL': KN, 'AnkleL': AN, 'HipR': (-HIP[0], *HIP[1:]), 'KneeR': (-KN[0], *KN[1:]), 'AnkleR': (-AN[0], *AN[1:])}
MOUTH = 1.915                                                # the line between his lips
lips = lambda x: MOUTH - 1.3 * np.maximum(np.abs(x) - .03, 0) ** 1.5
EYE = (.071, 2.027, .236, .0265)
TRUNK = [(1.80, 0, .20, .12, -.27), (1.72, 0, .33, .20, -.315), (1.64, 0, .37, .255, -.335), (1.56, 0, .36, .285, -.335), (1.46, 0, .335, .29, -.315), (1.38, 0, .325, .338, -.282), (1.30, 0, .335, .398, -.262), (1.22, 0, .350, .436, -.250), (1.15, 0, .355, .442, -.250),
         (1.08, 0, .352, .412, -.258), (1.02, 0, .348, .355, -.27), (.95, 0, .345, .31, -.275), (.80, 0, .33, .27, -.26), (.68, 0, .26, .18, -.2)]
ARM = [(1.72, .36, .10, .06, -.18), (1.62, .415, .112, .095, -.215), (1.50, .458, .124, .107, -.238), (1.38, .482, .128, .09, -.245), (1.28, .505, .125, .06, -.240), (1.20, .535, .125, .06, -.215), (1.08, .562, .120, .085, -.165), (.95, .585, .108, .100, -.100), (.86, .592, .092, .095, -.070), (.82, .594, .08, .085, -.05)]
LEG = [(.95, .17, .16, .18, -.2), (.80, .205, .165, .17, -.19), (.62, .232, .150, .155, -.165), (.53, .238, .142, .150, -.150), (.46, .240, .136, .148, -.140), (.36, .258, .140, .11, -.165), (.26, .277, .140, .09, -.18), (.18, .284, .134, .095, -.185), (.10, .287, .125, .11, -.18)]


def head(q):
    x, y, z = q.T
    s = ell(q, (0, 2.035, 0.100), (0.137, 0.165, 0.172))                                # the skull
    s = smin(s, ell(q, (0, 1.915, 0.155), (0.156, 0.135, 0.150)), 0.06)                 # jaws
    s = smin(s, ell(q, (0, 1.935, 0.235), (0.118, 0.075, 0.085)), 0.04)                 # the muzzle
    s = smin(s, ell(q, (0, 1.835, 0.235), (0.112, 0.062, 0.088)), 0.035)                # the chin
    s = smin(s, chain(q, [(0, 2.050, 0.262), (0.040, 2.053, 0.274), (0.085, 2.066, 0.256), (0.125, 2.048, 0.192)], [0.022, 0.031, 0.033, 0.022]), 0.022)   # the brow, low in the middle
    s = smin(s, ell(q, (0.100, 1.975, 0.205), (0.048, 0.036, 0.045)), 0.03)             # cheekbones
    s = smin(s, cap(q, (0, 2.035, 0.262), (0, 1.992, 0.292), 0.018, 0.026), 0.02)       # a short broad nose
    s = smin(s, ell(q, (0.030, 1.984, 0.283), (0.024, 0.020, 0.026)), 0.012)
    s = smax(s, -ell(q, (0.019, 1.972, 0.312), (0.011, 0.010, 0.016)), 0.008)
    s = smax(s, -ell(q, (0.071, 2.025, 0.268), (0.029, 0.0115, 0.030)), 0.010)           # eye sockets
    s = smin(s, chain(q, [(0.040, 2.008, 0.262), (0.072, 2.002, 0.258), (0.104, 2.014, 0.225)], [0.009, 0.012, 0.008]), 0.012)   # bags under them
    s = smin(s, chain(q, [(0, MOUTH + .015, 0.312), (0.05, MOUTH + .012, 0.302), (0.098, MOUTH - .012, 0.262)], [0.015, 0.014, 0.010]), 0.016)             # lips
    s = smin(s, chain(q, [(0, MOUTH - .017, 0.318), (0.05, MOUTH - .020, 0.306), (0.098, MOUTH - .040, 0.262)], [0.016, 0.015, 0.010]), 0.016)
    mid = lips(x); slot = np.maximum(np.maximum(np.abs(y - mid) - .0045, x - .088), .18 - z); s = smax(s, -slot, 0.006)
    s = smin(s, ell(q, (0, 1.795, 0.165), (0.150, 0.055, 0.120)), 0.05)                 # his double chin
    u, w = V(.42, .90, -.10), V(.52, -.30, -.80); u /= np.linalg.norm(u); w -= u * (u @ w); w /= np.linalg.norm(w); n = np.cross(u, w); c = q - V(.172, 2.003, .098); a, b, d = c @ u, c @ w, c @ n   # pointed ears
    hw = np.interp(a, [-.075, -.05, -.01, .03, .06, .082], [.014, .036, .050, .046, .028, .005]).astype(np.float32); cup = d - 5.0 * b * b + .006
    e = smax(np.abs(cup) - .0085, np.maximum(np.abs(b) - hw, np.abs(a) - .082), .008); return smin(s, e, 0.016), slot


def tusks(p):
    q = p.copy(); q[:, 0] = np.abs(q[:, 0]); return chain(q, [(.101, 1.866, .262), (.101, 1.890, .297), (.097, 1.915, .318), (.092, 1.940, .322)], [.018, .0205, .0155, .004], .010)[:, None]


def body(p):
    q = p.copy(); q[:, 0] = np.abs(q[:, 0]); x, y, z = q.T; n1 = noise(p, 5.0); n2 = noise(p + 3.1, 14.0); streak = noise(p * V(1, .22, 1) + 1.7, 30.0)
    # ---- the trunk, slice by slice, a sagging chest on it, and the neck
    t = loft(q, TRUNK, 2.15); t = smin(t, ell(q, (0.155, 1.505, 0.185), (0.165, 0.110, 0.125)), 0.035); t = smax(t, -ell(q, (0, 1.155, .445), (.016, .013, .035)), .014)
    t = smin(t, ell(q, (.215, 1.60, -.20), (.15, .17, .12)), .06); t = t + .012 * np.exp(-(x / .022) ** 2) * (z < -.1) * np.clip((1.75 - y) / .2, 0, 1)
    t = smin(t, chain(q, [(0, 1.66, -.13), (0, 1.80, -.085), (0, 1.94, .01)], [.200, .172, .128]), .05); t = smin(t, cap(q, (.06, 1.80, -.08), (.34, 1.70, -.07), .125, .12), .06)
    # ---- arms and legs
    a = loft(q, ARM, 2.05); a = smin(a, ball(q, (.385, 1.655, -.065), .125), .05); a = smin(a, ball(q, (.535, 1.25, -.205), .045), .03); s = smin(t, a, .03)
    l = loft(q, LEG, 2.05); l = smin(l, ell(q, (.240, .475, .115), (.075, .07, .05)), .03)
    f = ell(q, (.318, .062, .080), (.150, .078, .165)); f = smin(f, ell(q, (.287, .075, -.085), (.115, .09, .105)), .05); toes = [(.226, .232, .050), (.302, .246, .037), (.361, .232, .034), (.411, .206, .032), (.452, .168, .029)]
    for tx, tz, r in toes: f = smin(f, ell(q, (tx, r * .82, tz), (r * .92, r * .90, r * 1.35)), .012)
    l = np.maximum(smin(l, f, .05), .004 - y); legs = l; s = smin(s, l, .05); hd, slot = head(q); s = smin(s, hd, .035)
    calm = np.clip(ball(q, (0, 1.95, .26), .13) / .1, 0, 1); s = s - .003 * n1 * calm - .0035 * np.clip(noise(p + 9.7, 17.0) - .5, 0, 1) * 2 * calm
    # ---- eyes, mouth, tusks
    eye = ball(q, EYE[:3], EYE[3]); mouth = np.where((np.abs(slot) < .004) & (z < .298 - .45 * x), s - .002, 9)
    bone = np.full(len(p), 9, np.float32)                       # his tusks are a shape of their own, so they can leave the upper lip
    # ---- belt under the belly, buckles, the fur kilt
    hips = loft(q, [(1.14, 0, .360, .385, -.285), (1.04, 0, .376, .375, -.300), (.95, 0, .380, .362, -.305), (.86, 0, .378, .345, -.305), (.76, 0, .375, .335, -.30)], 2.25); tilt = y - (.962 - .20 * z); belt = smax(np.abs(hips - .002) - .016, np.abs(tilt) - .060, .012)
    belt = np.minimum(belt, smax(np.abs(hips - .012) - .010, np.minimum(np.abs(tilt - .052), np.abs(tilt + .052)) - .009, .006))
    flap = smax(np.abs(loft(p, KILT, 2.25) - .016) - .010, np.maximum(np.abs(p[:, 0] + .272 - .04 * (y - .8)) - .032, np.maximum(.655 + 2.0 * np.maximum(np.abs(p[:, 0] + .28) - .012, 0) - y, y - .95)), .006); belt = np.minimum(belt, np.where(z > 0, flap, 9))
    k = loft(q, KILT, 2.25); th = np.arctan2(p[:, 0], p[:, 2]); drop = np.clip(.95 - y, 0, 1); saw = np.abs((th * 15 / np.pi + .35 * n1) % 1 - .5) * 2; saw2 = np.abs((th * 37 / np.pi + 1.1 * n1) % 1 - .5) * 2
    hem = hem_(p) + .055 * (saw - .5) + .030 * (saw2 - .5); fold = .018 * np.sin(th * 9 + 2 * np.sin(2 * th)) * np.clip(drop * 4, 0, 1)
    fur = smax(smax(np.abs(k + .008 - fold - .009 * streak - .007 * n2) - .020, (hem - y) * .7, .02), tilt - .01, .02)
    tuft = np.abs(loft(q, [(1.16, 0, .368, .36, -.290), (1.05, 0, .368, .36, -.290), (.95, 0, .366, .36, -.290)], 2.25)) - .016; fur = np.minimum(fur, smax(tuft, np.abs(tilt - .065 - .016 * noise(p, 22)) - .022, .012))
    # ---- bracers with their ruffs; boots of fur
    fa = V(*WR) - V(*EL); ta = (q - V(*EL)) @ fa / (fa @ fa); bl = loft(q, RUFF, 2.1); cut = y + .10 * (z + .05)
    brace = smax(np.abs(bl) - .012, np.abs(cut - 1.035) - .150, .008); lip = np.minimum(smax(np.abs(bl - .006) - .013, np.abs(cut - .898) - .014, .008), smax(np.abs(bl - .006) - .011, np.abs(cut - 1.045) - .010, .008)); studs = 9 * np.ones(len(p), np.float32)
    for i in range(24):                                          # rivets in two rows round each
        an = i % 12 * np.pi / 6 + (i // 12) * .26; h = (1.10, .965)[i // 12]; c = V(.575 + .012 * (h < 1) + np.cos(an) * np.interp(h, [.965, 1.10], [.133, .147]), h, np.interp(h, [.965, 1.10], [-.010, -.042]) + np.sin(an) * np.interp(h, [.965, 1.10], [.132, .155])); studs = np.minimum(studs, ball(q, c, .0125))
    ruff = smax(np.abs(bl - .014 - .014 * streak - .009 * n2) - .020, np.abs(cut - 1.190 - .02 * noise(p, 18)) - .045, .03); fur = np.minimum(fur, ruff); fur = np.minimum(fur, smax(_tufts(p, *TUFTS[0]), tilt + .045, .01)); fur = np.minimum(fur, _tufts(q, *TUFTS[1]))
    boot = loft(q, BOOT, 2.1); fluff = smax(boot + .006 - .020 * streak - .012 * n2, np.abs(y - .375 - .022 * noise(p, 16)) - .070, .035); fur = np.minimum(fur, fluff)
    wrap = np.minimum(smax(legs - .013, np.abs(y - .262) - .052, .01), smax(legs - .020, np.abs(y - .222 - .03 * z) - .013, .008))
    # ---- iron shoulders and the straps that hold them
    pc = V(.300, 1.585, -.055); pr = V(.270, .285, .226); pe = ell(q, pc, pr); dz = np.abs(z - pc[2]); low = np.maximum(1.700 - .66 * (x - .28), 1.575) + .9 * np.maximum(dz - .10, 0) ** 1.3; edge = np.maximum(low - y, .272 + .10 * (1.88 - y) - x)
    plate = smax(np.abs(pe) - .011, edge, .008); rim = smax(np.abs(pe - .004) - .017, np.abs(edge + .010) - .012, .008); plate = np.minimum(plate, rim)
    for a_, b_ in ((.25, -.9), (.25, -.3), (.25, .3), (.25, .9), (.75, -.75), (.75, 0), (.75, .75), (1.15, -.5), (1.15, .5)):
        d = V(np.sin(a_ + .35) * np.cos(b_), np.cos(a_ + .35), np.sin(a_ + .35) * np.sin(b_)); studs = np.minimum(studs, ball(q, pc + d * pr * 1.03, .0145))
    skin = smin(t, a, .03); near = np.abs(skin - .007) - .012; front = [(0, 1.600, .30), (.075, 1.612, .30), (.17, 1.665, .25), (.27, 1.735, .14), (.32, 1.80, .0)]; back = [(.34, 1.80, -.10), (.28, 1.775, -.26), (.14, 1.738, -.34), (0, 1.700, -.36)]; down = [(0, 1.700, -.36), (.13, 1.56, -.34), (.24, 1.41, -.28), (.305, 1.26, -.20), (.315, 1.12, -.20), (.32, 1.0, -.22)]
    strap = np.minimum.reduce([smax(near, line(q, w) - .030, .006) for w in (front, back, down)])
    iron = np.minimum.reduce([plate, studs, smax(np.abs(np.hypot(x / 1.25, y - 1.600) - .034) - .008, np.abs(t - .016) - .010, .006) + (z < 0) * 9, smax(np.abs(np.maximum(np.abs(x + y - 1.700), np.abs(x - y + 1.700)) - .046) - .010, np.abs(t - .018) - .010, .006) + (z > 0) * 9])
    tag = smax(np.abs(t - .012) - .008, np.maximum(x - .030 * np.clip((y - 1.47) / .05, 0, 1), np.maximum(y - 1.565, 1.472 - y)), .004) + (z < 0) * 9; strap = np.minimum(strap, tag)
    for c, w, h, s_ in ((0, .112, .070, 1), (0, .096, .070, -1)):       # the great buckles, before and behind
        bx, by = np.abs(x - c), np.abs(tilt); r = np.hypot(np.maximum(bx - w + .035, 0), np.maximum(by - h + .035, 0)) - .035 + np.minimum(np.maximum(bx - w + .035, by - h + .035), 0); iron = np.minimum(iron, smax(np.abs(r + .012) - .013, np.abs(hips - .030) - .014, .006) + (z * s_ < 0) * 9)
        iron = np.minimum(iron, smax(np.abs(hips - .034) - .009, np.maximum(by - .010, bx - w + .01), .006) + (z * s_ < 0) * 9)
    leather = np.minimum.reduce([belt, strap, wrap, lip]); return np.stack([s, mouth, eye, bone, leather, fur, iron, brace], 1).astype(np.float32)


TUFTS = fur_tufts()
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


BOX = (-0.80, -0.03, -0.46), (0.80, 2.26, 0.50)
CLUB_BOX = (-0.42, -0.42, -0.36), (0.42, 0.42, 1.62)
