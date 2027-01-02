"""The archer's and the wizard's heads and hands: real anatomy (person.py), pulled onto what the drawings show.

A face is found in the front drawing by 468 numbered points (art/<who>/face.npy, from MediaPipe's face landmarker; `found` in
tools/face_points.py does the same on a plain picture of the base head, so every point is known on both). Front and side
drawing together say where each belongs in space; a smooth warp (thin plate) takes the rest of the head along.

Space: metres, +Y up with the soles at 0, +Z ahead, +X his left.
"""
import pathlib
import numpy as np
from scipy.interpolate import RBFInterpolator
from person import Person
ROOT = pathlib.Path(__file__).resolve().parent.parent
cm = lambda rows: np.array(rows, float) / 100

MACRO = {
    'archer': ({'macrodetails/caucasian-male-young': .9, 'macrodetails/caucasian-male-old': .1, 'macrodetails/universal-male-young-averagemuscle-averageweight': .5, 'macrodetails/universal-male-young-maxmuscle-minweight': .5},
               {'head/head-rectangular': .5, 'nose/nose-hump-incr': .5, 'cheek/cheek-bones-incr': .6, 'chin/chin-width-incr': .3, 'eyebrows/eyebrows-trans-forward': .5}),
    'wizard': ({'macrodetails/caucasian-male-old': 1, 'macrodetails/universal-male-old-averagemuscle-minweight': 1},
               {'nose/nose-hump-incr': 1, 'nose/nose-scale-depth-incr': .8, 'nose/nose-volume-incr': .5, 'nose/nose-point-down': .5, 'cheek/cheek-bones-incr': .6, 'eyes/eye-bag-incr': .8, 'eyebrows/eyebrows-trans-forward': .7, 'head/head-age-incr': .6}),
    'elf': ({'macrodetails/caucasian-female-young': 1, 'macrodetails/universal-female-young-averagemuscle-averageweight': 1},
            {'ears/ear-shape-pointed': 1, 'ears/ear-scale-vert-incr': .8, 'cheek/cheek-bones-incr': .7})}
# measured on the side drawing, in cm: the profile (height, ahead), from the hairline to under the chin; and where the ear, the
# skull (without its hair) and the neck are. ear: outermost, top, lobe; neck: height, ahead, half width, half depth
SEEN = {
    'archer': dict(profile=cm([(187, 9.5), (184, 11.6), (182, 12.6), (180, 13.2), (177.6, 13.8), (176.2, 13.7), (175.2, 13.1), (173, 14.0), (171, 15.0), (170.3, 15.3), (169.6, 14.6), (169.1, 13.9), (168.3, 13.7), (167.5, 13.2), (166.6, 13.1), (165.6, 12.7), (164.3, 13.3), (163, 13.5), (161.6, 13.0), (160.9, 11.6)]),
                   ear=cm([(9.5, 174.2, 2.2), (8.3, 175.9, 3.3), (8.0, 170.2, 4.2)]), top=1.868, back=(-.052, 1.800), side=.078, neck=cm([(163, 2.2, 5.9, 5.4), (157, .6, 6.5, 6.0)])),
    'wizard': dict(profile=cm([(182, 12.5), (179, 14.0), (176, 15.4), (174.3, 15.9), (172.6, 15.0), (171, 16.6), (169, 18.2), (167.4, 18.8), (166.6, 18.5), (166.1, 17.0), (165.6, 15.5), (164.9, 15.3), (164.0, 14.7), (163.2, 14.9), (162.2, 14.0), (160.8, 14.3), (159, 13.8), (157.6, 12.3)]),
                   ear=cm([(10.0, 170, 3.4), (9.4, 172.8, 4.8), (8.6, 166.6, 5.6)]), top=1.825, back=(-.060, 1.745), side=.079, neck=cm([(158, 3.0, 5.4, 5.2), (151, .8, 6.2, 5.8)])),
    'elf': dict(profile=cm([(168.5, 10.5), (167.5, 10.9), (166, 11.0), (164, 10.9), (162.7, 10.9), (161.4, 10.4), (160.5, 10.6), (159.5, 11.2), (158.5, 11.7), (157.6, 12.1), (157, 12.1), (156.6, 11.5), (156.1, 10.8), (155.6, 10.7), (155.1, 10.8), (154.6, 10.3), (154.1, 10.4), (153.6, 10.3), (153.1, 9.8), (152.5, 9.6), (151.8, 9.6), (151.2, 9.4), (150.8, 8.6)]),
                ear=cm([(10.6, 162.6, -4.0), (11.1, 164.2, -5.2), (7.4, 156.8, .6)]), top=1.722, back=(-.092, 1.66), side=.073, neck=cm([(152, 1.6, 4.6, 4.9), (146.5, -.4, 5.0, 5.0)]))}


def head(who):
    """-> points, quads, uv-free; and the eyeballs: points, quads"""
    p = Person(*MACRO[who]); body, eyes = p.faces('body'), [p.faces('helper-l-eye'), p.faces('helper-r-eye')]; see = SEEN[who]; z = np.load(ROOT / 'art' / who / 'face.npz')
    src, xy = z['base'], z['seen']; ok = np.isfinite(src).all(1); src, xy = src[ok], xy[ok]      # the same points on the base head and in the drawing
    mid = np.abs(src[:, 0]) < .0035; P = see['profile'][::-1]; line = lambda y: np.interp(y, P[:, 0], P[:, 1])
    k = np.ptp(xy[:, 1]) / np.ptp(src[:, 1]); eye = np.abs(np.abs(src[:, 0]) - .032) < .012; eye &= np.abs(src[:, 1] - p.joint('l-eye')[1]) < .008
    a = src[:, 2] * k; off = line(xy[mid, 1]) - a[mid]; c = np.median(off); o = np.argsort(xy[mid, 1]); gap = lambda y: np.interp(y, xy[mid, 1][o], (off - c)[o])
    m0 = np.median(xy[mid, 0]); near = np.exp(-((xy[:, 0] - m0) / .026) ** 2); dst = np.column_stack([xy[:, 0] - m0, xy[:, 1], a + c + gap(xy[:, 1]) * near]); dst[mid, 0] = 0
    sym = z['pair'][ok]; back = -np.ones(len(ok), int); back[np.flatnonzero(ok)] = np.arange(ok.sum()); sym = back[sym]; has = sym >= 0      # a drawn face is never quite even: take out half of that
    dst[has] = dst[has] * .5 + dst[sym[has]] * [-1, 1, 1] * .5
    v = p.v; used = np.unique(body); q = v[used]; S, D = [src], [dst]
    low = p.head['neck01'][1] if p.weights() else 0; skull = q[q[:, 1] > src[:, 1].min()]; ear = q[(np.abs(q[:, 0]) > np.abs(skull[:, 0]).max() * .86) & (np.abs(q[:, 1] - p.joint('l-eye')[1]) < .06) & (np.abs(q[:, 0]) < .11)]
    for s in (1, -1):
        e = ear[ear[:, 0] * s > 0]; S.append(np.array([e[np.abs(e[:, 0]).argmax()], e[e[:, 1].argmax()], e[e[:, 1].argmin()]])); D.append(see['ear'] * [s, 1, 1])
    # the skull keeps its own roundness, stretched to the drawn height, width and depth
    ey = p.joint('l-eye')[1]; ty = np.interp(ey, *(lambda i: (src[mid, 1][i], dst[mid, 1][i]))(np.argsort(src[mid, 1]))); ez = S[1][:, 2].mean(); tz = see['ear'][:, 1 + 1].mean()
    r = skull[(skull[:, 1] > ey + .012) & (skull[:, 2] < ez - .005) | (skull[:, 1] > src[:, 1].max() + .02) | (skull[:, 1] > ey - .05) & (skull[:, 2] < ez - .045)]; r = r[np.linspace(0, len(r) - 1, 160).astype(int)]
    wide = np.abs(skull[np.abs(skull[:, 1] - ey - .06) < .01][:, 0]).max(); S.append(r)
    D.append(np.column_stack([r[:, 0] * see['side'] / wide, ty + (r[:, 1] - ey) * np.where(r[:, 1] > ey, (see['top'] - ty) / (skull[:, 1].max() - ey), k), np.where(r[:, 2] < ez, tz + (r[:, 2] - ez) * (see['back'][0] - tz) / (skull[:, 2].min() - ez), tz + (r[:, 2] - ez) * (line(ty + .07) - tz) / (skull[:, 2].max() - .012 - ez))]))
    chin = src[:, 1].min()
    for (y, ahead, wide, deep), drop in zip(see['neck'], (.035, .085)):
        r = q[(np.abs(q[:, 1] - (chin - drop)) < .007) & (np.abs(q[:, 0]) < .085)]; m = np.array([0, r[:, 2].mean()]); rx, rz = np.abs(r[:, 0]).max(), np.ptp(r[:, 2]) / 2
        u = np.column_stack([r[:, 0] / rx, (r[:, 2] - (r[:, 2].max() + r[:, 2].min()) / 2) / rz]); S.append(r); D.append(np.column_stack([u[:, 0] * wide, np.full(len(r), y) + (r[:, 1] - chin + drop) * k, ahead + u[:, 1] * deep]))
    S, D = np.concatenate(S), np.concatenate(D); _, one = np.unique(np.round(S, 5), axis=0, return_index=True); warp = RBFInterpolator(S[one], D[one], kernel='thin_plate_spline', smoothing=2e-5)
    keep = (v[body][:, :, 1].min(1) > chin - .10) & (np.abs(v[body][:, :, 0]).max(1) < .095); f = body[keep]; ids, f = np.unique(f, return_inverse=True); f = f.reshape(-1, 4); out = warp(v[ids])
    balls = []
    for e in eyes:
        i, g = np.unique(e, return_inverse=True); b = v[i]; c0 = (b.max(0) + b.min(0)) / 2; c1 = warp(c0[None])[0]; lid = src[np.linalg.norm(src[:, :2] - c0[:2], axis=1) < .016]
        d = (warp(lid)[:, 2] - lid[:, 2] * k).mean() if len(lid) else 0; balls.append(((b - c0) * k * .99 + [c1[0], c1[1], c0[2] * k + d], g.reshape(-1, 4)))
    return out, f, balls
