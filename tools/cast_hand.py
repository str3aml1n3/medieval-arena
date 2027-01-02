"""His left hand closed round a handle, for build_cast.py: MakeHuman's hand (person.py), bent at its own finger bones.

Comes in the game's hand frame: wrist at 0, +Y up the forearm, +Z the thumb's side and along the handle, palm towards -X.
"""
import numpy as np
from person import Person

MACRO = {'archer': {'macrodetails/caucasian-male-young': 1.0, 'macrodetails/universal-male-young-averagemuscle-averageweight': .6, 'macrodetails/universal-male-young-maxmuscle-averageweight': .4}, 'wizard': {'macrodetails/caucasian-male-old': 1.0, 'macrodetails/universal-male-old-averagemuscle-averageweight': .5, 'macrodetails/universal-male-old-averagemuscle-minweight': .5},
         'elf': {'macrodetails/caucasian-female-young': 1.0, 'macrodetails/universal-female-young-averagemuscle-averageweight': 1.0}}
unit = lambda a: a / np.linalg.norm(a)


def spin(axis, a):
    x, y, z = axis; K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


GRIP, ROUND = np.array([-.031, -.075]), .0155                        # the handle's middle (x, y) and how thick it is


def hand(who, scale=1.0, flesh=.0095, bones_only=False):
    """-> points, quads (the right hand is its mirror image); or where each bone runs, bent: name -> start, end"""
    from scipy.optimize import least_squares
    p = Person(MACRO[who]); W = p.weights(); v = p.v; body = p.faces('body'); bones = [b for b in W if b.endswith('.L') and b.startswith(('finger', 'metacarpal', 'wrist'))]; w = np.zeros((len(v), len(bones)))
    for k, b in enumerate(bones): w[W[b][0], k] = W[b][1]
    arm = np.zeros(len(v)); [np.add.at(arm, *W[b]) for b in W if b.startswith('lowerarm') and b.endswith('.L')]
    wrist = p.head['wrist.L']; up = -unit(p.head['finger3-1.L'] - wrist); knuckles = p.head['finger2-1.L'] - p.head['finger5-1.L']; thumbwards = unit(knuckles - up * (knuckles @ up)); M = np.stack([np.cross(up, thumbwards), up, thumbwards])
    scale = scale * .100 / np.linalg.norm(p.head['finger3-1.L'] - wrist) if scale else 1; put = lambda q: (np.asarray(q) - wrist) @ M.T * scale
    near = (w.sum(1) > .01) | (arm > .01) & ((v - wrist) @ up < .045); f = body[near[body].all(1)]; use, inv = np.unique(f, return_inverse=True); q = inv.reshape(f.shape); V = put(v[use]); w = w[use]; w = np.c_[w, 1 - w.sum(1)]
    head, tail = {b: put(p.head[b]) for b in bones}, {b: put(p.tail[b]) for b in bones}; T = {b: np.eye(4) for b in bones}
    def chain(n, axes, angles):                                  # each bone turns about its own start and takes the next along
        acc = np.eye(4); out = []
        for k in range(3):
            for ax, a in zip(axes[k], angles[k]): A = np.eye(4); R = spin(unit(np.array(ax, float)), np.radians(a)); c = head[f'finger{n}-{k + 1}.L']; A[:3, :3] = R; A[:3, 3] = c - R @ c; acc = acc @ A
            out.append(acc.copy())
        return out
    def spots(n, Ts): return np.array([(Ts[k] @ np.r_[head[f'finger{n}-{k + 1}.L'] * (1 - t) + tail[f'finger{n}-{k + 1}.L'] * t, 1])[:3] for k in range(3) for t in (.5, 1.0)])
    gap = lambda P, r: np.hypot(P[:, 0] - GRIP[0], P[:, 1] - GRIP[1]) - ROUND - r
    for n in (2, 3, 4, 5):                                       # every finger closes until it lies on the handle
        d = unit(tail[f'finger{n}-1.L'] - head[f'finger{n}-1.L']); ax = [[unit(np.array([0, 0, np.sign(np.cross(d, [-1, 0, 0])[2])]) + .25 * unit(np.cross(d, [-1, 0, 0])))]] * 3; Q = lambda a: chain(n, ax, [[t] for t in a])
        r = flesh; a = last + [4, 2, 4] if n == 5 else least_squares(lambda a: np.r_[gap(spots(n, Q(a)), r)[[0, 2, 3, 4, 5]] * 100, (a - [55, 75, 50]) * .006], [45, 75, 45], bounds=(0, [95, 110, 80])).x
        last = a
        for k, A in enumerate(Q(a)): T[f'finger{n}-{k + 1}.L'] = A
    ax = [[(0, 1, 0), (0, 0, 1), (1, 0, 0)], [(0, .2, 1)], [(0, .2, 1)]]; Q = lambda a: chain(1, ax, [a[:3], a[3:4], a[4:]]); aim = np.array([[-.052, -.046, .038], [-.060, -.066, .030], [-.056, -.083, .024]])   # round the other way, over the first finger
    a = least_squares(lambda a: np.r_[((spots(1, Q(a))[[2, 3, 5]] - aim) * 100).ravel(), (a - [0, 0, 0, 20, 30]) * .006], [0, 0, 0, 20, 30], bounds=([-60, -60, -60, -10, 0], [60, 60, 60, 60, 70])).x
    for k, A in enumerate(Q(a)): T[f'finger1-{k + 1}.L'] = A
    if bones_only: return {b: ((T[b] @ np.r_[head[b], 1])[:3], (T[b] @ np.r_[tail[b], 1])[:3]) for b in bones}
    X = np.stack([T[b] for b in bones] + [np.eye(4)]); return np.einsum('nb,bij,nj->ni', w, X, np.c_[V, np.ones(len(V))])[:, :3], q
