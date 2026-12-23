"""Procedurally builds the hero (an original medieval sell-sword) in Blender and exports glTF.

Run:  blender --background --factory-startup --python tools/build_hero.py -- models/hero.glb [preview_dir]
Without Blender installed: python3.13 -m venv v && v/bin/pip install 'bpy==5.3.*' && v/bin/python tools/build_hero.py -- models/hero.glb

Built in game space (Y up, +Z forward), converted to Blender axes on the fly. Every part hangs off a
named empty whose offset matches the rig in game.js (Hips, Spine, Neck, Head, Shoulder/Elbow/Hand L/R,
Hip/Knee L/R). Head, hair, beard and hands are sculpted in hero_flesh.py.

The clothed body under the armour (Body: shirt, sleeves, skirt and mail hem, hose) is one piece in the Hero's own space that
bends at the joints. Each vertex follows two of them (JOINTS), blended: the _SKIN attribute holds (first, second, share of
the second), and game.js turns it into a skinned mesh. The sword (grip at origin, blade along +Z) and scabbard are separate root nodes so the
game can move the sword between hand and hip.

Realism pass: large panels are subdivided, then Cycles bakes ambient occlusion into the vertex colours
(creases, armpits and overlaps get real contact shadow), and the colours are weathered: grime noise,
road dust creeping up the legs, and rust gathering in the crevices of the steel and iron.

Every part carries texture coordinates that wrap round it without a break, at a fixed number of repeats per metre for each
material (REPEAT), so the game can lay its normal maps (textures/hero-*.jpg, made by tools/build_normals.py) over them.
"""
import bpy, bmesh, math, random, sys, os
import numpy as np
from mathutils import Vector, Matrix, noise
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hero_flesh as flesh

random.seed(5)
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = os.path.abspath(argv[0] if argv else 'hero.glb')
PREVIEW = os.path.abspath(argv[1]) if len(argv) > 1 else None
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
V = lambda x, y, z: Vector((x, y, z))
TAU = 2 * math.pi


def G(v):
    return Vector((v[0], -v[2], v[1]))


# ------------------------------------------------------------------ materials (named; the game swaps in its own)
MAT_ORDER = ['Leather', 'Cloth', 'Hose', 'Sash', 'Boot', 'Brig', 'Steel', 'Iron', 'Brass', 'Metal', 'Mail', 'Skin', 'Hair', 'Eye']
JOINTS = ['Hips', 'Spine', 'ShoulderL', 'ElbowL', 'ShoulderR', 'ElbowR', 'HipL', 'KneeL', 'HipR', 'KneeR']
# how often each material's texture repeats per metre
REPEAT = {'Leather': 5.0, 'Cloth': 5.0, 'Hose': 7.0, 'Sash': 6.0, 'Boot': 4.5, 'Brig': 5.0, 'Steel': 4.5, 'Iron': 6.0, 'Brass': 6.0, 'Metal': 4.0, 'Mail': 9.0, 'Skin': 16.0, 'Hair': 6.0, 'Eye': 1.0}
MATS = {}


def make_mat(name, color, rough, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes['Principled BSDF']
    attr = nt.nodes.new('ShaderNodeVertexColor'); attr.layer_name = 'Col'
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'
    mix.inputs['Factor'].default_value = 1.0
    mix.inputs[6].default_value = (*color, 1.0)
    nt.links.new(attr.outputs['Color'], mix.inputs[7])
    nt.links.new(mix.outputs[2], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    MATS[name] = m


make_mat('Leather', (0.085, 0.045, 0.022), 0.8)
make_mat('Cloth', (0.13, 0.11, 0.075), 0.95)
make_mat('Hose', (0.045, 0.045, 0.035), 0.95)
make_mat('Brig', (0.04, 0.026, 0.018), 0.75)
make_mat('Brass', (0.42, 0.29, 0.11), 0.45, metal=0.9)
make_mat('Sash', (0.1, 0.012, 0.009), 0.9)
make_mat('Boot', (0.03, 0.017, 0.008), 0.78)
make_mat('Steel', (0.36, 0.38, 0.41), 0.5, metal=0.8)
make_mat('Iron', (0.12, 0.12, 0.13), 0.62, metal=0.7)
make_mat('Metal', (0.6, 0.63, 0.67), 0.3, metal=1.0)
make_mat('Mail', (0.2, 0.21, 0.23), 0.55, metal=0.75)
make_mat('Skin', (1, 1, 1), 0.6)  # these three carry their whole colour in the vertices
make_mat('Hair', (1, 1, 1), 0.6)
make_mat('Eye', (1, 1, 1), 0.15)


# ------------------------------------------------------------------ geometry helpers (game space)
class Part:
    def __init__(self):
        self.bm = bmesh.new()
        self.col = self.bm.verts.layers.float_color.new('Col')
        self.uv = self.bm.loops.layers.uv.new('UVMap')
        self.skin = self.bm.verts.layers.float_vector.new('_SKIN')

    def add(self, verts, faces, mat, tints, uvs=None, bend=None):
        """uvs: per face, one (u, v) per corner, in texture repeats; without it the part is box-projected.
        tints: a shade or an RGB colour per vertex. bend(p) -> (joint, joint, share of the second), for the Body."""
        vs = []
        for p, t in zip(verts, tints):
            v = self.bm.verts.new(G(p)); v[self.col] = (*t, 1.0) if hasattr(t, '__len__') else (t, t, t, 1.0); vs.append(v)
            if bend:
                a, b, w = bend(p); v[self.skin] = (JOINTS.index(a), JOINTS.index(b), w)
        mi = MAT_ORDER.index(mat); rep = REPEAT[mat]
        for k, f in enumerate(faces):
            if len(set(f)) < 3:
                continue
            try:
                face = self.bm.faces.new([vs[i] for i in f])
            except ValueError:
                continue
            face.material_index = mi; face.smooth = True
            if uvs:
                for lp, uv in zip(face.loops, uvs[k]):
                    lp[self.uv].uv = uv
            else:
                q = [verts[i] for i in f]; n = (q[1] - q[0]).cross(q[2] - q[0]); ax = max(range(3), key=lambda m: abs(n[m]))
                for lp, c in zip(face.loops, q):
                    lp[self.uv].uv = [(c.z, c.y), (c.x, c.z), (c.x, c.y)][ax][0] * rep, [(c.z, c.y), (c.x, c.z), (c.x, c.y)][ax][1] * rep


def frames(path, up_hint):
    out = []
    for i in range(len(path)):
        t = (path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]).normalized()
        h = up_hint if abs(t.dot(up_hint)) < 0.95 else V(1, 0, 0)
        side = t.cross(h).normalized(); up = side.cross(t).normalized()
        out.append((side, up))
    return out


def resample(rows, n):
    """Linearly resample a list of equal-length tuples to n rows (more rings → room for surface detail)."""
    out = []
    for k in range(n):
        x = k / (n - 1) * (len(rows) - 1); i = min(len(rows) - 2, int(x)); u = x - i
        out.append(tuple(a + (b - a) * u for a, b in zip(rows[i], rows[i + 1])))
    return out


def tube(part, path, radii, mat, n=16, tip=None, cap=True, up_hint=V(0, 0, 1), tint=1.0, mod=None, grad=(1.0, 1.0), endcap=True, bend=None):
    fr = frames(path, up_hint)
    verts, faces, tints, uvs = [], [], [], []
    L = len(path); rep = REPEAT[mat]
    around = max(1, round(TAU * sum(rx + ry for rx, ry in radii) / (2 * L) * rep))  # whole repeats, so it closes
    vv = [0.0]
    for p, q in zip(path, path[1:]):
        vv.append(vv[-1] + (q - p).length * rep)
    for i, (p, (s, u)) in enumerate(zip(path, fr)):
        rx, ry = radii[i]
        g = grad[0] + (grad[1] - grad[0]) * i / max(1, L - 1)
        for j in range(n):
            a = TAU * j / n
            k = mod(i, a) if mod else 1.0
            verts.append(p + s * (math.cos(a) * rx * k) + u * (math.sin(a) * ry * k))
            tints.append((tint(i, j) if callable(tint) else tint) * g)
    for i in range(L - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            faces.append((a, b, b + n, a + n))
            u0, u1 = j / n * around, (j + 1) / n * around
            uvs.append(((u0, -vv[i]), (u1, -vv[i]), (u1, -vv[i + 1]), (u0, -vv[i + 1])))
    disc = lambda i, j: (math.cos(TAU * j / n) * radii[i][0] * rep, math.sin(TAU * j / n) * radii[i][1] * rep)
    t0 = tint(0, 0) if callable(tint) else tint
    if cap:
        c = len(verts); verts.append(path[0].copy()); tints.append(t0 * grad[0])
        for j in range(n):
            faces.append((c, (j + 1) % n, j)); uvs.append(((0, 0), disc(0, j + 1), disc(0, j)))
    if endcap:
        end = tip if tip is not None else path[-1].copy()
        c = len(verts); verts.append(end); tints.append(t0 * grad[1])
        base = (L - 1) * n
        for j in range(n):
            faces.append((base + j, base + (j + 1) % n, c)); uvs.append((disc(-1, j), disc(-1, j + 1), (0, 0)))
    part.add(verts, faces, mat, tints, uvs, bend)


def ellipsoid(part, center, radii, mat, seg=20, rings=14, deform=None, rot=None, tint=1.0):
    verts, faces, tints = [], [], []

    def xf(p):
        if deform:
            p = deform(p)
        if rot:
            p = rot @ p
        return center + p
    for r in range(1, rings):
        th = math.pi * r / rings
        for s in range(seg):
            ph = TAU * s / seg
            verts.append(xf(V(math.sin(th) * math.sin(ph) * radii[0], math.cos(th) * radii[1], math.sin(th) * math.cos(ph) * radii[2]))); tints.append(tint)
    top = len(verts); verts.append(xf(V(0, radii[1], 0))); tints.append(tint)
    bot = len(verts); verts.append(xf(V(0, -radii[1], 0))); tints.append(tint)
    for r in range(rings - 2):
        for s in range(seg):
            a, b = r * seg + s, r * seg + (s + 1) % seg
            faces.append((a, b, b + seg, a + seg))
    last = (rings - 2) * seg
    for s in range(seg):
        faces.append((top, (s + 1) % seg, s)); faces.append((bot, last + s, last + (s + 1) % seg))
    part.add(verts, faces, mat, tints)


def section(a, rx, rf, rb, pw=2.0):
    """Point of a body cross-section at angle a (0 = front): half width rx, depth rf in front and rb behind. pw above 2
    squares it off, the way a rib cage is."""
    s, c = math.sin(a), math.cos(a)
    k = (abs(s) ** pw + abs(c) ** pw) ** (-1 / pw)
    return s * rx * k, c * k * (rf if c > 0 else rb)


def smooth_rows(rows, n):
    """n rows on a smooth curve (Catmull-Rom) through the given ones, evenly spaced along the table."""
    out = []
    for q in range(n):
        x = q / (n - 1) * (len(rows) - 1); k = min(len(rows) - 2, int(x)); t = x - k
        p0, p1, p2, p3 = rows[max(0, k - 1)], rows[k], rows[k + 1], rows[min(len(rows) - 1, k + 2)]
        out.append(tuple(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(p0, p1, p2, p3)))
    return out


def shell(part, rows, mat, cols=32, n=None, a0=None, a1=None, mod=None, dy=None, thick=0.0, tint=1.0, pw=2.0, at=None, bend=None):
    """A sheet wrapped round the Y axis: rows of (y, half width, front depth, back depth), top to bottom. All the way
    round, or from angle a0 to a1. mod(i, j, u, a) scales the radius, dy(u, a) lifts the row (u = 0 top .. 1 hem).
    at moves the whole sheet. With a thickness it gets an inside and closed edges, so it holds up when seen from below."""
    if n:
        rows = smooth_rows(rows, n)
    closed = a0 is None
    if closed:
        a0, a1 = 0.0, TAU
    R, W = len(rows), cols if closed else cols + 1
    rep = REPEAT[mat]
    girth = sum((r[1] + (r[2] + r[3]) / 2) / 2 for r in rows) / R * (a1 - a0) * rep
    around = max(1, round(girth)) if closed else girth
    vv = [0.0]
    for p, q in zip(rows, rows[1:]):
        vv.append(vv[-1] + math.hypot(q[0] - p[0], q[1] - p[1]) * rep)
    verts, faces, tints, uvs = [], [], [], []
    for off in ((0.0, -thick) if thick else (0.0,)):
        for i, (y, rx, rf, rb) in enumerate(rows):
            u = i / (R - 1)
            for j in range(W):
                a = a0 + (a1 - a0) * j / cols
                k = mod(i, j, u, a) if mod else 1.0
                x, z = section(a, rx * k + off, rf * k + off, rb * k + off, pw)
                verts.append(V(x, y + (dy(u, a) if dy else 0.0), z))
                tints.append((tint(i, j, u) if callable(tint) else tint) * (0.6 if off else 1.0))
    S = R * W
    U = lambda i, j: (j / cols * around, -vv[i])
    for i in range(R - 1):
        for j in range(cols):
            j2 = (j + 1) % W
            a, b, c, d = i * W + j, i * W + j2, (i + 1) * W + j2, (i + 1) * W + j
            q = (U(i, j), U(i, j + 1), U(i + 1, j + 1), U(i + 1, j))
            faces.append((d, c, b, a)); uvs.append(q[::-1])
            if thick:
                faces.append((S + a, S + b, S + c, S + d)); uvs.append(q)
    if thick:
        e = thick * rep
        for i in (0, R - 1):
            for j in range(cols):
                j2 = (j + 1) % W; q = (i * W + j, i * W + j2, S + i * W + j2, S + i * W + j)
                (u0, v0), (u1, _) = U(i, j), U(i, j + 1); w = ((u0, v0), (u1, v0), (u1, v0 + e), (u0, v0 + e))
                faces.append(q if i == 0 else q[::-1]); uvs.append(w if i == 0 else w[::-1])
        if not closed:
            for j in (0, cols):
                for i in range(R - 1):
                    q = (i * W + j, S + i * W + j, S + (i + 1) * W + j, (i + 1) * W + j); (u0, v0), (_, v1) = U(i, j), U(i + 1, j)
                    w = ((u0, v0), (u0 + e, v0), (u0 + e, v1), (u0, v1))
                    faces.append(q if j == 0 else q[::-1]); uvs.append(w if j == 0 else w[::-1])
    if at:
        verts = [v + at for v in verts]
    part.add(verts, faces, mat, tints, uvs, bend)


def dome(part, center, radii, mat, rot, th_max=1.57, seg=32, rings=10, mod=None, thick=0.004, tint=1.0):
    """A cupped plate: the top of an ellipsoid down to angle th_max from its pole (local +Y), with a rolled rim."""
    rep = REPEAT[mat]; verts, faces, tints, uvs = [], [], [], []
    prof = [(th_max * (k + 1) / rings, 0.0) for k in range(rings)]
    if thick:  # the rim turns out, back over itself, and in
        prof += [(th_max, thick * 0.9), (th_max + 0.035, thick * 1.5), (th_max + 0.07, thick * 0.9), (th_max + 0.07, -thick * 0.4), (th_max * 0.9, -thick)]
    for th, off in prof:
        for s in range(seg):
            ph = TAU * s / seg; k = mod(min(th, th_max), ph) if mod else 1.0
            d = V(math.sin(th) * math.sin(ph), math.cos(th), math.sin(th) * math.cos(ph))
            verts.append(center + rot @ V(d.x * (radii[0] * k + off), d.y * (radii[1] * k + off), d.z * (radii[2] * k + off))); tints.append(tint)
    pole = len(verts); verts.append(center + rot @ V(0, radii[1] * (mod(0.0, 0.0) if mod else 1.0), 0)); tints.append(tint)
    U = lambda r, s: (prof[r][0] * math.sin(TAU * s / seg) * radii[0] * rep, prof[r][0] * math.cos(TAU * s / seg) * radii[2] * rep)
    for s in range(seg):
        faces.append((pole, s, (s + 1) % seg)); uvs.append(((0, 0), U(0, s), U(0, s + 1)))
        for r in range(len(prof) - 1):
            a, b = r * seg + s, r * seg + (s + 1) % seg
            faces.append((a, a + seg, b + seg, b)); uvs.append((U(r, s), U(r + 1, s), U(r + 1, s + 1), U(r, s + 1)))
    part.add(verts, faces, mat, tints, uvs)


def ribbon(part, pts, normals, width, thick, mat, closed=False, tint=1.0):
    """A strap lying along pts, its face turned to the normals: flat inside, softly rounded edges outside."""
    n = len(pts); rep = REPEAT[mat]; w, t = width / 2, thick
    prof = [(-w, -t * 0.4), (-w, t * 0.45), (-w * 0.84, t), (0, t * 1.12), (w * 0.84, t), (w, t * 0.45), (w, -t * 0.4)]
    m = len(prof); verts, faces, tints, uvs = [], [], [], []
    length = [0.0]
    for i in range(n if closed else n - 1):
        length.append(length[-1] + (pts[(i + 1) % n] - pts[i]).length * rep)
    if closed:
        f = max(1, round(length[-1])) / length[-1]; length = [x * f for x in length]
    for i in range(n):
        a = pts[(i - 1) % n] if closed or i else pts[0]; b = pts[(i + 1) % n] if closed or i < n - 1 else pts[-1]
        d = (b - a).normalized(); o = (normals[i] - d * normals[i].dot(d)).normalized(); s = o.cross(d)
        for q, (x, y) in enumerate(prof):
            verts.append(pts[i] + s * x + o * y); tints.append(tint * (0.8 if q in (0, 1, 5, 6) else 1.0))  # darker, worked edges
    for i in range(n if closed else n - 1):
        for q in range(m):
            q2 = (q + 1) % m; i2 = (i + 1) % n
            faces.append((i * m + q, i2 * m + q, i2 * m + q2, i * m + q2))
            x0, x1 = prof[q][0] * rep, (prof[q2][0] if q2 else prof[q][0] - width) * rep
            uvs.append(((x0, length[i]), (x0, length[i + 1]), (x1, length[i + 1]), (x1, length[i])))
    if not closed:
        for i, flip in ((0, False), (n - 1, True)):
            f = tuple(i * m + q for q in range(m)); f = f[::-1] if flip else f
            faces.append(f); uvs.append([(prof[k % m][0] * rep, prof[k % m][1] * rep) for k in f])
    part.add(verts, faces, mat, tints, uvs)


def stud(part, p, out, r=0.0046, mat='Brass'):
    """The domed head of a rivet, facing `out`."""
    side = (V(0, 1, 0) if abs(out.y) < 0.9 else V(1, 0, 0)).cross(out).normalized(); up = out.cross(side)
    verts = [p + (side * math.cos(TAU * k / 7) + up * math.sin(TAU * k / 7)) * r * q + out * (r * h) for q, h in ((1.0, -0.35), (0.72, 0.5)) for k in range(7)] + [p + out * r * 0.75]
    faces = [(k, (k + 1) % 7, 7 + (k + 1) % 7, 7 + k) for k in range(7)] + [(7 + k, 7 + (k + 1) % 7, 14) for k in range(7)]
    part.add(verts, faces, mat, [1.0] * 15)


def buckle(part, p, w=0.026, h=0.022, out=V(0, 0, 1), r=0.0035, mat='Iron'):
    """A small rectangular buckle frame facing `out`, with its tongue."""
    side = V(0, 1, 0).cross(out).normalized() if abs(out.y) < 0.9 else V(1, 0, 0)
    up = out.cross(side).normalized()
    c = [p + side * (sx * w / 2) + up * (sy * h / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for k in range(4):
        tube(part, [c[k], c[(k + 1) % 4]], [(r, r)] * 2, mat, n=8, up_hint=out)
        ellipsoid(part, c[k], (r, r, r), mat, seg=8, rings=5)
    tube(part, [p - side * (w / 2), p + side * (w * 0.55) + out * r * 0.8], [(r * 0.7, r * 0.7)] * 2, mat, n=6, up_hint=out)


# ------------------------------------------------------------------ joints
OBJS = []


def empty(name, parent, offset):
    e = bpy.data.objects.new(name, None); scn.collection.objects.link(e)
    e.empty_display_size = 0.05
    if parent:
        e.parent = parent
    e.location = G(offset)
    return e


def finalize(part, name, parent, subdiv_len=0.045):
    bm = part.bm
    long_edges = [e for e in bm.edges if e.calc_length() > subdiv_len]
    if long_edges:  # give big flat panels enough vertices to carry baked shading
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
    bmesh.ops.recalc_face_normals(bm, faces=[f for f in bm.faces if f.material_index < MAT_ORDER.index('Skin')])
    for e in bm.edges:  # crisp plate edges, smooth everything else
        if len(e.link_faces) == 2 and e.link_faces[0].material_index < MAT_ORDER.index('Skin') and e.calc_face_angle(0.0) > math.radians(48):
            e.smooth = False
    if name != 'Body':
        bm.verts.layers.float_vector.remove(part.skin)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for m in MAT_ORDER:
        me.materials.append(MATS[m])
    me.color_attributes.active_color = me.color_attributes['Col']
    ob = bpy.data.objects.new(name, me); scn.collection.objects.link(ob)
    if parent:
        ob.parent = parent
    OBJS.append(ob)
    return ob


root = empty('Hero', None, (0, 0, 0))
hips = empty('Hips', root, (0, 0.98, 0))
spine = empty('Spine', hips, (0, 0.1, 0))
neck = empty('Neck', spine, (0, 0.56, 0))
head = empty('Head', neck, (0, 0.085, 0))
arms, legs = {}, {}
for side, sx in (('L', 1), ('R', -1)):
    sh = empty('Shoulder' + side, spine, (sx * 0.27, 0.5, 0))
    el = empty('Elbow' + side, sh, (0, -0.3, 0))
    ha = empty('Hand' + side, el, (0, -0.28, 0))
    arms[side] = (sx, sh, el, ha)
    hp = empty('Hip' + side, hips, (sx * 0.1, -0.04, 0))
    kn = empty('Knee' + side, hp, (0, -0.44, 0))
    legs[side] = (sx, hp, kn)

# ------------------------------------------------------------------ the body's own shape (spine space), which the clothes follow
#        y,     half width, front, back
TORSO = [(-0.06, 0.158, 0.120, 0.112), (0.04, 0.152, 0.119, 0.110), (0.14, 0.168, 0.130, 0.117), (0.26, 0.200, 0.152, 0.136),
         (0.36, 0.215, 0.156, 0.150), (0.44, 0.208, 0.143, 0.148), (0.50, 0.178, 0.118, 0.128), (0.55, 0.120, 0.095, 0.100), (0.58, 0.088, 0.085, 0.085)]


def along(rows, y):
    """Smoothly interpolated row of a (y, ...) table at height y."""
    k = 0
    while k < len(rows) - 2 and y > rows[k + 1][0]:
        k += 1
    p0, p1, p2, p3 = rows[max(0, k - 1)], rows[k], rows[k + 1], rows[min(len(rows) - 1, k + 2)]
    t = max(0.0, min(1.0, (y - p1[0]) / (p2[0] - p1[0])))
    return tuple(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)
                 for a, b, c, d in zip(p0[1:], p1[1:], p2[1:], p3[1:]))


def on_torso(a, y, off=0.0):
    """Point on the torso at angle a (0 = front, +Z), and the way it faces."""
    rx, rf, rb = along(TORSO, y)
    x, z = section(a, rx + off, rf + off, rb + off, 2.3)
    return V(x, y, z), V(x / (rx * rx), 0, z / ((rf if z > 0 else rb) ** 2)).normalized()


def torso_rows(y0, y1, n, off):
    return [(y, *(r + off for r in along(TORSO, y))) for y in (y0 + (y1 - y0) * k / (n - 1) for k in range(n))]


# ------------------------------------------------------------------ the clothed body, bending; then hips: faulds, belts, pouch, dagger
B = Part()  # the body, in the Hero's space
HIPS, SPINE = V(0, 0.98, 0), V(0, 1.08, 0)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(max(0.0, min(1.0, (x - a) / (b - a))))
waist = lambda p: ('Hips', 'Spine', ease(p.y, 1.02, 1.14))
LR = lambda p: 'L' if p.x > 0 else 'R'
shell(B, [(1.10, 0.158, 0.118, 0.110), (1.02, 0.165, 0.122, 0.118), (0.93, 0.168, 0.118, 0.128), (0.86, 0.155, 0.105, 0.115), (0.81, 0.12, 0.08, 0.09)], 'Hose', cols=28, tint=0.8, pw=2.3, bend=waist)
shell(B, [(y + SPINE.y, *r) for y, *r in torso_rows(-0.06, 0.58, 20, 0.0)], 'Cloth', cols=48, pw=2.3, bend=waist)
# the gambeson goes on below the armour as a pleated, quilted skirt, slit front and back; each half lifts with its leg
lift = lambda k: lambda p: ('Hips', 'Hip' + LR(p), k * ease(HIPS.y - p.y, 0.0, 0.20) * ease(abs(p.x), 0.0, 0.05))
pleat = lambda i, j, u, a: 1 + 0.05 * u * math.sin(a * 11 + 0.8) + 0.05 * u * noise.noise(V(math.cos(a) * 2, u, math.sin(a) * 2))
for a0, a1 in ((0.09, math.pi - 0.09), (math.pi + 0.09, TAU - 0.09)):
    shell(B, [(0.02, 0.176, 0.132, 0.132), (-0.08, 0.190, 0.146, 0.150), (-0.17, 0.202, 0.160, 0.166), (-0.265, 0.216, 0.174, 0.182)], 'Cloth', at=HIPS, bend=lift(0.88),
          cols=44, a0=a0, a1=a1, mod=pleat, thick=0.012, n=9, dy=lambda u, a: 0.012 * u * math.sin(a * 3), tint=lambda i, j, u: 1.0 - 0.18 * u)
# the hem of a mail shirt over it, cut in shallow points
shell(B, [(0.03, 0.182, 0.138, 0.138), (-0.05, 0.194, 0.150, 0.154), (-0.155, 0.207, 0.164, 0.170)], 'Mail', cols=72, thick=0.006, n=7, at=HIPS, bend=lift(0.88), mod=lambda i, j, u, a: 1 + 0.03 * u * math.sin(a * 7),
      dy=lambda u, a: 0.022 * u ** 3 * abs(((a * 12 / TAU) % 1.0) * 2 - 1))
for side_, sx in (('L', 1), ('R', -1)):
    # sleeve: one quilted tube from inside the chest, over the shoulder and down to the wrist
    arm = smooth_rows([(0.13, 0.500, 0.060, 0.075), (0.19, 0.500, 0.066, 0.080), (0.243, 0.478, 0.077, 0.081), (0.267, 0.425, 0.080, 0.078), (0.27, 0.35, 0.075, 0.076), (0.27, 0.28, 0.067, 0.068),
                       (0.27, 0.215, 0.060, 0.061), (0.27, 0.165, 0.057, 0.058), (0.27, 0.10, 0.054, 0.054), (0.27, 0.02, 0.046, 0.046), (0.27, -0.045, 0.038, 0.040)], 44)
    path = [SPINE + V(sx * x, y, 0) for x, y, _, _ in arm]
    crumple = lambda i, a, sx=sx: 1 + 0.03 * noise.noise(V(math.cos(a) * 1.5, i * 0.35 + sx * 5, math.sin(a) * 1.5)) + 0.035 * math.sin(i * 2.1 + 2 * math.sin(a)) * math.exp(-((i - 28) / 3.5) ** 2) * max(0, math.sin(a))
    elbow = SPINE.y + 0.2
    tube(B, path, [(rx, rz) for _, _, rx, rz in arm], 'Cloth', n=32, mod=crumple, cap=False, endcap=False, tint=0.95,
         bend=lambda p, s=side_: ('Shoulder' + s, 'Elbow' + s, ease(elbow - p.y, -0.05, 0.05)) if p.y < elbow + 0.06 else ('Spine', 'Shoulder' + s, ease(abs(p.x) + max(0, 1.56 - p.y) * 1.2, 0.17, 0.30)))
    # hose: one tube from the hip to inside the boot
    shell(B, smooth_rows([(0.06, 0.082, 0.082, 0.090), (0.0, 0.100, 0.100, 0.112), (-0.10, 0.098, 0.104, 0.104), (-0.20, 0.088, 0.098, 0.092), (-0.31, 0.073, 0.082, 0.077), (-0.40, 0.061, 0.066, 0.065),
                          (-0.44, 0.057, 0.060, 0.060), (-0.50, 0.056, 0.055, 0.062), (-0.58, 0.056, 0.050, 0.066)], 40), 'Hose', cols=32, at=HIPS + V(sx * 0.1, -0.04, 0), tint=0.95,
          mod=lambda i, j, u, a, sx=sx: 1 + 0.05 * noise.noise(V(math.cos(a) * 1.4 + sx * 3, u * 9, math.sin(a) * 1.4)),
          bend=lambda p, s=side_: ('Hip' + s, 'Knee' + s, ease(0.50 - p.y, -0.06, 0.05)) if p.y < 0.60 else ('Hips', 'Hip' + s, ease(0.98 - p.y, -0.03, 0.07)))

P = Part()
for k, y in enumerate((0.055, 0.0)):  # two faulds: the brigandine's plates carry on over the hips
    r = 0.183 + 0.009 * k
    shell(P, [(y, r, r * 0.765, r * 0.765), (y - 0.03, r + 0.008, r * 0.78 + 0.007, r * 0.78 + 0.007), (y - 0.062, r + 0.013, r * 0.79 + 0.011, r * 0.79 + 0.011), (y - 0.061, r + 0.002, r * 0.79, r * 0.79)], 'Brig', cols=48, tint=1.0 - 0.08 * k)
    for j in range(16):
        a = TAU * (j + 0.5 * k) / 16
        x, z = section(a, r + 0.007, r * 0.78 + 0.006, r * 0.78 + 0.006, 2.0)
        stud(P, V(x, y - 0.022, z), V(x, 0, z).normalized())


def belt_line(rx, rz, y, drop=0.0, n=56, spread=0.0):
    pts = [V(math.sin(a) * rx, y - drop * math.sin(a), math.cos(a) * rz) for a in (TAU * k / n for k in range(n))]
    return pts, [V(math.sin(a) / rx, spread, math.cos(a) / rz).normalized() for a in (TAU * k / n for k in range(n))]


pts, nrm = belt_line(0.189, 0.146, 0.078)
ribbon(P, pts, nrm, 0.046, 0.008, 'Leather', closed=True)
buckle(P, V(0, 0.078, 0.156), w=0.05, h=0.054, r=0.0045, mat='Brass')
ribbon(P, [V(0.028, 0.07, 0.154), V(0.036, 0.045, 0.158), V(0.04, 0.0, 0.166), V(0.043, -0.06, 0.172), V(0.045, -0.115, 0.178)], [V(0.1, 0, 1)] * 5, 0.03, 0.005, 'Leather')  # the belt's loose end
stud(P, V(0.045, -0.105, 0.182), V(0.1, 0, 1), r=0.008)
# the sword belt hangs from the right hip down to the scabbard on the left
pts, nrm = belt_line(0.207, 0.163, 0.01, drop=0.055, spread=1.0)
ribbon(P, pts, nrm, 0.034, 0.007, 'Leather', closed=True, tint=0.85)
buckle(P, V(-0.075, 0.032, 0.162), w=0.042, h=0.042, r=0.004, out=V(-0.35, 0, 1), mat='Brass')
for a in (1.05, 1.5):  # frog straps holding the scabbard
    p = V(math.sin(a) * 0.214, 0.01 - 0.055 * math.sin(a), math.cos(a) * 0.17); o = V(math.sin(a), 0, math.cos(a))
    ribbon(P, [p + V(0, 0.02, 0), p + o * 0.008 + V(0, -0.02, 0), p + o * 0.004 + V(0, -0.07, 0)], [o] * 3, 0.024, 0.006, 'Leather', tint=1.1)
pr = Matrix.Rotation(-0.75, 3, 'Y')  # belt pouch on the right hip, its flap closed with a toggle
pc = V(-0.158, -0.005, 0.142)
ellipsoid(P, pc, (0.052, 0.062, 0.03), 'Leather', seg=20, rings=12, rot=pr, tint=1.05, deform=lambda p: V(p.x * (1 + 1.6 * max(0, -p.y)), p.y, p.z))
ribbon(P, [pc + pr @ q for q in (V(0, 0.062, -0.012), V(0, 0.06, 0.016), V(0, 0.035, 0.031), V(0, 0.0, 0.037), V(0, -0.018, 0.037))],
       [pr @ q for q in (V(0, 1, 0.1), V(0, 1, 0.7), V(0, 0.4, 1), V(0, 0, 1), V(0, 0, 1))], 0.092, 0.005, 'Leather', tint=1.3)
stud(P, pc + pr @ V(0, -0.01, 0.041), pr @ V(0, 0, 1), r=0.008)
# rondel dagger across the small of the back
dg = Matrix.Rotation(-1.05, 3, 'Z'); db = V(-0.06, 0.03, -0.18)
D = lambda y: db + dg @ V(0, y, 0)
tube(P, [D(-0.02), D(-0.12), D(-0.21)], [(0.018, 0.012), (0.015, 0.011), (0.01, 0.008)], 'Leather', n=12, up_hint=V(0, 0, 1), tip=D(-0.23), tint=0.8)
tube(P, [D(-0.2), D(-0.225)], [(0.0125, 0.01), (0.009, 0.007)], 'Brass', n=12, up_hint=V(0, 0, 1), tip=D(-0.238))
tube(P, [D(y) for y in (-0.01, 0.02, 0.05, 0.085)], [(0.0105, 0.0105), (0.013, 0.013), (0.0105, 0.0105), (0.012, 0.012)], 'Leather', n=12, up_hint=V(0, 0, 1), tint=1.3)
for y in (-0.012, 0.092):
    ellipsoid(P, D(y), (0.026, 0.006, 0.026), 'Iron', seg=18, rings=6, rot=dg)
finalize(P, 'HipsMesh', hips)

# ------------------------------------------------------------------ spine: gambeson, brigandine, red chaperon, spaulders
P = Part()
ellipsoid(P, V(0, 0.575, 0), (0.088, 0.02, 0.085), 'Cloth', seg=24, rings=6)
for sx in (-1, 1):  # the padded shoulder: a ball joint the arm turns in, sloping up to the neck
    ellipsoid(P, V(sx * 0.252, 0.488, 0), (0.083, 0.08, 0.09), 'Cloth', seg=24, rings=14, tint=0.9)
    ellipsoid(P, V(sx * 0.15, 0.505, -0.008), (0.12, 0.052, 0.088), 'Cloth', seg=24, rings=12, rot=Matrix.Rotation(sx * -0.35, 3, 'Z'))
# brigandine: rows of steel plates riveted inside a dark leather coat; every row laps over the one below it
for r in range(1, 8):  # the top of the coat is under the chaperon
    y1 = 0.465 - 0.061 * r; y0 = y1 - 0.066
    rows = torso_rows(y1, y0, 5, 0.0)
    rows = [(y, rx + o, rf + o, rb + o) for (y, rx, rf, rb), o in zip(rows, (0.009, 0.0135, 0.017, 0.0195, 0.0185))]
    y, rx, rf, rb = rows[-1]; rows.append((y + 0.002, rx - 0.013, rf - 0.013, rb - 0.013))  # the edge turns under
    shell(P, rows, 'Brig', cols=56, pw=2.3, tint=1.0 + 0.07 * (r % 2), mod=lambda i, j, u, a, r=r: 1 + 0.006 * noise.noise(V(math.cos(a) * 4, r * 3.1, math.sin(a) * 4)))
    for j in range(15):  # rivets in threes, as on the Italian coats
        a = TAU * (j + 0.5 * (r % 2)) / 15
        if y1 > (0.36 if math.cos(a) > 0 else 0.30):
            continue  # hidden under the chaperon
        for da, dy in ((-0.045, 0.0), (0.045, 0.0), (0.0, -0.011)):
            p, o = on_torso(a + da, y1 - 0.024 + dy, 0.0165)
            stud(P, p, o)
# it closes down the front under a strip of leather and three buckled straps
fr = [on_torso(0.0, 0.0 + 0.05 * k, 0.021) for k in range(8)]
ribbon(P, [p for p, _ in fr], [o for _, o in fr], 0.05, 0.005, 'Brig', tint=1.25)
for y in (0.05, 0.15, 0.25):
    st = [on_torso(a, y, 0.027) for a in (-0.42, -0.21, 0.0, 0.21, 0.42)]
    ribbon(P, [p for p, _ in st], [o for _, o in st], 0.024, 0.005, 'Leather', tint=1.2)
    p, o = on_torso(0.2, y, 0.033); buckle(P, p, w=0.03, h=0.032, out=o, mat='Brass')
    p, o = on_torso(-0.36, y, 0.032); stud(P, p, o, r=0.006)
# a baldric from the right shoulder to the left hip, front and back
for a0, a1 in ((-0.8, 0.95), (math.pi + 0.7, math.pi - 0.95)):
    bl = [on_torso(a0 + (a1 - a0) * t, 0.385 - 0.385 * t, 0.012 + 0.017 * min(1.0, t * (4 if abs(a0) < 1 else 2))) for t in (k / 14 for k in range(15))]
    ribbon(P, [p for p, _ in bl], [o for _, o in bl], 0.044, 0.007, 'Leather', tint=1.05)
# The red chaperon, his outline from behind, which is how the game mostly sees him: a wool mantle lying over the
# shoulders in soft folds, its hem cut into leaf-shaped dags and hanging to a point down the back; the hood is thrown back
# into a deep roll round the neck. The spaulders sit on top of it.
back = lambda a: max(0.0, -math.cos(a))
side = lambda a: abs(math.sin(a))
DAGS = 18


def hem(u, a):
    t = ((a * DAGS / TAU) % 1.0) * 2 - 1
    drop = 0.02 + 0.045 * max(0.0, math.cos(a)) + 0.17 * back(a) ** 1.5 - 0.02 * side(a) ** 4
    return -drop * u ** 1.6 + 0.04 * abs(t) ** 1.7 * u ** 6


def fold(u, a):
    """The wool falls from the neck in uneven pleats, deepening toward the hem: +1 on a crest .. -1 in a valley."""
    w = a + 0.28 * math.sin(a * 2 + 0.7) + 0.16 * math.sin(a * 3 + 2.0) + 0.12 * math.sin(u * 3.0 + a)
    return (1 - 2 * abs(math.sin(w * 5.5)) ** 0.8) * (0.65 + 0.35 * math.sin(a * 2 + 1.1))


def folds(i, j, u, a):
    f = fold(u, a)
    return 1 + (0.115 if f > 0 else 0.115 - 0.075 * back(a) ** 0.5) * u ** 1.3 * f + 0.05 * u * noise.noise(V(math.sin(a) * 2.2, u * 2.5, math.cos(a) * 2.2 + 4))


shell(P, [(0.605, 0.090, 0.090, 0.092), (0.588, 0.120, 0.102, 0.112), (0.565, 0.168, 0.120, 0.135), (0.530, 0.214, 0.141, 0.160),
          (0.480, 0.243, 0.165, 0.190), (0.430, 0.252, 0.182, 0.207), (0.395, 0.255, 0.189, 0.212)], 'Sash',
      cols=DAGS * 9, n=16, mod=folds, dy=hem, pw=2.15,
      tint=lambda i, j, u: (0.95 + 0.30 * u * fold(u, TAU * j / (DAGS * 9))) * (1.0 - 0.32 * max(0.0, u - 0.75) / 0.25))


def cowl(a):  # (outward, height, thickness, tallness) of the thrown-back hood round the neck
    b = back(a) ** 0.8
    return 0.103 + 0.034 * b, 0.590 + 0.006 * side(a) - 0.005 * b, 0.020 + 0.035 * b, 0.022 + 0.038 * b


rows_, cols_ = 14, 64
vs, fs, ts, uvs = [], [], [], []
for j in range(cols_):
    a = TAU * j / cols_; R, y, w, h = cowl(a)
    for i in range(rows_):
        b = TAU * i / rows_
        crease = 1 + 0.10 * math.sin(b * 3 + a * 2.0 + 1.5 * math.sin(a * 3)) + 0.10 * noise.noise(V(math.sin(a) * 4, b, math.cos(a) * 4))
        rr = R + math.cos(b) * w * crease
        vs.append(V(math.sin(a) * rr, y + math.sin(b) * h * crease, math.cos(a) * rr)); ts.append(0.78 + 0.18 * max(0, math.sin(b)))
for j in range(cols_):
    for i in range(rows_):
        jn, i2 = (j + 1) % cols_, (i + 1) % rows_
        fs.append((j * rows_ + i, j * rows_ + i2, jn * rows_ + i2, jn * rows_ + i))
        U = lambda jj, ii: (jj / cols_ * 5, ii / rows_ * 1)
        uvs.append((U(j, i), U(j, i + 1), U(j + 1, i + 1), U(j + 1, i)))
P.add(vs, fs, 'Sash', ts, uvs)
lp = [V(0.0, 0.565, -0.185), V(0.012, 0.50, -0.212), V(0.02, 0.42, -0.226), V(0.026, 0.33, -0.226), V(0.022, 0.24, -0.215)]
lp = resample([tuple(q) for q in lp], 14); lp = [V(*q) for q in lp]  # the hood's tail (liripipe)
tube(P, lp, [(0.03 - 0.0013 * k, 0.015 - 0.0005 * k) for k in range(14)], 'Sash', n=14, up_hint=V(0, 0, 1), tip=lp[-1] + V(0, -0.025, 0.002), mod=lambda i, a: 1 + 0.09 * math.sin(a * 3 + i * 0.5), tint=0.84)
brooch = V(0.0, 0.575, 0.142)
ellipsoid(P, brooch, (0.02, 0.02, 0.007), 'Brass', seg=20, rings=8, rot=Matrix.Rotation(-0.5, 3, 'X'))
ellipsoid(P, brooch + V(0, 0.003, 0.006), (0.009, 0.009, 0.006), 'Iron', seg=12, rings=6)
for sx in (-1, 1):  # spaulders: a ridged cop over each shoulder joint; the lames below it move with the arm
    rot = Matrix.Rotation(sx * -0.6, 3, 'Z'); c = V(sx * 0.266, 0.507, 0)
    ridge = lambda th, ph: 1 + 0.05 * math.exp(-(math.cos(ph) / 0.13) ** 2) * math.sin(th)
    dome(P, c, (0.100, 0.080, 0.112), 'Steel', rot, th_max=1.7, seg=44, rings=11, mod=ridge)
    for ph in (0.0, math.pi / 2, math.pi, -math.pi / 2):
        d = V(math.sin(1.4) * math.sin(ph) * 0.100, math.cos(1.4) * 0.080, math.sin(1.4) * math.cos(ph) * 0.112)
        stud(P, c + rot @ d * 1.03, rot @ d.normalized(), r=0.0065)
finalize(P, 'SpineMesh', spine)

# ------------------------------------------------------------------ head: sculpted flesh, eyes, hair, beard
def thin(v, f, c, ratio):
    """Fewer triangles, spent where the surface curves (the sculpture comes off its grid far too dense)."""
    me = bpy.data.meshes.new('thin'); me.from_pydata(v.tolist(), [], f.tolist())
    a = me.color_attributes.new('C', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.concatenate([c, np.ones((len(c), 1))], 1).astype(np.float32).ravel())
    ob = bpy.data.objects.new('thin', me); scn.collection.objects.link(ob)
    m = ob.modifiers.new('thin', 'DECIMATE'); m.ratio = ratio
    q = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    v = np.array([p.co[:] for p in q.vertices], np.float32); q.calc_loop_triangles(); f = np.array([p.vertices[:] for p in q.loop_triangles]); c = np.array([p.color[:3] for p in q.color_attributes['C'].data], np.float32)
    bpy.data.objects.remove(ob); return v, f, c


P = Part()
HS = 1.05  # a touch over life size, to sit well on the armoured shoulders
skin, hair = flesh.head()
v, f, c = skin
v, f, c = thin(v, f, c, 0.065)
P.add([V(*q) * HS for q in v.tolist()], f.tolist(), 'Skin', c.tolist())
for hv, hf, shade, uv in hair:
    P.add([V(*q) * HS for q in hv.tolist()], hf.tolist(), 'Hair', (shade[:, None] * flesh.HAIR[None]).tolist(), uv.tolist())
for sx in (-1, 1):  # eyeballs: the iris and pupil are coloured into a fine disc facing forward
    vs, fs, cs = [], [], []; N = 28
    angs = [0.0, 0.10, 0.20, 0.24, 0.32, 0.42, 0.48, 0.53, 0.70, 1.0, 1.4, 1.9]
    for th in angs:
        for k in range(N):
            ph = TAU * k / N; d = V(math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th))
            vs.append((V(sx * flesh.EYE[0], flesh.EYE[1], flesh.EYE[2]) + d * flesh.EYE_R) * HS)
            ray = 0.8 + 0.4 * ((k * 7) % 5) / 5
            cs.append((0.003, 0.003, 0.003) if th < 0.22 else tuple(q * ray for q in (0.085, 0.075, 0.050)) if th < 0.45 else (0.025, 0.022, 0.018) if th < 0.5 else (0.52 - 0.06 * th, 0.46 - 0.10 * th, 0.41 - 0.11 * th))
    for i in range(len(angs) - 1):
        for k in range(N):
            k2 = (k + 1) % N; fs.append((i * N + k, (i + 1) * N + k, (i + 1) * N + k2, i * N + k2))
    P.add(vs, fs, 'Eye', cs)
finalize(P, 'HeadMesh', head)

# ------------------------------------------------------------------ arms: quilted sleeves, lames, couters, vambraces, bare hands
HAND = thin(*flesh.hand(), 0.06)
for side_, (sx, sh, el, ha) in arms.items():
    out = sx * math.pi / 2  # the angle that faces away from the body
    P = Part()
    for k in range(4):  # lames down the outside of the arm, each tucked under the one above
        y = 0.004 - 0.034 * k; r = 0.097 - 0.0035 * k
        shell(P, [(y, r - 0.004, r - 0.002, r - 0.002), (y - 0.022, r, r + 0.002, r + 0.002), (y - 0.043, r + 0.0015, r + 0.0035, r + 0.0035), (y - 0.047, r + 0.0045, r + 0.0065, r + 0.0065)], 'Steel',
              cols=26, a0=out - 1.5 + 0.1 * k, a1=out + 1.5 - 0.1 * k, thick=0.004, dy=lambda u, a: 0.036 * (abs(a - out) / 1.5) ** 5 * u, tint=1.0 - 0.03 * k)
        for s2 in (-1, 1):
            a = out + s2 * (1.22 - 0.1 * k); stud(P, V(math.sin(a) * (r + 0.004), y - 0.006, math.cos(a) * (r + 0.006)), V(math.sin(a), 0, math.cos(a)))
    pts, nrm = [], []
    for k in range(32):
        a = TAU * k / 32; pts.append(V(math.sin(a) * 0.080, -0.155, math.cos(a) * 0.081)); nrm.append(V(math.sin(a), 0, math.cos(a)))
    ribbon(P, pts, nrm, 0.02, 0.005, 'Leather', closed=True)  # the strap that holds them to the arm
    finalize(P, 'UpperArm' + side_, sh)

    P = Part()
    ellipsoid(P, V(0, -0.235, 0), (0.0285, 0.045, 0.0285), 'Skin', seg=20, rings=12, tint=(0.39, 0.198, 0.124))  # the end of the forearm, which the hand turns on
    # vambrace: a fluted steel gutter, flared at both ends, closed by two straps on the inside
    vb = [(-0.046, 0.071, 0.070, 0.069), (-0.054, 0.066, 0.065, 0.064), (-0.10, 0.0655, 0.0645, 0.0635), (-0.17, 0.0585, 0.0565, 0.057), (-0.222, 0.052, 0.050, 0.051), (-0.232, 0.055, 0.053, 0.054)]
    shell(P, vb, 'Steel', cols=36, n=10, thick=0.004, a0=out - 2.75, a1=out + 2.75,
          mod=lambda i, j, u, a: 1 + 0.05 * math.exp(-((a - out) / 0.10) ** 2) + 0.022 * (math.exp(-((a - out - 0.55) / 0.09) ** 2) + math.exp(-((a - out + 0.55) / 0.09) ** 2)))
    for y, r in ((-0.095, 0.0675), (-0.195, 0.0565)):
        pts, nrm = [], []
        for k in range(32):
            a = TAU * k / 32; pts.append(V(math.sin(a) * r, y, math.cos(a) * r)); nrm.append(V(math.sin(a), 0, math.cos(a)))
        ribbon(P, pts, nrm, 0.019, 0.005, 'Leather', closed=True)
        a = out + 0.95 * -sx; buckle(P, V(math.sin(a) * (r + 0.005), y, math.cos(a) * (r + 0.005)), w=0.022, h=0.026, r=0.0028, out=V(math.sin(a), 0, math.cos(a)), mat='Brass')
    # couter: a cup over the point of the elbow with a shell-shaped wing on the outside
    dome(P, V(0, 0, -0.012), (0.064, 0.056, 0.066), 'Steel', Matrix.Rotation(-math.pi / 2, 3, 'X'), th_max=1.35, seg=36, rings=10, mod=lambda th, ph: 1 + 0.05 * math.exp(-(math.sin(ph) / 0.14) ** 2) * math.sin(th))
    dome(P, V(sx * 0.052, 0, -0.012), (0.05, 0.016, 0.046), 'Steel', Matrix.Rotation(sx * -math.pi / 2, 3, 'Z'), th_max=1.5, seg=32, rings=7, mod=lambda th, ph: 1 + 0.06 * math.cos(ph * 8) * math.sin(th) ** 3)
    stud(P, V(sx * 0.069, 0, -0.012), V(sx, 0, 0), r=0.008)
    finalize(P, 'Forearm' + side_, el)

    P = Part()
    flip = np.array([sx, 1, 1], np.float32); v, f, c = HAND
    P.add([V(*q) for q in (v * flip).tolist()], (f if sx > 0 else f[:, ::-1]).tolist(), 'Skin', c.tolist())
    finalize(P, 'Hand' + side_ + 'Mesh', ha)

# ------------------------------------------------------------------ legs: poleyns, greaves, tall boots
for side_, (sx, hp, kn) in legs.items():
    P = Part()
    # boots: a soft tall shaft shaped by the calf, folded over below the knee, creased at the ankle
    slouch = lambda i, j, u, a: 1 + 0.05 * math.sin(u * 46 + 1.4 * math.sin(a + sx)) * math.exp(-((u - 0.86) / 0.13) ** 2) + 0.03 * noise.noise(V(math.cos(a) * 2, u * 8 + sx, math.sin(a) * 2))
    shell(P, [(0.0, 0.055, 0.056, 0.058), (-0.05, 0.060, 0.059, 0.066), (-0.12, 0.066, 0.060, 0.080), (-0.18, 0.064, 0.057, 0.079), (-0.25, 0.056, 0.053, 0.066), (-0.32, 0.048, 0.050, 0.053), (-0.37, 0.047, 0.055, 0.051), (-0.41, 0.049, 0.062, 0.060), (-0.44, 0.050, 0.06, 0.063)], 'Boot',
          cols=28, n=24, mod=slouch)
    shell(P, [(-0.035, 0.066, 0.064, 0.070), (-0.045, 0.073, 0.070, 0.080), (-0.075, 0.077, 0.073, 0.088), (-0.106, 0.079, 0.074, 0.093), (-0.108, 0.070, 0.066, 0.084)], 'Boot', cols=32, tint=1.25,
          mod=lambda i, j, u, a: 1 + 0.04 * u * math.sin(a * 5 + sx) + 0.03 * noise.noise(V(math.cos(a) * 3, u, math.sin(a) * 3)), dy=lambda u, a: 0.012 * u * math.sin(a * 2 + 1))
    # greave: a shin plate with a keel, over the boot
    shell(P, [(-0.085, 0.083, 0.083, 0.083), (-0.10, 0.080, 0.079, 0.079), (-0.18, 0.074, 0.070, 0.070), (-0.27, 0.063, 0.061, 0.061), (-0.335, 0.056, 0.059, 0.059), (-0.352, 0.059, 0.064, 0.064)], 'Steel', cols=28, n=10, a0=-1.35, a1=1.35, thick=0.004,
          mod=lambda i, j, u, a: 1 + 0.07 * math.exp(-(a / 0.13) ** 2), dy=lambda u, a: 0.014 * a * a * (u - 0.5))
    for y, rx, rf, rb in ((-0.135, 0.0785, 0.076, 0.087), (-0.29, 0.0625, 0.0625, 0.0635)):
        pts, nrm = [], []
        for k in range(36):
            a = TAU * k / 36; x, z = section(a, rx, rf, rb, 2.0); pts.append(V(x, y, z)); nrm.append(V(x, 0, z).normalized())
        ribbon(P, pts, nrm, 0.019, 0.005, 'Leather', closed=True)
        a = sx * 1.25; x, z = section(a, rx + 0.005, rf + 0.005, rb + 0.005, 2.0); buckle(P, V(x, y, z), w=0.022, h=0.026, r=0.0028, out=V(x, 0, z).normalized(), mat='Brass')
    # poleyn: a cup over the kneecap, a lame above and below, a wing on the outside
    front = Matrix.Rotation(math.pi / 2, 3, 'X')
    for yy, k in ((0.042, 0.93), (-0.042, 0.93)):
        shell(P, [(yy + 0.024, 0.066 * k, 0.07 * k, 0.07), (yy, 0.070 * k, 0.077 * k, 0.07), (yy - 0.024, 0.067 * k, 0.071 * k, 0.07)], 'Steel', cols=24, a0=-1.25, a1=1.25, thick=0.003, tint=0.95)
    dome(P, V(0, 0.002, 0.012), (0.064, 0.066, 0.056), 'Steel', front, th_max=1.35, seg=36, rings=10, mod=lambda th, ph: 1 + 0.06 * math.exp(-(math.sin(ph) / 0.14) ** 2) * math.sin(th))
    dome(P, V(sx * 0.057, 0.002, 0.012), (0.046, 0.014, 0.042), 'Steel', Matrix.Rotation(sx * -math.pi / 2, 3, 'Z'), th_max=1.5, seg=32, rings=7, mod=lambda th, ph: 1 + 0.06 * math.cos(ph * 8) * math.sin(th) ** 3)
    stud(P, V(sx * 0.072, 0.002, 0.012), V(sx, 0, 0), r=0.0075)
    # the foot: heel, instep and a blunt toe, flat underneath, on a leather sole with a low heel
    FT = [(-0.088, -0.402, 0.026, 0.03), (-0.075, -0.398, 0.042, 0.05), (-0.03, -0.388, 0.047, 0.062), (0.02, -0.388, 0.047, 0.062), (0.06, -0.402, 0.048, 0.048), (0.10, -0.412, 0.0505, 0.036), (0.14, -0.418, 0.0475, 0.028), (0.17, -0.423, 0.037, 0.021), (0.184, -0.427, 0.022, 0.013)]
    FT = resample(FT, 25)
    flat = lambda i, a: min(1.0, (0.436 + FT[i][1]) / max(1e-4, -math.sin(a) * FT[i][3])) if math.sin(a) < 0 else 1 + 0.03 * math.sin(i * 1.9) * math.exp(-((FT[i][0] - 0.085) / 0.035) ** 2)
    tube(P, [V(sx * 0.10 * max(0, z) * 0.6, y, z) for z, y, _, _ in FT], [(w, h) for _, _, w, h in FT], 'Boot', n=26, up_hint=V(0, 1, 0), mod=flat)
    SO = resample([(-0.09, 0.03), (-0.075, 0.044), (-0.02, 0.046), (0.04, 0.048), (0.10, 0.054), (0.145, 0.05), (0.178, 0.038), (0.192, 0.02)], 22)
    tube(P, [V(sx * 0.10 * max(0, z) * 0.6, -0.44, z) for z, _ in SO], [(w, 0.0065) for _, w in SO], 'Leather', n=14, up_hint=V(0, 1, 0), tint=0.55)
    tube(P, [V(0, -0.446, z) for z in (-0.088, -0.07, -0.03)], [(0.034, 0.006), (0.043, 0.006), (0.044, 0.006)], 'Leather', n=14, up_hint=V(0, 1, 0), tint=0.5)
    ank = [V(math.sin(a) * 0.0555, -0.375 + 0.018 * math.cos(a), math.cos(a) * 0.064 + 0.006) for a in (TAU * k / 32 for k in range(32))]
    ribbon(P, ank, [V(q.x, 0.012, q.z).normalized() for q in ank], 0.02, 0.005, 'Leather', closed=True, tint=0.95)  # ankle strap
    buckle(P, V(sx * 0.061, -0.375, 0.006), w=0.022, h=0.027, r=0.0028, out=V(sx, 0, 0), mat='Brass')
    finalize(P, 'Shin' + side_, kn)

finalize(B, 'Body', root)

# ------------------------------------------------------------------ sword (grip at origin, blade along +Z) and scabbard
P = Part()
GR = [V(0, 0, -0.105 + 0.0052 * k) for k in range(41)]
tube(P, GR, [(0.0165 + 0.0035 * math.sin(math.pi * k / 40),) * 2 for k in range(41)], 'Leather', n=14, up_hint=V(0, 1, 0), mod=lambda i, a: 1 + 0.07 * math.cos(i * 1.55 + a))  # cord-bound grip
ellipsoid(P, V(0, 0, 0.0), (0.0225, 0.0225, 0.006), 'Brass', seg=16, rings=6)
for z in (-0.105, 0.103):
    ellipsoid(P, V(0, 0, z), (0.0205, 0.0205, 0.006), 'Brass', seg=16, rings=6)
ellipsoid(P, V(0, 0, -0.135), (0.036, 0.015, 0.036), 'Iron', seg=28, rings=10, deform=lambda p: V(p.x, max(-0.011, min(0.011, p.y)), p.z))  # wheel pommel
for s2 in (-1, 1):
    ellipsoid(P, V(0, s2 * 0.0105, -0.135), (0.016, 0.004, 0.016), 'Brass', seg=16, rings=6)
GX = [(-0.142, -0.02, 0.012, 0.0135), (-0.13, -0.016, 0.0155, 0.015), (-0.10, -0.009, 0.0115, 0.0105), (-0.05, -0.002, 0.012, 0.0115), (0, 0, 0.0165, 0.017), (0.05, -0.002, 0.012, 0.0115), (0.10, -0.009, 0.0115, 0.0105), (0.13, -0.016, 0.0155, 0.015), (0.142, -0.02, 0.012, 0.0135)]
GX = resample(GX, 25)
tube(P, [V(x, y * 0.3, 0.117 - y * 0.9) for x, y, _, _ in GX], [(w, h) for _, _, w, h in GX], 'Iron', n=10, up_hint=V(0, 1, 0))  # cross-guard, its ends turned to the blade
# blade: lens-edged with a fuller down the first two thirds (a real groove), drawn out to a point
vs, fs, ts = [], [], []
BL = resample([(0.118, 0.0300), (0.4, 0.0272), (0.7, 0.0238), (0.86, 0.0205), (0.96, 0.0145), (1.02, 0.0075), (1.055, 0.0012)], 28)
for z, w in BL:
    f = max(0.0, min(1.0, (0.76 - z) / 0.08)); tk = 0.0062 * (0.45 + 0.55 * w / 0.03)
    g = tk * (1 - 0.62 * f)
    for x, y in ((-1, 0), (-0.42, tk * 0.86), (-0.27, tk * 0.94), (0, g), (0.27, tk * 0.94), (0.42, tk * 0.86), (1, 0), (0.42, -tk * 0.86), (0.27, -tk * 0.94), (0, -g), (-0.27, -tk * 0.94), (-0.42, -tk * 0.86)):
        vs.append(V(x * w, y, z)); ts.append(1.0)
for i in range(len(BL) - 1):
    for j in range(12):
        a, b = i * 12 + j, i * 12 + (j + 1) % 12
        fs.append((a, b, b + 12, a + 12))
P.add(vs, fs, 'Metal', ts)
finalize(P, 'Sword', None, subdiv_len=10)

P = Part()
SC = resample([(0.115, 0.040, 0.0165), (0.5, 0.036, 0.015), (0.9, 0.029, 0.013), (0.99, 0.022, 0.011)], 24)
tube(P, [V(0, 0, z) for z, _, _ in SC], [(w, t) for _, w, t in SC], 'Leather', n=20, up_hint=V(0, 1, 0), tip=V(0, 0, 1.03), mod=lambda i, a: 1 + 0.10 * math.exp(-(math.cos(a) / 0.16) ** 2), tint=0.75)
for z0, z1, w, t in ((0.108, 0.165, 0.044, 0.0205), (0.29, 0.315, 0.0415, 0.0195)):
    tube(P, [V(0, 0, z0), V(0, 0, z0 + 0.006), V(0, 0, z1 - 0.006), V(0, 0, z1)], [(w, t), (w + 0.002, t + 0.002), (w + 0.002, t + 0.002), (w, t)], 'Brass', n=20, up_hint=V(0, 1, 0))
tube(P, [V(0, 0, 0.88), V(0, 0, 0.886), V(0, 0, 0.96), V(0, 0, 1.01)], [(0.033, 0.0165), (0.034, 0.0175), (0.028, 0.015), (0.017, 0.011)], 'Brass', n=20, up_hint=V(0, 1, 0), tip=V(0, 0, 1.045))  # chape
finalize(P, 'Scabbard', None)

# ------------------------------------------------------------------ realism pass: baked AO + weathering into the vertex colours
bpy.context.view_layer.update()
REST = {n: bpy.data.objects[n].matrix_world.copy() for n in JOINTS}


def bake_and_weather():
    rest = {}
    pose = {'ShoulderL': (0, 0, 0.42), 'ShoulderR': (0, 0, -0.42), 'HipL': (0, 0, 0.1), 'HipR': (0, 0, -0.1)}  # open the arms so the torso isn't shadowed by them
    for k, (x, y, z) in pose.items():
        ob = bpy.data.objects[k]; rest[k] = tuple(ob.rotation_euler); ob.rotation_euler = (x, -z, y)
    for k, x in (('Sword', 10), ('Scabbard', 12)):
        bpy.data.objects[k].location = (x, 0, 0)  # out of the way, and out of each other's shadow
    # the body opens its arms the same way, vertex by vertex
    bpy.context.view_layer.update()
    body = bpy.data.objects['Body']; still = [v.co.copy() for v in body.data.vertices]
    M = [bpy.data.objects[n].matrix_world @ REST[n].inverted() for n in JOINTS]
    for v, d in zip(body.data.vertices, body.data.attributes['_SKIN'].data):
        a, b, w = d.vector; v.co = (M[round(a)] @ v.co) * (1 - w) + (M[round(b)] @ v.co) * w
    world = bpy.data.worlds.new('BakeWorld'); scn.world = world
    world.light_settings.distance = 0.12
    scn.render.engine = 'CYCLES'; scn.cycles.device = 'CPU'; scn.cycles.samples = 48
    scn.render.bake.target = 'VERTEX_COLORS'
    for ob in OBJS:
        ob.data.color_attributes.new('AO', 'FLOAT_COLOR', 'POINT')
        ob.data.color_attributes.active_color = ob.data.color_attributes['AO']
    bpy.ops.object.select_all(action='DESELECT')
    for ob in OBJS:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = OBJS[0]
    bpy.ops.object.bake(type='AO')
    for v, co in zip(body.data.vertices, still):
        v.co = co
    vals = [d.color[0] for ob in OBJS for d in ob.data.color_attributes['AO'].data]
    print('AO bake: min %.2f mean %.2f max %.2f' % (min(vals), sum(vals) / len(vals), max(vals)))
    bpy.context.view_layer.update()
    dust = Vector((0.78, 0.7, 0.58)); rust = Vector((0.8, 0.52, 0.36))
    for ob in OBJS:
        me = ob.data; col = me.color_attributes['Col'].data; ao = me.color_attributes['AO'].data
        vmat = [0] * len(me.vertices)
        for poly in me.polygons:
            for vi in poly.vertices:
                vmat[vi] = poly.material_index
        mw = ob.matrix_world
        for i, v in enumerate(me.vertices):
            w = mw @ v.co  # blender space, Z up
            a = ao[i].color[0]
            occ = 0.32 + 0.68 * (max(0.0, min(1.0, a)) ** 0.85)
            mat = MAT_ORDER[vmat[i]]
            if mat in ('Skin', 'Hair', 'Eye'):  # flesh stays clean, and light gets into its hollows
                col[i].color = (*(Vector(col[i].color[:3]) * (0.45 + 0.55 * min(1.0, a * 1.25))), 1.0); continue
            if mat in ('Steel', 'Brass'):
                occ = 0.5 + 0.5 * occ  # the lames slide in under the cops, so what's hidden here may show in a swing
                a = max(a, 0.35)
            c = Vector(col[i].color[:3]) * occ
            cloth = mat in ('Cloth', 'Sash', 'Hose')
            c *= 1 + 0.13 * noise.noise(w * 9.0) + 0.06 * noise.noise(w * 40.0)  # grime and blotches
            if cloth:  # sweat, rain and old stains, in broad patches
                k = max(0.0, noise.noise(w * 5.0 + Vector((3, 7, 1))) + 0.12) * 0.75
                c = Vector(ci * (1 - k + k * di) for ci, di in zip(c, (0.62, 0.52, 0.42)))
            if ob.name not in ('Sword', 'Scabbard'):
                k = max(0.0, min(1.0, (0.5 - w.z) / 0.45)) * 0.75  # road dust creeping up from the boots
                c = Vector(ci * (1 - k + k * di) for ci, di in zip(c, dust))
            if mat in ('Steel', 'Iron', 'Mail', 'Brass'):
                r = max(0.0, min(1.0, (1 - a) * 0.9 + 0.35 * noise.noise(w * 14.0)))  # rust settles where it stays damp
                c = Vector(ci * (1 - r + r * ri) for ci, ri in zip(c, rust))
            col[i].color = (*c, 1.0)
        me.color_attributes.remove(me.color_attributes['AO'])
        me.color_attributes.active_color = me.color_attributes['Col']
    for k, r in rest.items():
        bpy.data.objects[k].rotation_euler = r
    for k in ('Sword', 'Scabbard'):
        bpy.data.objects[k].location = (0, 0, 0)


bake_and_weather()

tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in OBJS)
print(f'HERO: {len(OBJS)} meshes, {tris} triangles')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
kw = dict(filepath=OUT, export_format='GLB', export_yup=True, export_apply=True, use_selection=False, export_cameras=False, export_lights=False, export_attributes=True, export_all_vertex_colors=False)
# by name: with 'ACTIVE' Blender 5.3 puts a plain white set first, and that is the one the game reads
bpy.ops.export_scene.gltf(**kw, export_vertex_color='NAME', export_vertex_color_name='Col')
print('EXPORTED', OUT, os.path.getsize(OUT), 'bytes')

if PREVIEW:
    os.makedirs(PREVIEW, exist_ok=True)
    sword = bpy.data.objects['Sword']; sword.parent = bpy.data.objects['HandR']; sword.location = (0, 0, 0)
    scab = bpy.data.objects['Scabbard']; scab.parent = hips; scab.location = G((0.22, 0.02, -0.04)); scab.rotation_euler = (2.45, 0, 0)
    pose = {'Spine': (0.1, 0.0, 0.22), 'ShoulderR': (-0.55, 0, -0.25), 'ElbowR': (-1.0, 0, 0), 'HandR': (0.45, 0, 0),
            'ShoulderL': (-0.35, 0, 0.28), 'ElbowL': (-0.9, 0, 0), 'HipL': (-0.32, 0, 0.06), 'KneeL': (0.42, 0, 0), 'HipR': (0.25, 0, -0.08), 'KneeR': (0.35, 0, 0)}
    for k, (x, y, z) in pose.items():  # game euler (x, y, z) -> blender: rotate about game Y == blender Z
        bpy.data.objects[k].rotation_euler = (x, -z, y)
    world = bpy.data.worlds.new('W'); scn.world = world; world.use_nodes = True
    world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.55, 0.62, 0.72, 1)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.7
    sun = bpy.data.objects.new('Sun', bpy.data.lights.new('Sun', 'SUN')); scn.collection.objects.link(sun)
    sun.data.energy = 4.0; sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    fill = bpy.data.objects.new('Fill', bpy.data.lights.new('Fill', 'SUN')); scn.collection.objects.link(fill)
    fill.data.energy = 1.5; fill.data.color = (0.6, 0.75, 1.0); fill.rotation_euler = (math.radians(60), 0, math.radians(200))
    floor = bpy.data.meshes.new('Floor'); fo = bpy.data.objects.new('Floor', floor); scn.collection.objects.link(fo)
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=4); bm.to_mesh(floor); bm.free()
    cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')); scn.collection.objects.link(cam); scn.camera = cam
    scn.render.engine = 'CYCLES'; scn.cycles.samples = 40; scn.cycles.device = 'CPU'
    scn.render.resolution_x, scn.render.resolution_y = 700, 900
    for name, pos, tgt in (('front3q', (1.6, -2.6, 1.5), (0, 0, 1.05)), ('back3q', (-1.8, 2.4, 1.6), (0, 0, 1.05)), ('face', (0.55, -1.25, 1.88), (0.06, 0, 1.79)), ('faceside', (1.3, -0.25, 1.85), (0.06, 0, 1.79)),
                           ('hands', (0.6, -1.0, 1.2), (-0.2, 0, 1.0))):
        cam.location = pos
        cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
        scn.render.filepath = os.path.join(PREVIEW, f'hero_{name}.png')
        bpy.ops.render.render(write_still=True)
    print('PREVIEW', PREVIEW)
