"""Builds the archer and the wizard from their shape (cast_shape.py) and their painted sheets (art/<who>), as glTF.

Run:  python3.13 -m venv v && v/bin/pip install 'bpy==5.3.*' scipy Pillow numba && v/bin/python tools/build_cast.py -- archer
Writes models/<who>.glb and textures/<who>-color, -normal and -metal.jpg.

The shape is thinned to a game mesh, unwrapped, given its textures by projecting the painted views back on, and tied to the
same joints as the hero (see build_hero.py for what travels in the file), so every pose and strike of his fits them too. Here
each vertex also says which garment it is, so a robe hangs between both legs instead of splitting down the middle, and
_CLOTH says how much it swings (clothMotion in game.js).
"""
import bpy, bmesh, math, os, pathlib, sys
import numpy as np
from PIL import Image
from mathutils import Vector, Matrix
from scipy import ndimage as nd, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cast_shape as cs, cast_sheets as sheets, hero_maps as maps

ROOT = pathlib.Path(__file__).resolve().parent.parent
WHO = sys.argv[sys.argv.index('--') + 1]
TRIANGLES, ATLAS, LIFT = 52000, 2048, 0.045
bpy.ops.wm.read_factory_settings(use_empty=True); scn = bpy.context.scene
G = lambda v: Vector((v[0], -v[2], v[1]))
P_ = dict(Shoulder=tuple(cs.A), Elbow=tuple(cs.B), Hand=tuple(cs.H), Fist=tuple(cs.F), Hip=tuple(cs.HIP), Knee=tuple(cs.KNEE))
JOINTS = ['Hips', 'Spine', 'Neck', 'ShoulderL', 'ElbowL', 'HandL', 'ShoulderR', 'ElbowR', 'HandR', 'HipL', 'KneeL', 'HipR', 'KneeR']
ease = cs.ease


def joints():
    def empty(name, parent, offset, **extra):
        e = bpy.data.objects.new(name, None); scn.collection.objects.link(e); e.parent = parent; e.location = G(offset)
        for k, v in extra.items():
            e[k] = v
        return e
    root = empty('Hero', None, (0, 0, 0)); hips = empty('Hips', root, (0, 0.98, 0)); spine = empty('Spine', hips, (0, 0.1, 0))
    neck = empty('Neck', spine, (0, 1.545 + LIFT - 1.08, -0.01)); empty('Head', neck, (0, 0.085, 0))
    lean = lambda a, b: math.atan2(b[0] - a[0], a[1] - b[1]); upper, fore = lean(P_['Shoulder'], P_['Elbow']), lean(P_['Elbow'], P_['Hand'])
    for side, sx in (('L', 1), ('R', -1)):
        down = lambda a, b, t: Matrix.Rotation(-t, 3, 'Z') @ (Vector(P_[b]) - Vector(P_[a])); flip = lambda v: (v.x * sx, v.y, v.z)
        sh = empty('Shoulder' + side, spine, (sx * P_['Shoulder'][0], P_['Shoulder'][1] + LIFT - 1.08, P_['Shoulder'][2]), bind=sx * upper)
        el = empty('Elbow' + side, sh, flip(down('Shoulder', 'Elbow', upper)), bind=sx * (fore - upper))
        empty('Hand' + side, el, flip(down('Elbow', 'Hand', fore)), grip=list(flip(down('Hand', 'Fist', fore))))
        hp = empty('Hip' + side, hips, (sx * P_['Hip'][0], P_['Hip'][1] + LIFT - 0.98, P_['Hip'][2]))
        empty('Knee' + side, hp, (sx * (P_['Knee'][0] - P_['Hip'][0]), P_['Knee'][1] - P_['Hip'][1], P_['Knee'][2] - P_['Hip'][2]))
    return root


def follow(g, kind, link):
    """-> how much each point follows each joint, and how much it swings. `kind` names the garment of each point."""
    J = JOINTS.index; ax, y, z = np.abs(g[:, 0]), g[:, 1], g[:, 2]; W = np.zeros((len(g), 13)); is_ = lambda *k: np.isin(kind, k)
    p = np.stack([ax, y, z], 1); line = lambda o, e: (p - o) @ ((e - o) / np.linalg.norm(e - o)); a, b, h, f = cs.A, cs.B, cs.H, cs.F
    limb = is_('sleeve', 'bracer', 'hand', 'wrist', 'cuffband'); over = is_('mantle', 'cape', 'capeband')
    arm = np.where(limb, ease(line(a, b), -0.06, 0.07), np.where(over, 0.92 * ease(ax, 0.13, 0.27), 0.5 * ease(ax, 0.16, 0.24) * ease(y, 1.25, 1.36) * (y > 1.2)))
    arm = np.where(is_('hand', 'bracer', 'wrist', 'cuffband'), 1, arm)
    leg, skirt = is_('hose', 'boot', 'cuff', 'bootstrap', 'foot'), is_('robe', 'hem', 'stole', 'jerkin', 'tunic')
    part = ease(g[:, 0], -0.11, 0.11); lift = 0.9 * ease(-y, -0.93, -0.64) * skirt
    skull = np.where(is_('head', 'hat', 'hatband', 'brim'), 1, np.where(is_('hood'), ease(y, 1.53, 1.63), np.where(is_('beard'), ease(y, 1.22, 1.60), np.where(is_('hair'), ease(y, 1.40, 1.64), np.where(is_('neck', 'collar'), ease(y, 1.53, 1.64), 0)))))
    fore, hand, shin = ease(line(b, h), -0.045, 0.045), ease(line(h, f), -0.025, 0.020), ease(-y, -cs.KNEE[1] - 0.045, -cs.KNEE[1] + 0.045)
    trail = 0.45 * ease(-y, -0.52, -0.25)  # below the knee a robe goes partly with the shins
    for s, m, share in (('L', g[:, 0] >= 0, part), ('R', g[:, 0] < 0, 1 - part)):
        W[m, J('Shoulder' + s)] = (arm * (1 - fore))[m]; W[m, J('Elbow' + s)] = (arm * fore * (1 - hand))[m]; W[m, J('Hand' + s)] = (arm * fore * hand)[m]
        own = leg * m; W[:, J('Hip' + s)] = own * (1 - shin) + lift * share * (1 - trail); W[:, J('Knee' + s)] = own * shin + lift * share * trail
    rest = np.clip(1 - arm - leg - lift - skull, 0, 1); up = ease(y, 0.975, 1.095); W[:, 0], W[:, 1], W[:, 2] = rest * (1 - up), rest * up, skull
    swing = np.where(skirt, ease(-y, -0.85, -0.25) * 0.9, 0) + np.where(over, ease(-y, -1.46, -1.30) * (1 - ease(ax, 0.2, 0.3)) * 0.7, 0) + np.where(is_('beard'), ease(-y, -1.50, -1.18) * 0.6, 0) + np.where(is_('hair') & (z < 0), ease(-y, -1.56, -1.38) * 0.5, 0)
    A = sparse.coo_matrix((np.ones(len(link) * 2), (np.r_[link[:, 0], link[:, 1]], np.r_[link[:, 1], link[:, 0]])), shape=(len(g),) * 2).tocsr()
    A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(6):
        W = 0.5 * W + 0.5 * (A @ W); swing = 0.5 * swing + 0.5 * (A @ swing)
    return W, swing, A


# ------------------------------------------------------------------ the painted views
def border(im):
    """What of a painting is the plain ground behind them: what is nearly the corner's grey and joined to the edge."""
    ref = np.median(np.concatenate([im[:60, :60].reshape(-1, 3), im[:60, -60:].reshape(-1, 3)]), 0); like = np.abs(nd.gaussian_filter(im, (1, 1, 0)) - ref).max(-1) < 0.055
    lab, _ = nd.label(like); ids = np.unique(np.r_[lab[0], lab[:, 0], lab[:, -1]]); return np.isin(lab, ids[ids > 0])


class View:
    def __init__(self, name, yaw, file, v, tri, mirror=False):
        im = np.asarray(Image.open(file).convert('RGB'), np.float32) / 255; self.mirror = mirror; self.h, self.w = im.shape[:2]
        self.px = sheets.PX * 1000 / self.h; self.base = (sheets.BASE - 24) / 1000 * self.h; self.T = cs.turned(yaw)
        ids, self.deep, _ = cs.shoot(v, tri, yaw, self.px, self.w, self.h, self.base); here = ids >= 0
        far = nd.grey_dilation(np.where(here, self.deep, -9), footprint=np.ones((1, 61))); far = nd.grey_dilation(far, footprint=np.ones((61, 1)))  # what stands well in front was painted wider than it is
        self.deep = np.where(far > self.deep + 0.07, far, self.deep)
        if mirror:
            im = im[:, ::-1]
        good = nd.binary_erosion(~border(im), iterations=5) & nd.binary_erosion(here | (nd.distance_transform_edt(~here) < 25), iterations=1)  # 3 mm inside what is drawn
        i = nd.distance_transform_edt(~good, return_distances=False, return_indices=True); self.im = im[tuple(i)]
        lum = self.im @ np.array([0.3, 0.59, 0.11], np.float32); relief = nd.gaussian_filter(lum, 1.3) - nd.gaussian_filter(lum, 16); self.sy, self.sx = np.gradient(nd.gaussian_filter(relief, 0.8))

    def see(self, p, n):
        """-> how well points p facing n are seen, their colour and the slope the painting gives them (in the body's space)."""
        q = p @ self.T.T; c, r = q[:, 0] / self.px + self.w / 2, self.base - q[:, 1] / self.px; i, j = np.clip(np.round(r).astype(int), 0, self.h - 1), np.clip(np.round(c).astype(int), 0, self.w - 1)
        hid = np.clip((self.deep[i, j] - q[:, 2] - 0.006) / 0.008, 0, 1); facing = np.clip(n @ self.T[2], 0, 1)
        pick = lambda a: nd.map_coordinates(a, [r, c], order=1, mode='nearest'); col = np.stack([pick(self.im[..., k]) for k in range(3)], 1)
        return facing * (1 - hid), col, (-pick(self.sx)[:, None] * self.T[0] + pick(self.sy)[:, None] * self.T[1]) * 9.0


class Fist:
    """The hands are the hero's, so their colour comes from his drawing."""
    def __init__(self):
        self.im = maps.sheet('color', small=False) / 255

    def see(self, p, n):
        r = maps.SOLE - p[:, 1] / maps.PX; w = np.stack([np.clip(n[:, 2], 0.02, 1), np.clip(-n[:, 2], 0.02, 1)], 1) ** 4; w /= w.sum(1, keepdims=True); out = 0
        for k, c in enumerate((maps.FRONT + p[:, 0] / maps.PX, maps.BACK - p[:, 0] / maps.PX)):
            out = out + w[:, k:k + 1] * np.stack([nd.map_coordinates(self.im[..., a], [r, c], order=1) for a in range(3)], 1)
        return out


def fits(kind, c):
    """Whether colour c can be what this garment is made of: a sleeve must not be painted onto the coat beside it."""
    r, g, b = c.T; lum = c @ [0.3, 0.59, 0.11]; skin = (r > 1.35 * b) & (lum > 0.24); is_ = lambda *k: np.isin(kind, k); ok = np.ones(len(c), bool)
    ok &= ~(is_('hair', 'beard') & ((lum < 0.40) | (b > 1.12 * r) | (r > 1.35 * b)))
    ok &= ~(is_('robe', 'hem', 'stole', 'cape', 'capeband', 'sleeve', 'cuffband', 'hat', 'brim', 'collar') & (WHO == 'wizard') & (r > 1.10 * b))
    ok &= ~(is_('jerkin', 'belt') & ((lum > 0.36) | (g > r))) & ~(is_('pouch') & (r < 1.1 * b))
    return ok & ~(is_('hood', 'mantle') & (WHO == 'archer') & skin & (r > 1.15 * g) & (lum > 0.3))


def paint(p, n, kind, views, fist):
    """-> colour, slope and how sure of it, at points p that face n."""
    C = np.zeros((len(p), 3)); D = np.zeros((len(p), 3)); W = np.full(len(p), 1e-9)
    for name, view in views:
        w, c, d = view.see(p, n); w = w * (0.8 if 'side' in name else 1) * np.where(fits(kind, c), 1, 0.25); k = w ** 5; C += c * k[:, None]; D += d * k[:, None]; W += k
    C /= W[:, None]; D /= W[:, None]; sure = np.clip((W ** 0.2 - 0.22) / 0.2, 0, 1); m = kind == 'hand'
    if m.any():
        C[m] = fist.see(p[m], n[m]); D[m] = 0; sure[m] = 1
    return C, D * sure[:, None], sure


def build():
    root = joints(); s = getattr(cs, WHO)(cs.hero_field()); v, q, own, names = s.mesh(); del s; tri = np.concatenate([q[:, :3], q[:, [0, 2, 3]]]); print('shape: %d faces' % len(q))
    art = ROOT / 'art' / WHO; views = [('front', View('front', 0, art / 'front.jpg', v, tri)), ('back', View('back', np.pi, art / 'back.jpg', v, tri)),
                                     ('side', View('side', -np.pi / 2, art / 'side.jpg', v, tri)), ('side l', View('side l', np.pi / 2, art / 'side.jpg', v, tri, True))]
    me = bpy.data.meshes.new('Body'); me.from_pydata(np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).tolist(), [], q.tolist())
    ob = bpy.data.objects.new('Body', me); scn.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    face = np.isin(own, [names.index('head')]) & (v[:, 2] > 0.0); fine = np.isin(own, [names.index(k) for k in ('hand', 'hood', 'beard', 'hat', 'brim', 'hatband') if k in names])
    give = np.where(face, 0.10, np.where(fine, 0.5, 1.0)); vg = ob.vertex_groups.new(name='give')
    for w in np.unique(give):
        vg.add(np.flatnonzero(give == w).tolist(), float(w), 'REPLACE')
    d = ob.modifiers.new('thin', 'DECIMATE'); d.ratio = TRIANGLES / (2 * len(q)); d.vertex_group = 'give'; d.vertex_group_factor = 1.0
    bpy.ops.object.modifier_apply(modifier='thin'); ob.vertex_groups.clear()
    bm = bmesh.new(); bm.from_mesh(me); seen, lone = set(), []
    for a in bm.verts:
        if a in seen:
            continue
        part, todo = [], [a]; seen.add(a)
        while todo:
            b = todo.pop(); part.append(b)
            for e in b.link_edges:
                o = e.other_vert(b)
                if o not in seen:
                    seen.add(o); todo.append(o)
        if len(part) < 150:
            lone += part
    bmesh.ops.delete(bm, geom=lone, context='VERTS'); bmesh.ops.triangulate(bm, faces=bm.faces[:])
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me); bm.free(); me.validate(); me.update()

    nf = len(me.polygons); N = np.empty(nf * 3); me.polygons.foreach_get('normal', N); N = N.reshape(-1, 3); n = np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1)
    tri = np.array([p.vertices[:] for p in me.polygons]); co = np.array([p.co[:] for p in me.vertices]); g = np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1); link = np.array(me.edge_keys)
    kind = np.array(names)[own[cKDTree(v).query(g)[1]]]; W, swing, A = follow(g, kind, link); limb = np.array([0, 0, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5])[W.argmax(1)][tri[:, 0]]

    # unwrap: as in build_hero.py, each face lies flat in the view it faces most, limb by limb
    edges, pairs = {}, []
    for f in me.polygons:
        for k in f.edge_keys:
            if k in edges:
                pairs.append((edges[k], f.index))
            else:
                edges[k] = f.index
    pairs = np.array(pairs); own_ = np.stack([n[:, 2], -n[:, 2], n[:, 0], -n[:, 0], n[:, 1] * 0.8, -n[:, 1] * 0.8], 1); fc = own_
    for _ in range(14):
        t = fc.copy()
        for a in (0, 1):
            np.add.at(t, pairs[:, a], fc[pairs[:, 1 - a]] * 0.8)
        fc = t / 3.4 * 0.75 + 0.25 * own_
    view = fc.argmax(1)
    for _ in range(30):
        same = (view[pairs[:, 0]] == view[pairs[:, 1]]) & (limb[pairs[:, 0]] == limb[pairs[:, 1]]); e = pairs[same]
        k, piece = csgraph.connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nf, nf)), directed=False)
        small = np.bincount(piece)[piece] < 60; vote = np.zeros((nf, 36))
        for a in (0, 1):
            i, o = pairs[:, a], pairs[:, 1 - a]; ok = small[i] & ((view[i] != view[o]) | (limb[i] != limb[o])); i, o = i[ok], o[ok]; np.add.at(vote, (i, view[o] * 6 + limb[o]), np.maximum(own_[i, view[o]], 0.01))
        go = vote.max(1) > 0; best = vote[go].argmax(1); view[go], limb[go] = best // 6, best % 6
    lost = np.take_along_axis(own_, view[:, None], 1)[:, 0] < 0.2; view[lost] = own_[lost].argmax(1); print('unwrapped in %d pieces' % k)
    fk = kind[tri[:, 0]]; c = g[tri].mean(1); inner = np.zeros(nf, bool)
    zoom = np.where((fk == 'head') & (c[:, 2] > 0.02), 2.1, np.where(np.isin(fk, ['hand', 'hood', 'beard', 'hatband']), 1.25, 1.0))
    flat = [lambda p: (p[..., 0], p[..., 1]), lambda p: (-p[..., 0], p[..., 1]), lambda p: (-p[..., 2], p[..., 1]), lambda p: (p[..., 2], p[..., 1]), lambda p: (p[..., 0], -p[..., 2]), lambda p: (p[..., 0], p[..., 2])]; uv = np.empty((nf, 3, 2))
    for k in range(6):
        m = view == k; uv[m] = np.stack(flat[k](g[tri[m]]), -1) * zoom[m][:, None, None] * 0.2 + np.stack([k * 3 + limb[m] * 0.5, limb[m] * 3], 1)[:, None]
    layer = me.uv_layers.new(name='UVMap'); layer.data.foreach_set('uv', uv.ravel())
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True, margin=0.0015, margin_method='FRACTION', shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT')
    uv = np.empty(nf * 6); me.uv_layers[0].data.foreach_get('uv', uv); textures(g, tri, uv.reshape(nf, 3, 2), me, kind, A, views)

    top = np.argsort(-W, 1)[:, :3]; w = np.take_along_axis(W, top, 1); w /= w.sum(1, keepdims=True)
    for name, a in (('_JOINT', top), ('_WEIGHT', w), ('_SWING', np.repeat(swing[:, None], 3, 1))):
        me.attributes.new(name, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', a.astype(np.float32).ravel())
    ob.parent = root; ob.matrix_parent_inverse = Matrix(); ob.location = G((0, LIFT, 0)); me.materials.append(bpy.data.materials.new('Body'))
    me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); return ob


def textures(g, tri, uv, me, kind, A, views):
    T = np.full((ATLAS, ATLAS), -1, np.int32); px = uv * [ATLAS, -ATLAS] + [0, ATLAS] - 0.5
    flat = np.concatenate([px.reshape(-1, 2), np.zeros((len(tri) * 3, 1))], 1); T, _, L = cs._fill(flat.astype(np.float64), np.arange(len(tri) * 3).reshape(-1, 3), ATLAS, ATLAS)
    on = T >= 0; t = T[on]; l = L[on][..., None]; print('atlas %.0f %% used' % (100 * on.mean()))
    vn = np.array([p.normal[:] for p in me.vertices]); vn = np.stack([vn[:, 0], vn[:, 2], -vn[:, 1]], 1); soft = vn
    for _ in range(3):
        soft = 0.5 * soft + 0.5 * (A @ soft)
    soft /= np.maximum(np.linalg.norm(soft, axis=1, keepdims=True), 1e-9); at = lambda a: (a[tri[t]] * l).sum(1)
    fist = Fist(); near, _, sure = paint(g, soft, kind, views, fist); sure = sure * (fits(kind, near) | (kind == 'hand')); fill, k = near * sure[:, None], sure.copy()
    link = np.array(me.edge_keys); link = link[kind[link[:, 0]] == kind[link[:, 1]]]; near_ = sparse.coo_matrix((np.ones(len(link) * 2), (np.r_[link[:, 0], link[:, 1]], np.r_[link[:, 1], link[:, 0]])), shape=(len(g),) * 2).tocsr()
    A = sparse.diags(1 / np.maximum(np.asarray(near_.sum(1)).ravel(), 1)) @ near_
    for _ in range(400):  # what no view shows takes the colour of what lies beside it on the same garment
        fill = A @ fill * 0.999 + near * sure[:, None] * 0.2; k = A @ k * 0.999 + sure * 0.2
    fill /= np.maximum(k, 1e-6)[:, None]
    P, N, F = at(g), at(vn), at(soft); N /= np.linalg.norm(N, axis=1, keepdims=True); F /= np.linalg.norm(F, axis=1, keepdims=True)
    here = kind[tri[t, L[on].argmax(1)]]; col, slope, sure = paint(P, F, here, views, fist); sure = np.where(fits(here, col) | (here == 'hand'), sure, 0); col = col * sure[:, None] + at(fill) * (1 - sure[:, None])
    e1, e2 = g[tri[:, 1]] - g[tri[:, 0]], g[tri[:, 2]] - g[tri[:, 0]]; d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9); side = lambda a: unit(a[t] - N * (a[t] * N).sum(1, keepdims=True))
    R, U = side((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det), side((e2 * d1[:, :1] - e1 * d2[:, :1]) / det); nor = unit(N + slope); nor = unit(np.stack([(nor * R).sum(1), (nor * U).sum(1), np.maximum((nor * N).sum(1), 0.3)], 1))
    near = here; rough = np.select([np.isin(near, ['head', 'hand', 'neck']), np.isin(near, ['belt', 'boot', 'foot', 'bracer', 'jerkin', 'cuff', 'hatband', 'book', 'pouch'])], [0.66, 0.74], 0.92); met = np.where(near == 'buckle', 0.7, 0.0); rough = np.where(near == 'buckle', 0.5, rough)
    grow = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)

    def save(name, a, q):
        im = np.zeros((ATLAS, ATLAS, 3)); im[on] = a; im = im[tuple(grow)]
        Image.fromarray(np.uint8(np.clip(im * 255 + 0.5, 0, 255))).save(ROOT / 'textures' / f'{WHO}-{name}.jpg', quality=q, subsampling=0 if name == 'normal' else 2)
    save('color', col, 87); save('normal', nor * 0.5 + 0.5, 85); save('metal', np.stack([np.zeros(len(met)), rough, met], 1), 80)


def bake(ob):
    """Contact shadows, into the vertex colours."""
    scn.world = bpy.data.worlds.new('World'); scn.world.light_settings.distance = 0.10; scn.render.engine = 'CYCLES'; scn.cycles.device = 'CPU'; scn.cycles.samples = 48; scn.render.bake.target = 'VERTEX_COLORS'
    me = ob.data; me.color_attributes.active_color = me.color_attributes['Col']; bpy.ops.object.bake(type='AO'); a = np.empty(len(me.vertices) * 4, np.float32); d = me.color_attributes['Col'].data
    d.foreach_get('color', a); k = 0.45 + 0.55 * np.minimum(1, np.clip(a.reshape(-1, 4)[:, 0], 0, 1) * 1.35); d.foreach_set('color', np.stack([k, k, k, np.ones_like(k)], 1).astype(np.float32).ravel())


ob = build(); bake(ob); print('%s: %d triangles' % (WHO.upper(), len(ob.data.polygons)))
bpy.ops.export_scene.gltf(filepath=str(ROOT / 'models' / f'{WHO}.glb'), export_format='GLB', export_yup=True, export_apply=True, export_cameras=False, export_lights=False, export_extras=True,
                          export_attributes=True, export_all_vertex_colors=False, export_vertex_color='NAME', export_vertex_color_name='Col')
