"""Builds the ogre: his shape (ogre_shape.py), thinned to a game mesh, wearing the paint of art/ogre, tied to joints.

Run:  python3 tools/build_ogre.py      (numpy, scipy, numba, scikit-image, Pillow, fast-simplification, xatlas, opencv-python-headless)

Writes models/ogre.glb and textures/ogre-color, -normal and -rough.jpg (green = roughness, blue = metal). Each vertex
follows up to three joints (_JOINT numbers from JOINTS, and their _WEIGHT), which are plain named nodes as in the other
models. `bind` on an arm's joint is its turn about Z in the painted pose; `grip` on HandR is where the fist holds the club.
Root nodes: Body (with Skin, Eyes and Pupils) and Club (grip at the origin, pointing along +Z).
"""
import json, os, struct, sys
import numpy as np, cv2, xatlas, fast_simplification
from PIL import Image
from scipy import ndimage as nd, sparse
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogre_shape as shape, ogre_views as view
from ogre_views import unit
HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ART = HOME + '/art/ogre/'
TRIANGLES, CLUB_TRIANGLES, ATLAS = 42000, 5000, 2048
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


# ------------------------------------------------------------------ shape
def no_eyes(p):
    d = shape.body(p); d[:, shape.MATS.index('eye')] = 9; return d


hv, hf, hm = shape.mesh(shape.body, *shape.BOX, .0055)          # fine, with the eyes: what the cameras saw
bv, bf, bm = shape.mesh(no_eyes, *shape.BOX, .0055)             # the same without them: what is thinned
cv, cf, cm = shape.mesh(shape.club, *shape.CLUB_BOX, .005)


HC = np.array([0, 1.90, .25])                                   # the head is blown up while he is thinned, so it keeps more triangles
_r = np.linspace(0, 3, 4000); _R = _r + 1.1 * .30 * (1 - np.exp(-(_r / .30) ** 2)) ** .5


def swell(p, a=_r, b=_R):
    d = p - HC; r = np.linalg.norm(d, axis=1, keepdims=True); return (HC + d / np.maximum(r, 1e-9) * np.interp(r, a, b)).astype(np.float32)


v, f = fast_simplification.simplify(swell(bv), bf, target_count=TRIANGLES, agg=3); v, f = swell(v, _R, _r), f.astype(np.int32)
c_v, c_f = fast_simplification.simplify(cv, cf, target_count=CLUB_TRIANGLES, agg=3); c_v = c_v.astype(np.float32)
print('triangles', len(f), len(c_f))

# ------------------------------------------------------------------ one texture sheet for both (the club's shells get their own corner)
OFF = np.array([0, 0, 50], np.float32)
av, af = np.vstack([v, c_v + OFF]), np.vstack([f, c_f + len(v)]).astype(np.uint32)
nrm = np.vstack([view.normals(v, f), view.normals(c_v, c_f)])
at = xatlas.Atlas()
at.add_mesh(av, af); co = xatlas.ChartOptions(); co.max_iterations = 2; po = xatlas.PackOptions(); po.resolution = ATLAS; po.padding = 5; po.bilinear = True
at.generate(co, po); vmap, faces, uv = at[0]; print('sheets', at.atlas_count, 'size', at.width, at.height, 'filled', round(at.utilization, 2))
faces = faces.astype(np.int32); P, N0 = av[vmap], nrm[vmap]; on_club = vmap >= len(v)

# every texel: where it is, which way the fine shape faces there, which material
uvp = np.column_stack([uv * ATLAS - .5, np.zeros(len(uv))]).astype(np.float64)
_, I, B = view.raster(uvp, faces, ATLAS, ATLAS)
m = I >= 0; T = faces[I[m]]; b = B[m][..., None]
p = (P[T] * b).sum(1); ns = unit((N0[T] * b).sum(1)); club = on_club[T[:, 0]]; p[club] -= OFF
fine_b, fine_c = view.normals(bv, bf), view.normals(cv, cf)


def fine(p, v, n, mat, k=4):
    d, i = cKDTree(v).query(p, k=k, workers=-1); w = 1 / (d + 1e-4); return unit((n[i] * w[..., None]).sum(1)), mat[i[:, 0]]


n = np.zeros_like(p); mat = np.zeros(len(p), int)
n[~club], mat[~club] = fine(p[~club], bv, fine_b, bm); n[club], mat[club] = fine(p[club], cv, fine_c, cm)


# ------------------------------------------------------------------ paint
def paint(name, cam, mesh, col, p, n, mat, mirror=False):
    """this picture's colour and relief at the points p, and how well it sees them"""
    V, F, Nh, M = mesh; guide, Z, seen, L = view.draw(V, F, Nh, col, cam); s = view.PX / cam[4]
    art = np.asarray(Image.open(ART + name + '.jpg').convert('RGB')).astype(np.float32)
    # image generation moves lines by a few pixels: find out where to, and look there
    g = lambda a: cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2GRAY); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(cv2.GaussianBlur(g(guide), (0, 0), 2), cv2.GaussianBlur(g(art), (0, 0), 2), None); flow = np.clip(cv2.GaussianBlur(flow, (0, 0), 9), -14, 14)
    yy, xx = np.mgrid[:view.PX, :view.PX].astype(np.float32); art = cv2.remap(art, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
    inside = nd.distance_transform_edt(seen)
    light = np.where(seen, L, 0); light = nd.gaussian_filter(light, 3) / np.maximum(nd.gaussian_filter(seen.astype(float), 3), .05)
    flat = art / 255 / np.clip(light, .55, 2)[..., None] ** .85                          # the paint without the light it was given
    grey = np.log(np.maximum(art.mean(2), 6)); relief = nd.gaussian_filter(grey, .8) - nd.gaussian_filter(grey, 7)
    gy, gx = np.gradient(relief); jump = nd.maximum_filter(np.abs(nd.gaussian_laplace(np.where(seen, Z, Z[seen].min()), 1.5)), 7)
    q = p * [-1, 1, 1] if mirror else p; nn = n * [-1, 1, 1] if mirror else n
    uvd = view.pixels(q, cam); at = [np.clip(uvd[:, 1], 0, view.PX - 1), np.clip(uvd[:, 0], 0, view.PX - 1)]; pick = lambda a: nd.map_coordinates(a, at, order=1)
    ok = (uvd[:, 0] > 6) & (uvd[:, 0] < view.PX - 7) & (uvd[:, 1] > 6) & (uvd[:, 1] < view.PX - 7)
    edge = np.minimum.reduce([uvd[:, 0], view.PX - uvd[:, 0], uvd[:, 1], view.PX - uvd[:, 1]])
    zb = nd.map_coordinates(np.where(seen, Z, -9), [np.round(at[0]), np.round(at[1])], order=0); facing = view.turned(nn, cam)[:, 2]
    w = np.clip((facing - .12) / .88, 0, 1) ** 3.5 * (uvd[:, 2] > zb - .014 - .02 * (1 - facing)) * ok * smooth(*((4, 16) if name[0] == 'h' else (1, 9)), pick(inside.astype(np.float32))) * smooth(6, 60, edge) * (1 - .85 * smooth(.012, .05, pick(jump.astype(np.float32))))
    C = np.stack([pick(flat[..., k]) for k in range(3)], 1)
    slope = np.stack([-pick(gx), pick(gy), np.zeros(len(p))], 1) * s / 420              # dark = deep
    slope = view.unturned(slope, cam); slope = slope * [-1, 1, 1] if mirror else slope
    return C, slope, w


def coat(views, mesh, col, p, n, mat, mats, tint, prefer):
    acc, rel, W = np.zeros((len(p), 3)), np.zeros((len(p), 3)), np.zeros(len(p)); base = tint / 255
    for name, cam, mirror in views:
        C, S, w = paint(name, cam, mesh, col, p, n, mat, mirror); w = w * prefer(name, p, mat, mirror)
        for k in range(len(mats)):                                                      # each picture chose its own shade: bring them together
            g = (mat == k) & (w > .05)
            if g.sum() > 300: C[mat == k] *= np.clip(np.average(base[g], axis=0, weights=w[g]) / np.average(C[g], axis=0, weights=w[g]), .4, 2.2)
        # a colour far from its material's is a line that slipped over an edge
        off = np.linalg.norm(np.log(np.maximum(C, .02)) - np.log(base), axis=1); w = w * (1 - .97 * smooth(1.0, 1.9, off))
        w = w * np.where(mat == 0, 1 - smooth(.86, .96, C[:, 2] / np.maximum(C[:, 1], .01)), 1) if 'skin' in mats else w   # grey on skin is background
        acc += C * w[:, None]; rel += S * w[:, None]; W += w
    k = smooth(.0, .06, W)[:, None]; W = np.maximum(W, 1e-6)[:, None]
    out = acc / W * k + base * .8 * (1 - k)
    # and what is left of the painted light, in patches wider than 8 cm, is pulled back towards the plain colour
    for m_ in range(len(mats)):
        g = mat == m_
        if g.sum() < 300: continue
        cell = np.round((p[g] - p.min(0)) / .03).astype(int) + 9; size = cell.max(0) + 10
        vol = lambda a: nd.gaussian_filter(np.bincount(np.ravel_multi_index(cell.T, size), a, np.prod(size)).reshape(size), 2)[tuple(cell.T)]
        n_ = vol(np.ones(g.sum())); out[g] *= np.stack([(vol(base[g, c]) / np.maximum(vol(out[g, c]), .01 * n_)) ** .65 for c in range(3)], 1)
    return out, rel / W * k


def prefer(name, p, mat, mirror):
    eye = shape.MATS.index('bone'); hd = smooth(1.70, 1.80, p[:, 1] - .25 * (p[:, 2] - .2)) * smooth(.46, .32, np.abs(p[:, 0])) * (mat != shape.MATS.index('iron'))
    if name[0] == 'h':
        g = hd * np.where(name == 'hfront', 5, 1.5) + (0 if mirror else .25 * (1 - hd)); g = g * np.where((mat == eye) & (name != 'hfront'), .1, 1)
        return g * (np.where(mat == 0, 1, .0) if mirror else 1)
    if name == 'top': return .5 * (1 - hd) + .04 * hd
    return (1 - .985 * hd) * (.12 if name in ('front', 'back') else 1)


hi_n, hc = view.normals(hv, hf), view.body_colours(hv, hm)
views = [(k, c, False) for k, c in view.VIEWS.items()] + [('hright', view.VIEWS['hright'], True)]   # his right cheek serves for both
colour, relief = np.zeros((len(p), 3)), np.zeros((len(p), 3)); q = ~club
colour[q], relief[q] = coat(views, (hv, hf, hi_n, hm), hc, p[q], n[q], mat[q], shape.MATS, view.body_colours(p[q].astype(np.float32), mat[q]), prefer)
colour[club], relief[club] = coat([(k, c, False) for k, c in view.CLUB_VIEWS.items()], (cv, cf, fine_c, cm), view.club_colours(cv, cm), p[club], n[club], mat[club], shape.CLUB, view.club_colours(p[club], mat[club]), lambda *a: 1)
navel = smooth(.055, .02, np.linalg.norm((p - [0, 1.075, .675]) * [1, 1, .6], axis=1))[:, None] * q[:, None]; colour = colour * (1 - navel) + view.PALE / 255 * .55 * navel; relief *= 1 - navel
mouth = q & (mat != shape.MATS.index('bone')); mouth[mouth] = shape.head(np.abs(p[mouth] * [1, 0, 0]).astype(np.float32) + (p[mouth] * [0, 1, 1]).astype(np.float32))[1] < .0035; colour[mouth] = np.array([.20, .05, .045]); relief[mouth] = 0

# ------------------------------------------------------------------ normals, in the sheet's own directions
e1, e2 = P[faces[:, 1]] - P[faces[:, 0]], P[faces[:, 2]] - P[faces[:, 0]]; u1, u2 = uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]
det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; det = np.where(np.abs(det) < 1e-14, 1e-14, det)[:, None]
tu, tv = (e1 * u2[:, 1:] - e2 * u1[:, 1:]) / det, (e2 * u1[:, :1] - e1 * u2[:, :1]) / det
nd_ = unit(n + np.clip(relief, -.9, .9)); tn = tu[I[m]]; tb = tv[I[m]]
tx = unit(tn - ns * (tn * ns).sum(1, keepdims=True)); ty = unit(tb - ns * (tb * ns).sum(1, keepdims=True))
tan = unit(np.stack([(nd_ * tx).sum(1), (nd_ * ty).sum(1), np.maximum((nd_ * ns).sum(1), .12)], 1))

skin = q & (mat == 0); colour[skin] = (colour[skin].mean(1, keepdims=True) * .2 + colour[skin] * .8) * [1.0, .96, .88]   # the game's grading makes colours stronger: start from a duller green

rough = np.select([mat == i for i in range(len(shape.MATS))], [.68, .35, .3, .5, .72, .95, .5, .95]); metal = np.where(mat == shape.MATS.index('iron'), .8, 0)
rough[club] = np.array([.85, .5, .8])[mat[club]]; metal[club] = np.array([0, .8, 0])[mat[club]]
lum = colour.mean(1); rough = np.clip(rough - .25 * (lum - nd.gaussian_filter1d(lum, 9)), .2, 1)


def sheet(vals, fill, size, name, q=88):
    im = np.zeros((ATLAS, ATLAS, 3), np.float32); im[m] = vals
    i = nd.distance_transform_edt(~m, return_distances=False, return_indices=True); im = im[i[0], i[1]]
    Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)).resize((size, size), Image.LANCZOS).save(f'{HOME}/textures/ogre-{name}.jpg', quality=q, subsampling=0 if name == 'normal' else 2)


sheet(colour, 0, ATLAS, 'color'); sheet(tan * .5 + .5, 0, ATLAS, 'normal', 85); sheet(np.stack([np.ones_like(rough), rough, metal], 1), 0, 1024, 'rough', 82)

# ------------------------------------------------------------------ joints
J = shape.JOINTS; JOINTS = list(J); PARENT = dict(Chest='Body', Belly='Body', Head='Chest', Jaw='Head', ShoulderL='Chest', ElbowL='ShoulderL', HandL='ElbowL', ShoulderR='Chest', ElbowR='ShoulderR', HandR='ElbowR', HipL='Body', KneeL='HipL', AnkleL='KneeL', HipR='Body', KneeR='HipR', AnkleR='KneeR')


def evened(W, p, faces, free, rounds=14):
    """the weights spread out over the surface where `free` allows, so nothing tears at an armpit or under the belly"""
    _, one = np.unique(np.round(p / 1e-4).astype(int), axis=0, return_inverse=True); one = one.ravel(); n = one.max() + 1; f = one[faces]   # points the texture sheet doubled count as one
    a, b = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).T; i, j = np.r_[a, b, np.arange(n)], np.r_[b, a, np.arange(n)]
    A = sparse.csr_matrix((np.ones(len(i)), (i, j)), (n, n)); A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A; V = np.zeros((n, W.shape[1])); V[one] = W; fr = np.zeros(n); fr[one] = free; fr = fr[:, None]
    for _ in range(rounds): V = V * (1 - fr) + (A @ V) * fr
    return V[one]


def weights(p, mat, faces):
    W = np.zeros((len(p), len(JOINTS))); k = {j: i for i, j in enumerate(JOINTS)}; M = lambda s: mat == shape.MATS.index(s); q = p.copy().astype(np.float32); q[:, 0] = np.abs(q[:, 0]); x, y, z = q.T; left = p[:, 0] > 0
    sh, el, wr = (np.array(J[j], np.float32) for j in ('ShoulderL', 'ElbowL', 'HandL')); ua, fa = unit(el - sh), unit(wr - el)
    line = np.minimum(shape.cap(q, sh, el, 0), shape.cap(q, el, wr + fa * .25, 0)); near = smooth(.36, .24, line)
    plate = M('iron') & (y > 1.45) & (p[:, 0] > .25)
    arm = near * smooth(-.10, .16, (q - sh) @ ua); arm[M('fur') | M('cloth')] = 0; arm[plate] = .85; arm = np.where(M('leather') & (x < .7), arm * .6, arm)
    elb = smooth(-.09, .09, (q - el) @ unit(ua + fa)) * (arm > .5); hand = smooth(-.045, .045, (q - wr) @ fa) * (arm > .5); elb[plate] = 0
    head = smooth(1.74, 1.90, y + .42 * (z - .10)) * smooth(.42, .30, x) * (1 - arm) * ~plate; head[M('leather')] = 0
    low = 1.861 - y; jaw = smooth(-.002, .006 + .09 * smooth(.09, .19, x) + .05 * smooth(.38, .24, z), low) * smooth(1.66, 1.77, y) * smooth(.14, .27, z); tusk = M('bone') & (y > 1.5); jaw[tusk] = 1; jaw[M('mouth')] = np.where(y < 1.861, 1, 0)[M('mouth')]
    jaw[y > 1.95] *= tusk[y > 1.95]
    leg = smooth(.78, .60, y) * (x < .62); leg[M('leather')] = 0; drop = smooth(.84, .42, y); leg = np.where(M('fur'), .8 * drop, leg); leg[(line < .2) & (x > .7)] = 0
    gut = smooth(.10, -.16, shape.ell(q, (0, 1.06, .40), (.52, .40, .36))) * smooth(-.02, .25, z); gut[M('fur') | (M('leather') & (y < .9)) | (M('iron') & (y < 1.2))] = 0; gut *= (1 - leg) * (1 - arm)
    side = smooth(-.22, .22, p[:, 0]) ; side = np.where(M('fur'), side, left)
    knee = smooth(.53, .41, y) * ~M('fur'); ank = smooth(.17, .09, y) * ~M('fur')
    for s, on in (('L', 1), ('R', 0)):
        a = arm * (left == on); W[:, k['Shoulder' + s]] = a * (1 - elb); W[:, k['Elbow' + s]] = a * elb * (1 - hand); W[:, k['Hand' + s]] = a * elb * hand
        l = leg * (side if on else 1 - side); W[:, k['Hip' + s]] = l * (1 - knee); W[:, k['Knee' + s]] = l * knee * (1 - ank); W[:, k['Ankle' + s]] = l * knee * ank
    rest = np.clip(1 - arm - leg - head, 0, 1); W[:, k['Head']] = head * (1 - jaw); W[:, k['Jaw']] = head * jaw; W[:, k['Belly']] = rest * gut * .85
    up = smooth(1.12, 1.48, y); W[:, k['Chest']] = rest * (1 - gut * .85) * up; W[:, k['Body']] = rest * (1 - gut * .85) * (1 - up)
    free = smooth(.95, .80, np.maximum(head, 0)) * ~plate * smooth(.25, .32, y) * (1 - np.maximum(hand, tusk)); W = evened(W, p, faces, free)
    i = np.argsort(-W, 1)[:, :3]; w = np.take_along_axis(W, i, 1); return i.astype(np.uint8), w / w.sum(1, keepdims=True)


bi = ~on_club; vm = bm[cKDTree(bv).query(P[bi], workers=-1)[1]]
skin_f = (np.cumsum(bi) - 1)[faces[bi[faces[:, 0]]]]; ji, jw = weights(P[bi], vm, skin_f)


# ------------------------------------------------------------------ glTF, written by hand: a few plain nodes and meshes
class Glb:
    def __init__(self): self.bin = b''; self.j = dict(asset=dict(version='2.0', generator='build_ogre.py'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], accessors=[], bufferViews=[], buffers=[], extensionsUsed=['KHR_mesh_quantization'], extensionsRequired=['KHR_mesh_quantization'])

    def acc(self, a, kind, norm=False, target=34962):
        ct = {'float32': 5126, 'uint8': 5121, 'int8': 5120, 'uint16': 5123, 'uint32': 5125}[a.dtype.name]; self.bin += b'\0' * (-len(self.bin) % 4); raw = a.tobytes()
        self.j['bufferViews'].append(dict(buffer=0, byteOffset=len(self.bin), byteLength=len(raw), target=target) | ({'byteStride': a.strides[0]} if target == 34962 else {})); self.bin += raw
        d = dict(bufferView=len(self.j['bufferViews']) - 1, componentType=ct, count=len(a), type=kind)
        if norm: d['normalized'] = True
        if kind == 'VEC3' and ct == 5126: d['min'], d['max'] = a.min(0).tolist(), a.max(0).tolist()
        self.j['accessors'].append(d); return len(self.j['accessors']) - 1

    def mesh(self, name, p, n, f, uv=None, ji=None, jw=None):
        n8 = np.zeros((len(n), 4), np.int8); n8[:, :3] = np.round(n * 127); A = dict(POSITION=self.acc(p.astype(np.float32), 'VEC3'), NORMAL=self.acc(n8, 'VEC3', True))
        if uv is not None: A['TEXCOORD_0'] = self.acc(np.round(uv * 65535).astype(np.uint16), 'VEC2', True)
        if ji is not None: z = np.zeros((len(ji), 1)); A['_JOINT'] = self.acc(np.hstack([ji, z]).astype(np.uint8), 'VEC4'); A['_WEIGHT'] = self.acc(np.round(np.hstack([jw, z]) * 255).astype(np.uint8), 'VEC4', True)
        fl = f.reshape(-1); fl = fl.astype(np.uint16 if fl.max() < 65535 else np.uint32); self.j['meshes'].append(dict(name=name, primitives=[dict(attributes=A, indices=self.acc(fl, 'SCALAR', target=34963))])); return len(self.j['meshes']) - 1

    def node(self, name, parent=None, **k):
        self.j['nodes'].append(dict(name=name, **k)); i = len(self.j['nodes']) - 1
        (self.j['scenes'][0]['nodes'] if parent is None else self.j['nodes'][parent].setdefault('children', [])).append(i); return i

    def save(self, path):
        self.j['buffers'] = [dict(byteLength=len(self.bin))]; js = json.dumps(self.j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); b = self.bin + b'\0' * (-len(self.bin) % 4)
        open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(b)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(b), 0x004E4942) + b)


def ball(c, r, squash=(1, 1, 1), n=14):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n), indexing='ij'); d = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1).reshape(-1, 3)
    q = np.arange((n - 1) * 2 * n).reshape(n - 1, 2 * n)[:, :-1].reshape(-1); f = np.vstack([np.stack([q, q + 1, q + 2 * n], 1), np.stack([q + 1, q + 2 * n + 1, q + 2 * n], 1)]); return d * r * np.array(squash) + c, unit(d / np.array(squash)), f


g = Glb(); ids = {}; turn = {}                                  # each arm bone's turn about Z in the painted pose, against hanging straight down
for j, k in (('ShoulderL', 'ElbowL'), ('ElbowL', 'HandL'), ('ShoulderR', 'ElbowR'), ('ElbowR', 'HandR')): d = np.array(J[k]) - np.array(J[j]); turn[j] = float(np.arctan2(d[0], -d[1]))
unspin = lambda v, a: np.array([v[0] * np.cos(a) + v[1] * np.sin(a), -v[0] * np.sin(a) + v[1] * np.cos(a), v[2]])
for j in JOINTS:
    pa = PARENT.get(j); t = np.array(J[j], float) - (np.array(J[pa], float) if pa else 0); ex = {}
    if j[:4] in ('Shou', 'Elbo'):
        ex['bind'] = round(turn[j] - turn.get(pa, 0), 4)
    if pa in turn: t = unspin(t, turn[pa])
    if j == 'HandR': ex['grip'] = [round(float(x), 4) for x in unspin(shape.GRIP * [-1, 1, 1] - np.array(J['HandR']), turn['ElbowR'])]
    ids[j] = g.node(j, ids.get(pa), translation=[round(float(x), 5) for x in t], **({'extras': ex} if ex else {}))
re = np.full(len(P), -1); re[bi] = np.arange(bi.sum()); rc = np.full(len(P), -1); rc[~bi] = np.arange((~bi).sum()); body_f = faces[bi[faces[:, 0]]]; club_f = faces[~bi[faces[:, 0]]]
g.node('Skin', ids['Body'], mesh=g.mesh('Skin', P[bi], N0[bi], re[body_f], uv[bi], ji, jw)); g.node('Club', mesh=g.mesh('Club', P[~bi] - OFF, N0[~bi], rc[club_f], uv[~bi]))
H = np.array(J['Head'])
for name, r, dz, sq in (('Eyes', .031, 0, (1, 1, 1)), ('Pupils', .0085, .0275, (.55, 1.25, .5))):
    parts = [ball(np.array([s * .076, 1.992, .372 + dz]) - H, r, sq) for s in (1, -1)]; k = len(parts[0][0]); g.node(name, ids['Head'], mesh=g.mesh(name, np.vstack([a[0] for a in parts]), np.vstack([a[1] for a in parts]), np.vstack([parts[0][2], parts[1][2] + k])))
g.save(HOME + '/models/ogre.glb'); print(JOINTS, os.path.getsize(HOME + '/models/ogre.glb'))
