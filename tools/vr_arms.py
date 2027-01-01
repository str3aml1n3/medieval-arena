"""The hands and forearms seen in VR, built from the pictures in art/vr-arms.

    python3 tools/vr_arms.py            -> models/vr-arms.glb, textures/vr-*.jpg   (about 1 min; pip: numpy opencv-python-headless pygltflib)

Hand: the rigged hand of the WebXR input profiles (art/vr-arms/generic-hand.glb, MIT) carries the 25 joints a headset tracks. The four
photographs of a hand (back, palm, thumb's side, little finger's side) were made over its outline, so each skin point can look itself up.
Sleeves: no model at all to begin with. Outline of the pictures = width and depth of the sleeve at each step along the arm, their light
and dark = folds, straps and dents. Every picture is read by its own outline, so small disagreements between the sides do no harm.
Axes, for a right arm: fingers -Y, elbow +Y, thumb -Z, back of the hand +X (the same as WebXR's grip space)."""
import os, sys, numpy as np, cv2, pygltflib
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); ART = os.path.join(ROOT, 'art', 'vr-arms')
SIDES = {'back': (0, 1), 'palm': (0, -1), 'thumb': (2, -1), 'pinky': (2, 1)}   # axis looked along, side seen
PX, Y0, W, H = 2900, -0.136, 1344, 768            # sleeve pictures: pixels per metre, y at the right edge
HPX, HY0, HW, HH = 5400, -0.142, 1216, 1024       # hand pictures
WRIST = 0.0558                                     # y of the wrist joint
def middle(y): t = np.clip((y - .06) / .15, 0, 1); return .0300 + .006 * t, .0118 - .0033 * t    # the arm's middle line, x and z

# ---------------------------------------------------------------- mesh in and out
def load(path):
    g = pygltflib.GLTF2().load(path); b = g.binary_blob()
    def acc(i):
        a = g.accessors[i]; v = g.bufferViews[a.bufferView]; n = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a.type]
        t = {5126: 'f4', 5123: 'u2', 5121: 'u1', 5125: 'u4'}[a.componentType]; s = v.byteStride or np.dtype(t).itemsize * n; o = (v.byteOffset or 0) + (a.byteOffset or 0)
        return np.stack([np.frombuffer(b, t, n, o + k * s) for k in range(a.count)])
    p = g.meshes[0].primitives[0]; A = p.attributes; sk = g.skins[0]
    return dict(P=acc(A.POSITION).astype(float), N=acc(A.NORMAL).astype(float), UV=acc(A.TEXCOORD_0).astype(float), J=acc(A.JOINTS_0).astype(int), W=acc(A.WEIGHTS_0).astype(float),
                F=acc(p.indices).reshape(-1, 3).astype(int), bones=[g.nodes[i] for i in sk.joints])

def split(m):
    """every triangle in four, the new corners lifted onto the curve its normals describe"""
    P, N, UV, F = m['P'], m['N'], m['UV'], m['F']; nb = len(m['bones']); S = np.zeros((len(P), nb))
    for k in range(4): np.add.at(S, (np.arange(len(P)), m['J'][:, k]), m['W'][:, k])
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); U, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.reshape(3, -1) + len(P)
    a, b = U[:, 0], U[:, 1]; mid = (P[a] + P[b]) / 2
    on = lambda i: mid - ((mid - P[i]) * N[i]).sum(1, keepdims=True) * N[i]
    mid = mid * .35 + (on(a) + on(b)) / 2 * .65; n = N[a] + N[b]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    S = np.r_[S, (S[a] + S[b]) / 2]; J = np.argsort(-S, 1)[:, :4]; w = np.take_along_axis(S, J, 1); w /= w.sum(1, keepdims=True)
    ab, bc, ca = inv; A, B, C = F.T
    return dict(P=np.r_[P, mid], N=np.r_[N, n], UV=np.r_[UV, (UV[a] + UV[b]) / 2], J=J, W=w, bones=m['bones'],
                F=np.concatenate([np.c_[A, ab, ca], np.c_[ab, B, bc], np.c_[ca, bc, C], np.c_[ab, bc, ca]]))

def raster(xy, z, F, at, w, h):
    Z = np.full((h, w), -1e9); O = np.zeros((h, w, at.shape[1])); M = np.zeros((h, w), bool)
    for a, b, c in F:
        A, B, C = xy[a], xy[b], xy[c]; d = (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])
        if abs(d) < 1e-12: continue
        x0, x1 = max(int(min(A[0], B[0], C[0])), 0), min(int(max(A[0], B[0], C[0])) + 2, w); y0, y1 = max(int(min(A[1], B[1], C[1])), 0), min(int(max(A[1], B[1], C[1])) + 2, h)
        if x0 >= x1 or y0 >= y1: continue
        X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        u = ((B[0] - X) * (C[1] - Y) - (B[1] - Y) * (C[0] - X)) / d; v = ((C[0] - X) * (A[1] - Y) - (C[1] - Y) * (A[0] - X)) / d; t = 1 - u - v
        zz = u * z[a] + v * z[b] + t * z[c]; m = (u >= -1e-6) & (v >= -1e-6) & (t >= -1e-6) & (zz > Z[y0:y1, x0:x1])
        if m.any(): Z[y0:y1, x0:x1][m] = zz[m]; O[y0:y1, x0:x1][m] = (u[..., None] * at[a] + v[..., None] * at[b] + t[..., None] * at[c])[m]; M[y0:y1, x0:x1][m] = True
    return Z, O, M

# ---------------------------------------------------------------- pictures
lab = lambda im: cv2.cvtColor(im.astype('f4') / 255, cv2.COLOR_BGR2LAB)
bgr = lambda l: np.clip(cv2.cvtColor(l.astype('f4'), cv2.COLOR_LAB2BGR) * 255, 0, 255)
def cut(im, sure, away, soft=23):
    m = np.full(im.shape[:2], cv2.GC_PR_FGD, np.uint8); m[away] = cv2.GC_BGD; m[sure] = cv2.GC_FGD
    cv2.setRNGSeed(1); cv2.grabCut(im, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    return cv2.morphologyEx(((m == 1) | (m == 3)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((soft, soft)))
def spread(im, mask):
    """colours run on past the edge of what was cut out, so that no grey gets onto the model"""
    _, lb = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    col = np.zeros((lb.max() + 1, 3)); col[lb[mask]] = im[mask]; return np.where(mask[..., None], im, col[lb])
def look(im, x, y, how=cv2.INTER_LINEAR):
    return np.concatenate([cv2.remap(im, a[None], b[None], how, borderMode=cv2.BORDER_REPLICATE)[0] for a, b in zip(np.array_split(x, len(x) // 30000 + 1), np.array_split(y, len(x) // 30000 + 1))])
def normals(h, sx, sy, k, wrap=False):
    """height in metres -> tangent picture; sx, sy metres per pixel"""
    p = np.pad(h, ((1, 1), (1, 1)), 'edge')
    if wrap: p[1:-1, 0], p[1:-1, -1] = h[:, -1], h[:, 0]
    dx = (p[1:-1, 2:] - p[1:-1, :-2]) / (2 * sx) * k; dy = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * sy) * k
    n = np.dstack([-dx, dy, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2, keepdims=True); return (n[..., ::-1] * .5 + .5) * 255
def save(name, im, q=88): cv2.imwrite(os.path.join(ROOT, 'textures', f'vr-{name}.jpg'), np.clip(im, 0, 255).astype(np.uint8), [1, q]); print('textures/vr-%s.jpg' % name)

# ---------------------------------------------------------------- the hand
def project(P, side):
    ax, s = SIDES[side]; o = 2 - ax; c = .0085 if o == 2 else .0395
    return np.c_[HW - (P[:, 1] - HY0) * HPX, HH / 2 + (1 if o == 2 else -1) * (P[:, o] - c) * HPX], P[:, ax] * s
def hand(size=1024):
    m = load(os.path.join(ART, 'generic-hand.glb')); m = split(m); P, N, F = m['P'], m['N'], m['F']
    _, at, on = raster(m['UV'] * size, P[:, 0] * 0, F, np.c_[P, N], size, size); p, n = at[on][:, :3], at[on][:, 3:]; n /= np.linalg.norm(n, axis=1, keepdims=True)
    col = np.zeros((len(p), 3)); tot = np.zeros(len(p)); ref = None
    for side, (ax, s) in SIDES.items():
        im = cv2.imread(os.path.join(ART, f'hand-{side}.jpg')); xy, z = project(P, side); Z, _, seen = raster(xy, z, F, P[:, :1], HW, HH)
        inner = cv2.erode(seen.astype(np.uint8), np.ones((15, 15))) > 0
        fg = cut(im, cv2.erode(seen.astype(np.uint8), np.ones((31, 31))) > 0, ~(cv2.dilate(seen.astype(np.uint8), np.ones((25, 25))) > 0), 5) > 0
        L = lab(im); q = inner & (cv2.erode(fg.astype(np.uint8), np.ones((15, 15))) > 0) & (L[..., 1] + L[..., 2] > 12);   # grey in the skin is background looking in
        mean = L[q].mean(0)
        if ref is None: ref = mean
        L = L + (ref - mean) * (.75 if ax == 0 else 1)                     # four pictures, one skin; the palm may stay a little paler
        low = cv2.GaussianBlur(np.where(q, L[..., 0], 0), (0, 0), 70) / np.maximum(cv2.GaussianBlur(q.astype(float), (0, 0), 70), 1e-3)
        L[..., 0] += (ref[0] - low) * .55                                   # the studio's light comes off, the game has its own
        im = spread(bgr(L), q); t, d = project(p, side); mx, my = t[:, 0].astype('f4') - .5, t[:, 1].astype('f4') - .5
        got = look(im.astype('f4'), mx, my); zz = look(Z.astype('f4'), mx, my, cv2.INTER_NEAREST); free = np.clip(1 - (zz - d - .0012) / .002, 0, 1)
        f = np.clip(n[:, ax] * s, 0, 1); w = (f ** 2 + .004) * free + 1e-6 if ax == 0 else np.clip((f - .72) / .2, 0, 1) ** 2 * 3 * free * (p[:, 1] > (-.022 if side == 'pinky' else .0))
        if side == 'thumb': w *= np.clip((p[:, 1] - .005) / .02, 0, 1)
        if side == 'pinky': w *= np.clip((p[:, 1] + .022) / .02, 0, 1)
        col += got * w[:, None]; tot += w
    T = np.zeros((size, size, 3)); T[on] = col / tot[:, None]; T = spread(T, on)
    g = cv2.cvtColor(T.astype('f4') / 255, cv2.COLOR_BGR2GRAY); hi = cv2.GaussianBlur(g, (0, 0), 1) - cv2.GaussianBlur(g, (0, 0), 9)
    save('hand-color', T); save('hand-normal', normals(hi * .0035, .00019, .00019, 1), 90)
    m['P'][:, 1] += np.clip((P[:, 1] - .0695) / .001, 0, 1) * .03; return m        # the stump reaches well into the sleeve

# ---------------------------------------------------------------- the sleeves
# x1: pixel where the cuff ends, x0: where the part used begins; fold: how deep light and dark are (m); pad: how the cloth goes on round the elbow
SLEEVES = {'sword': dict(x0=44, x1=792, fold=.0035, band=170), 'archer': dict(x0=16, x1=756, fold=.007, band=180), 'wizard': dict(x0=4, x1=804, fold=.009, band=420)}
def outline(im, x1):
    sure = np.zeros((H, W), bool); sure[280:490, :x1 - 30] = True; away = np.zeros((H, W), bool); away[:140] = away[625:] = True; away[:, x1 + 120:] = True
    f = cut(im, sure, away); f[:, x1:] = 0; top = f.argmax(0)[:x1].astype(float); bot = (H - f[::-1].argmax(0))[:x1].astype(float)
    def calm(a):   # knots that stand out are not the sleeve
        r = np.array([np.median(a[max(0, i - 35):i + 36]) for i in range(len(a))]); a = np.clip(a, r - 9, r + 9); return cv2.GaussianBlur(a[None].astype('f4'), (0, 0), 7, borderType=cv2.BORDER_REPLICATE)[0]
    return calm(top), calm(bot)
def sleeve(who, size=1024, nu=56, nv=50):
    S = SLEEVES[who]; x0, x1 = S['x0'], S['x1']; n = x1 - x0; th = (np.arange(size) + .5) / size * 2 * np.pi; xs = np.linspace(x1 - 2, x0, size)   # rows run from the cuff to the elbow
    col = np.zeros((size, size, 3)); tot = np.zeros((size, size, 1)); half = {}; ref = None
    for side, (ax, s) in SIDES.items():
        im = cv2.imread(os.path.join(ART, f'{who}-{side}.jpg')); top, bot = outline(im, x1); c, r = (top + bot) / 2, (bot - top) / 2; half[side] = r
        across = np.sin(th) if ax == 0 else -np.cos(th); face = (np.cos(th) if ax == 0 else np.sin(th)) * s       # th = 0 is the back of the hand, a quarter on the little finger
        my = c[xs.astype(int)][:, None] + across[None] * r[xs.astype(int)][:, None] * .97; mx = np.repeat(xs[:, None], size, 1)
        L = lab(cv2.remap(im, mx.astype('f4'), my.astype('f4'), cv2.INTER_LINEAR)); w = np.clip(face, 0, 1)
        band = (L * w[None, :, None]).sum(1, keepdims=True) / w.sum()
        k = np.ones(61) / 61; band = np.stack([np.convolve(np.pad(band[:, 0, i], 30, 'edge'), k, 'valid') for i in range(3)], 1)[:, None]
        if ref is None: ref = band
        L = L + (ref - band); w = (np.clip(face, 0, 1) ** 5)[None, :, None]; col += L * w; tot += w
    L = (col / tot).astype('f4')
    # the studio light lies along the arm: what is brighter all along a stretch of it comes off, step by step along the sleeve
    wrap = np.concatenate([L[:, -256:, :1], L[..., :1], L[:, :256, :1]], 1)[..., 0]; low = cv2.GaussianBlur(wrap, (0, 0), sigmaX=46, sigmaY=16)[:, 256:-256]
    L[..., 0] += low.mean(1, keepdims=True) - low
    T = bgr(L); g = L[..., 0] / 100; roll = lambda a, sg: cv2.GaussianBlur(np.concatenate([a[:, -64:], a, a[:, :64]], 1), (0, 0), sg)[:, 64:-64]
    warm = np.clip((L[..., 1] - 7) / 8, 0, 1) if who != 'wizard' else g * 0                                          # leather
    steel = np.clip(1 - np.abs(L[..., 2] - 2) / 8, 0, 1) * np.clip(1 - np.abs(L[..., 1]) / 6, 0, 1) if who == 'sword' else g * 0
    L[..., 0] += steel * (6 - .45 * (L[..., 0] - 52)); L[..., 1:] *= 1 - .6 * steel[..., None]; T = bgr(L)   # the mirror image in the plates comes off too: the game's steel mirrors for itself
    ht = (roll(g, 5) - roll(g, 40)) * S['fold'] * (1 - .8 * steel) + roll(warm, 3) * (.0016 if who == 'sword' else 0)
    hw, hd = (half['back'] + half['palm']) / 2 / PX, (half['thumb'] + half['pinky']) / 2 / PX
    y = Y0 + (W - xs) / PX
    # mesh: lip inside the cuff, the sleeve, the elbow rounded off. v runs on past the end and folds back into the cloth there
    R = [(y[0] + .05, .001, 2, 1)]; end = y[-1]; iv = np.linspace(0, size - 1, nv)
    for d, k in ((.045, .80), (.02, .86), (.0015, .925)): R.append((y[0] + d, k, 2, 1))
    R.append((y[0] - .0012, .965, 2, 1))
    for i in iv: R.append((y[int(i)], 1, int(i), 0))
    for a in np.linspace(0, np.pi / 2, 9)[1:]: R.append((end + np.sin(a) * .048, max(np.cos(a) ** .8, .001), int(size - 1 - a / (np.pi / 2) * S['band'] * .8), 0))
    P, UV = [], []
    for yy, k, row, inside in R:
        x = int(np.clip(xs[row], 0, x1 - 1)) if yy <= end else x0; cx, cz = middle(min(yy, .33)); h = ht[row][(np.arange(nu + 1) * size // nu) % size] * (0 if inside or k < .6 else 1)
        t = np.arange(nu + 1) / nu * 2 * np.pi; P.append(np.c_[cx + (hd[x] * k + h) * np.cos(t), np.full(nu + 1, yy), cz + (hw[x] * k + h) * np.sin(t)]); UV.append(np.c_[np.arange(nu + 1) / nu, np.full(nu + 1, (row + .5) / size)])
    P, UV = np.concatenate(P), np.concatenate(UV); F = []; q = nu + 1
    for i in range(len(R) - 1):
        for j in range(nu): a = i * q + j; F += [(a, a + 1, a + q), (a + 1, a + q + 1, a + q)]
    F = np.array(F); fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); out = P[F].mean(1); cx, cz = middle(out[:, 1]); mid = (F.min(1) >= 6 * q) & (F.max(1) < 40 * q)
    if (fn[mid] * np.c_[out[mid, 0] - cx[mid], 0 * cx[mid], out[mid, 2] - cz[mid]]).sum() < 0: F = F[:, ::-1]; fn = -fn
    N = np.zeros_like(P)
    for k in range(3): np.add.at(N, F[:, k], fn)
    for i in range(len(R)): a = N[i * q] + N[i * q + nu]; N[i * q] = N[i * q + nu] = a                              # no seam along the arm
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    fine = roll(g, .8) - roll(g, 7); save(f'{who}-color', T)
    save(f'{who}-normal', normals(fine * (.0022 if who == 'sword' else .003) + roll(warm, 1.2) * (.0007 if who == 'sword' else 0), 2 * np.pi * .046 / size, (y[-1] - y[0]) / size, 1, True), 88)
    if who == 'sword': st = roll(steel, 1.5); save('sword-metal', np.dstack([st, .85 - .42 * st - .12 * (roll(g, 1) - .5) * st, st * 0]) * 255, 85)   # green roughness, blue metal
    print(who, 'rim y %.3f end %.3f' % (y[0], end), 'half width %.3f..%.3f' % (hw[x1 - 5], hw[x0]), 'depth %.3f..%.3f' % (hd[x1 - 5], hd[x0]), len(F), 'triangles')
    return dict(P=P, N=N, UV=UV, F=F)

def write(parts, bones, path):
    g = pygltflib.GLTF2(asset=pygltflib.Asset(version='2.0', generator='tools/vr_arms.py')); blob = b''
    def acc(a, t, ct, target, mm=False):
        nonlocal blob; a = np.ascontiguousarray(a); g.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=target)); blob += a.tobytes(); blob += b'\0' * (-len(blob) % 4)
        g.accessors.append(pygltflib.Accessor(bufferView=len(g.bufferViews) - 1, componentType=ct, count=len(a) if t != 'SCALAR' else a.size, type=t, min=a.min(0).tolist() if mm else None, max=a.max(0).tolist() if mm else None)); return len(g.accessors) - 1
    for name, m in parts.items():
        at = pygltflib.Attributes(POSITION=acc(m['P'].astype('f4'), 'VEC3', 5126, 34962, True), NORMAL=acc(m['N'].astype('f4'), 'VEC3', 5126, 34962), TEXCOORD_0=acc(m['UV'].astype('f4'), 'VEC2', 5126, 34962))
        if 'J' in m: at.JOINTS_0 = acc(m['J'].astype('u1'), 'VEC4', 5121, 34962); at.WEIGHTS_0 = acc(m['W'].astype('f4'), 'VEC4', 5126, 34962)
        g.meshes.append(pygltflib.Mesh(name=name, primitives=[pygltflib.Primitive(attributes=at, indices=acc(m['F'].astype('u2').ravel(), 'SCALAR', 5123, 34963))])); g.nodes.append(pygltflib.Node(name=name, mesh=len(g.meshes) - 1))
    for b in bones: g.nodes.append(pygltflib.Node(name=b.name, translation=b.translation, rotation=b.rotation))
    g.scenes = [pygltflib.Scene(nodes=list(range(len(g.nodes))))]; g.scene = 0; g.buffers = [pygltflib.Buffer(byteLength=len(blob))]; g.set_binary_blob(blob); g.save_binary(path); print(path, len(blob) // 1024, 'KB')

if __name__ == '__main__':
    h = hand(); write({'Hand': h, **{w.capitalize(): sleeve(w) for w in SLEEVES}}, h['bones'], os.path.join(ROOT, 'models', 'vr-arms.glb'))
