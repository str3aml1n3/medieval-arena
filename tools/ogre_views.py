"""Draws the ogre's club (club() in ogre_shape.py) from four sides in plain colours: the pictures that image generation then
paints over. build_ogre.py uses the same cameras to put the paint back on it.

Run:  python3 tools/ogre_views.py /tmp/views      (numpy, scipy, numba, scikit-image, Pillow)
"""
import os, sys
import numpy as np, numba as nb
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogre_shape as shape

R, PX = np.pi / 180, 1024
# name: (turn, tilt, centre x and y on the picture, width of the picture); turn 0 = from the front, 90 = from his left
CLUB_VIEWS = {'club0': (90, 0, -.63, 0, 2.05), 'club1': (-90, 0, .63, 0, 2.05), 'club2': (90, 90, -.63, 0, 2.05), 'club3': (90, -90, -.63, 0, 2.05)}
COL = dict(wood=(104, 78, 52), iron=(112, 110, 108), leather=(88, 56, 34))


@nb.njit(cache=False)
def raster(P, F, W, H):
    """nearest triangle, its depth and barycentric weights at every pixel; P is x, y (down) and depth towards the viewer"""
    Z = np.full((H, W), -1e9, np.float32); I = np.full((H, W), -1, np.int32); B = np.zeros((H, W, 3), np.float32)
    for k in range(len(F)):
        a, b, c = P[F[k, 0]], P[F[k, 1]], P[F[k, 2]]; D = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if D == 0: continue
        x0 = max(0, int(np.ceil(min(a[0], b[0], c[0])))); x1 = min(W - 1, int(max(a[0], b[0], c[0])))
        y0 = max(0, int(np.ceil(min(a[1], b[1], c[1])))); y1 = min(H - 1, int(max(a[1], b[1], c[1])))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                v = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / D; w = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / D; u = 1 - v - w
                if u < -1e-5 or v < -1e-5 or w < -1e-5: continue
                z = u * a[2] + v * b[2] + w * c[2]
                if z > Z[y, x]: Z[y, x] = z; I[y, x] = k; B[y, x, 0] = u; B[y, x, 1] = v; B[y, x, 2] = w
    return Z, I, B


def unit(n):
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def normals(v, f):
    n = np.zeros(v.shape); t = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], t)
    return unit(n)


def turned(n, view):
    """a direction or point as this camera sees it: right, up, towards the viewer"""
    a, b = view[0] * R, view[1] * R; c, s = np.cos(a), np.sin(a); x = n[..., 0] * c - n[..., 2] * s; z = n[..., 0] * s + n[..., 2] * c; y = n[..., 1]
    return np.stack([x, y * np.cos(b) - z * np.sin(b), y * np.sin(b) + z * np.cos(b)], -1)


def unturned(n, view):
    a, b = view[0] * R, view[1] * R; x, y, z = np.moveaxis(n, -1, 0); y, z = y * np.cos(b) + z * np.sin(b), -y * np.sin(b) + z * np.cos(b)
    return np.stack([x * np.cos(a) + z * np.sin(a), y, -x * np.sin(a) + z * np.cos(a)], -1)


def pixels(v, view):
    q = turned(v, view); s = PX / view[4]
    return np.stack([PX / 2 + (q[:, 0] - view[2]) * s, PX / 2 - (q[:, 1] - view[3]) * s, q[:, 2]], 1).astype(np.float64)


def draw(v, f, n, col, view):
    """→ picture, depth, where he is, the light on him (to be divided out of the paint again)"""
    Z, I, B = raster(pixels(v, view), f, PX, PX); m = I >= 0; T = f[np.maximum(I, 0)]
    N = unit((n[T] * B[..., None]).sum(2)); C = (col[T] * B[..., None]).sum(2); s = PX / view[4]
    L = np.clip(turned(N, view) @ np.array([-.25, .55, .8]), 0, 1) * .62 + .30 + .10 * N[..., 1]
    Zf = np.where(m, Z, Z[m].min()); ao = sum(np.clip(nd.gaussian_filter(Zf, r * s) - Zf, 0, r * 1.5) / (r * 1.5) for r in (.015, .05))
    L = L * (1 - .38 * np.clip(ao, 0, 1)) * 1.05
    return np.where(m[..., None], np.clip(C * L[..., None], 0, 255), 128).astype(np.uint8), Z, m, L


def club_colours(v, m):
    return np.array([COL[k] for k in shape.CLUB], float)[m]


if __name__ == '__main__':
    from PIL import Image
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    v, f, m = shape.mesh(shape.club, *shape.CLUB_BOX, .005); n = normals(v, f); c = club_colours(v, m)
    for k, view in CLUB_VIEWS.items(): Image.fromarray(draw(v, f, n, c, view)[0]).save(f'{out}/{k}.png')
