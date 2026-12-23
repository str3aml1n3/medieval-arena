"""Makes the hero's normal maps (textures/hero-*.jpg) with Google's Nano Banana image model.

Run:  NANOBANANA_KEY=... python3 tools/build_normals.py [name ...] [--raw DIR] [--keep]
Needs Pillow and numpy. --raw keeps the model's untouched pictures in DIR; --keep reuses the ones already there
instead of asking for new ones (so the clean-up can be re-run without a key).

The model paints the maps; this script then makes them safe to use in the game:
- it cuts the picture where its left and right (top and bottom) edges match best, and cross-fades the last of the seam,
  so the map tiles;
- it takes out any overall lean, and makes every pixel a unit vector again;
- it checks the green channel's direction. A real surface has slopes that agree with each other (no curl); if they
  agree better with green flipped, the picture came out in the other convention, and it's flipped to OpenGL's (Y+).
"""
import base64, concurrent.futures, io, json, os, pathlib, sys, urllib.request
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = 'gemini-nano-banana-3'
SIZE = 512
STYLE = ('Tangent-space normal map texture for a game, OpenGL convention (Y+ / green up). Seamless tileable square, viewed '
         'exactly flat from above, the pattern filling the whole image edge to edge at one constant scale. Pure normal-map '
         'colours only: flat areas are exactly RGB(128,128,255). It is a data map, not a painting: no lighting, no shadows, '
         'no colour, no text, no border, no vignette. Subject: ')
# name: (width of the cross-fade in source pixels, prompt). Regular patterns get a narrow one, so nothing doubles up.
MAPS = {
    'quilt': (16, 'medieval gambeson quilting. A regular grid of puffy padded diamonds, 4 diamonds across and 4 down, each '
                  'swelling softly, separated by deep narrow stitched seams with small even thread stitches and little '
                  'puckers radiating from the seams. A very fine linen weave over everything.'),
    'wool': (24, 'thick coarse hand-woven wool cloth, a clear 2/2 twill weave of chunky yarns, about 48 yarns across the '
                 'image, slightly irregular and fulled, with a few loose fibres.'),
    'leather': (100, 'old vegetable-tanned leather. Fine irregular pebbled grain, several long shallow creases, a few '
                     'scratches and small nicks. Moderate relief, evenly spread, no single big feature.'),
    'boot': (100, 'heavily worn boot leather. Dense soft flex wrinkles running mostly horizontally, fine cracked grain '
                  'between them, some scuffs. Evenly spread, no single big feature.'),
    'steel': (100, 'hand-forged medieval plate armour steel. Broad very shallow overlapping hammer planishing marks, plus '
                   'sparse thin scratches in random directions, a few small dings and pits. Subtle relief, mostly flat.'),
    'mail': (10, 'riveted medieval chain mail, 4-in-1 European weave: 10 round iron rings across and 10 down, thick rings '
                 'packed tightly and overlapping in rows that lean alternately left and right, with almost no gap, small '
                 'flattened rivet on each ring.'),
    'skin': (100, 'weathered human facial skin at close range. Fine natural pores and a faint irregular criss-cross of tiny skin lines, a few slightly deeper pores. Very subtle relief, evenly spread, no wrinkles, no hairs, no features.'),
    'hair': (100, 'thick human hair, combed perfectly straight from the top of the image to the bottom. Many fine parallel strands gathered into slightly wavy locks of different widths, with narrow deep gaps between the locks. All strands run vertically across the full height.'),
}


def paint(prompt):
    body = {'contents': [{'parts': [{'text': STYLE + prompt}]}],
            'generationConfig': {'responseModalities': ['TEXT', 'IMAGE'], 'imageConfig': {'aspectRatio': '1:1', 'imageSize': '1K'}}}
    req = urllib.request.Request(f'https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent',
                                 json.dumps(body).encode(),
                                 {'Content-Type': 'application/json', 'x-goog-api-key': os.environ['NANOBANANA_KEY']})
    with urllib.request.urlopen(req, timeout=300) as r:
        answer = json.load(r)
    for part in answer['candidates'][0]['content']['parts']:
        if 'inlineData' in part:
            return base64.b64decode(part['inlineData']['data'])
    raise RuntimeError('Nano Banana returned no picture')


def tile_rows(a, band, look=100):
    """Crop along axis 0 to the length whose two ends match best over `look` rows (more than one repeat of any of the
    patterns, so a half-drawn first row is left out), then cross-fade them over the first `band`."""
    n = len(a); best = None
    small = a[:, ::4]
    for start in range(0, n // 5, 4):
        for length in range(int(n * 0.6), n - look - start, 2):
            d = float(np.mean((small[start:start + look:2] - small[start + length:start + length + look:2]) ** 2))
            d *= 1 + 0.3 * (1 - length / n)  # near a tie, keep more of the picture
            if best is None or d < best[0]:
                best = (d, start, length)
    _, s, m = best
    out = a[s:s + m].copy()
    w = np.linspace(0, 1, band, dtype=np.float32); w = (w * w * (3 - 2 * w))[:, None, None]
    out[:band] = a[s + m:s + m + band] * (1 - w) + out[:band] * w
    return out


def curl(v, sign):
    """How far the slopes are from belonging to one surface (0 = perfectly consistent), for a green direction."""
    z = np.clip(v[..., 2], 0.25, None); p = -v[..., 0] / z; q = -sign * v[..., 1] / z  # dh/dx, dh/dy with y up
    dqdx = np.roll(q, -1, 1) - np.roll(q, 1, 1); dpdy = np.roll(p, 1, 0) - np.roll(p, -1, 0)
    return float(np.mean((dqdx - dpdy) ** 2) / np.mean(dqdx ** 2 + dpdy ** 2))


def clean(raw, band):
    a = np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'), np.float32) / 127.5 - 1
    a = tile_rows(a, band); a = tile_rows(a.transpose(1, 0, 2), band).transpose(1, 0, 2)
    a = np.stack([np.asarray(Image.fromarray(a[..., k]).resize((SIZE, SIZE), Image.LANCZOS)) for k in range(3)], -1)
    a[..., :2] -= a[..., :2].mean((0, 1))
    a[..., 2] = np.clip(a[..., 2], 0.05, None)
    a /= np.linalg.norm(a, axis=2, keepdims=True)
    up, down = curl(a, 1), curl(a, -1)
    if down < up:
        a[..., 1] *= -1
    return a, min(up, down), max(up, down), down < up


def main():
    args = sys.argv[1:]
    raw_dir = pathlib.Path(args.pop(args.index('--raw') + 1)) if '--raw' in args else None
    keep = '--keep' in args
    names = [a for a in args if not a.startswith('--')] or list(MAPS)
    (ROOT / 'textures').mkdir(exist_ok=True)

    def get(name):
        f = raw_dir / f'{name}.jpg' if raw_dir else None
        if keep and f and f.exists():
            return f.read_bytes()
        data = paint(MAPS[name][1])
        if f:
            raw_dir.mkdir(parents=True, exist_ok=True); f.write_bytes(data)
        return data
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        raws = list(pool.map(get, names))
    for name, raw in zip(names, raws):
        a, good, other, flipped = clean(raw, MAPS[name][0])
        out = ROOT / 'textures' / f'hero-{name}.jpg'
        # 4:4:4: chroma subsampling would smear the directions
        Image.fromarray(np.uint8(np.round((a * 0.5 + 0.5) * 255))).save(out, quality=90, subsampling=0)
        wrap = np.abs(a[0] - a[-1]).mean() / np.abs(a[1:] - a[:-1]).mean(), np.abs(a[:, 0] - a[:, -1]).mean() / np.abs(a[:, 1:] - a[:, :-1]).mean()
        print(f'{out.name}: {out.stat().st_size // 1024} KB, curl {good:.2f} (other way {other:.2f}){", green flipped" if flipped else ""}, '
              f'seam vs neighbouring pixels {wrap[0]:.2f} / {wrap[1]:.2f}')


if __name__ == '__main__':
    main()
