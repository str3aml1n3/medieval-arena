"""The archer's and the wizard's drawings: front, side and back of one man, drawn with AI Horde and brought to one scale.

Run:  python tools/cast_sheets.py archer WORK_DIR draw      whole sheets, one per seed: pick one by eye, name it in SHEET
      python tools/cast_sheets.py archer WORK_DIR sharpen   each view and each head drawn over once more, larger
      python tools/cast_sheets.py archer WORK_DIR measure   -> art/<who>/{front,side,back}.jpg (1.1 mm a pixel, soles on row 1870, his
                                                            middle on column 600) and *-head.jpg (0.35 mm a pixel)
      python tools/cast_sheets.py archer WORK_DIR face      -> art/<who>/face.npz, 468 numbered points of his face (see cast_head.py)
numpy, Pillow, opencv-python-headless; HORDE_KEY in the environment; for `face` also mediapipe, scipy, numba and its face_landmarker.task in WORK_DIR.

What works: Z-Image-Turbo draws the same man three times when it is asked in whole sentences for one sheet (10 steps, guidance 1); about one sheet in
eight is good. Juggernaut and AlbedoBase draw three different men, but are better at cloth and skin, so they sharpen: at 0.3 (heads 0.4) nothing moves.
"""
import base64, io, json, os, pathlib, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
ASK = ('Character turnaround reference sheet for a 3D game model. Three full-body photographs of the very same man standing side by side on a plain uniform mid-grey background, all at the same scale with feet on the same line: on the left seen exactly from the front, in the middle seen exactly from the side in strict profile, on the right seen exactly from behind. {} Soft even studio light without shadows. Photorealistic, sharp, high detail. No weapons, no text. ')
HELD = 'He stands upright and symmetrical in an A-pose: both arms straight and lifted well away from the body at 40 degrees, hands closed into fists, feet slightly apart.'
DOWN = 'He stands upright and symmetrical like a mannequin: both arms hang down and stand about 30 degrees away from the body, elbows straight, fists at hip height beside the thighs, never raised, feet slightly apart.'
WHO = {
    'archer': ASK.format(HELD) + 'The man is a medieval forest archer, 35 years old, lean and weathered, with short tousled brown hair, a short brown beard, strong cheekbones and a slightly crooked nose. He wears a moss green wool shoulder cape with a hood lying down on his back, fastened with a bronze brooch, over a fitted brown leather jerkin with laced front, stitched seams and layered leather shoulder guards. Cream linen shirt sleeves, dark brown laced leather bracers on the forearms, a wide leather belt with a buckle and one small pouch, olive green trousers, tall brown leather boots.',
    'wizard': ASK.format(DOWN) + 'The man is an old medieval wizard, 75 years old, with a gaunt wrinkled face, a large aquiline nose, bushy grey eyebrows, a long wavy grey beard down to the chest and shoulder-length grey hair. He wears a tall pointed midnight blue felt hat with a wide brim and a leather band, a deep blue heavy wool robe down to the shins with silver embroidered borders, a layered blue shoulder cape with silver trim, sleeves with broad silver cuffs ending at the wrists, a wide brown leather belt with a bronze buckle and a leather pouch, dark leather boots.'}
BRIEF = {
    'archer': 'medieval forest archer man, short tousled brown hair, short brown beard, moss green wool hooded cape, brown leather jerkin with lacing and rivets, cream linen sleeves, laced leather bracers, olive trousers, brown leather boots',
    'wizard': 'old wizard man, wrinkled gaunt face, big aquiline nose, bushy grey eyebrows, long wavy grey beard and hair, pointed dark blue felt hat, dark blue wool robe with silver embroidered trim, brown leather belt with bronze buckle'}
STYLE = ', highly detailed realistic game character render, fine fabric weave, leather grain, skin pores, sharp focus, flat even light, plain grey background ### blurry, cartoon, painting, text, extra limbs'
# the sheet that was picked (its seed), and where the three men and their heads stand on it
SHEET = {'archer': (8, {'front': (20, 40, 520, 1000), 'side': (560, 40, 880, 1000), 'back': (1020, 40, 1520, 1000)}, {'front': (178, 40, 370, 232), 'side': (660, 40, 852, 232), 'back': (1172, 40, 1364, 232)}),
         'wizard': (23, {'front': (100, 30, 560, 1000), 'side': (640, 30, 960, 1000), 'back': (1010, 30, 1460, 1000)}, {'front': (200, 120, 456, 376), 'side': (640, 120, 896, 376), 'back': (1107, 120, 1363, 376)})}
# measured on the sharpened views: metres a pixel; the column of his middle and the row of his soles; and rows whose height is known
# (soles, ankle, knee, belt, crown), since the three views are not drawn to quite the same scale
SCALE = {'archer': dict(px=.00118, mid=dict(front=430, side=272, back=413), sole=dict(front=1565, side=1570, back=1570), rows=[(1568, 0), (1480, .104), (1200, .485), (1030, .725), (41, 1.890)], head=(1.50, 1.92, .21)),
         'wizard': dict(px=.0012, mid=dict(front=383, side=268, back=380), sole=dict(front=1580, side=1577, back=1577), rows=[(1580, 0), (1400, .216), (800, 1.066), (29, 1.991)], head=(1.28, 2.02, .25))}
PX, WIDE, HIGH, BASE, FINE = .0011, 1200, 1900, 1870, .00035


def call(path, data=None):
    head = {'apikey': os.environ['HORDE_KEY'], 'Client-Agent': 'turnaround:1:tools', 'User-Agent': 'Mozilla/5.0 turnaround', 'Content-Type': 'application/json'}
    for k in range(12):
        try:
            with urllib.request.urlopen(urllib.request.Request('https://aihorde.net/api/v2' + path, json.dumps(data).encode() if data else None, head), timeout=90) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            err = e.read().decode()[:300]
            if e.code != 429 and e.code < 500: raise RuntimeError(err)
        except OSError as e: err = str(e)
        time.sleep(4 + k)
    raise RuntimeError(err)


def paint(out, prompt, w, h, seed, models, steps, cfg, sampler, karras, src=None, strength=None):
    job = dict(prompt=prompt, params=dict(sampler_name=sampler, karras=karras, cfg_scale=cfg, width=w, height=h, steps=steps, n=1, seed=str(seed)), models=models, nsfw=False, censor_nsfw=True, r2=False)
    if src is not None: b = io.BytesIO(); src.save(b, 'WEBP', quality=95); job.update(source_image=base64.b64encode(b.getvalue()).decode(), source_processing='img2img'); job['params']['denoising_strength'] = strength
    i = call('/generate/async', job)['id']
    while not (s := call('/generate/check/' + i))['done']:
        if s['faulted'] or not s['is_possible']: return print(out, 'not possible now')
        time.sleep(6)
    Image.open(io.BytesIO(base64.b64decode(call('/generate/status/' + i)['generations'][0]['img']))).convert('RGB').save(out); print(out)


def many(jobs):
    with ThreadPoolExecutor(12) as pool:
        for a, k in jobs: pool.submit(paint, *a, **k); time.sleep(1.5)       # it refuses faster asking


def draw(who, work): many([((work / f'{who}-sheet{s}.png', WHO[who], 1536, 1024, s, ['Z-Image-Turbo'], 10, 1, 'k_euler', False), {}) for s in range(1, 25)])


def sharpen(who, work):
    seed, views, heads = SHEET[who]; im = Image.open(work / f'{who}-sheet{seed}.png'); jobs = []; how = (4, ['Juggernaut XL', 'AlbedoBase XL 3.1'], 30, 6, 'k_dpmpp_2m', True)
    for v, say in (('front', 'seen from the front'), ('side', 'strict side profile view'), ('back', 'seen from behind')):
        c = im.crop(views[v]); w = round(c.width * 1600 / c.height / 64) * 64; jobs.append(((work / f'{who}-{v}.png', f'full body, {say}, {BRIEF[who]}{STYLE}', w, 1600, *how), dict(src=c.resize((w, 1600), Image.LANCZOS), strength=.3)))
        jobs.append(((work / f'{who}-{v}-head.png', f'head close-up, {say}, {BRIEF[who]}{STYLE}', 1024, 1024, *how), dict(src=im.crop(heads[v]).resize((1024, 1024), Image.LANCZOS), strength=.4)))
    many(jobs)


def measure(who, work, out=None):
    import cv2
    S = SCALE[who]; _, views, heads = SHEET[who]; out = out or ROOT / 'art' / who; k = sorted(S['rows'], key=lambda a: a[1]); ys, rs = [a[1] for a in k], [a[0] for a in k]
    row = lambda y, v: np.interp(y, ys, rs) + np.where(y < 0, -y / S['px'], 0) - np.where(y > ys[-1], (y - ys[-1]) / S['px'], 0) + S['sole'][v] - k[0][0]
    grid = lambda x, y: [a.astype(np.float32) for a in np.meshgrid(x, y)]
    for v in ('front', 'side', 'back'):
        im = np.asarray(Image.open(work / f'{who}-{v}.png').convert('RGB')); c = (np.arange(WIDE) - WIDE / 2) * PX / S['px'] + S['mid'][v]
        Image.fromarray(cv2.remap(im, *grid(c, row((BASE - np.arange(HIGH)) * PX, v)), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)).save(out / f'{v}.jpg', quality=93, subsampling=0)
        y0, y1, half = S['head']; a, b = views[v], heads[v]; f = (b[2] - b[0]) / 1024; c = (-half + np.arange(int(2 * half / FINE)) * FINE) / S['px'] + S['mid'][v]; r = row(y1 - np.arange(int((y1 - y0) / FINE)) * FINE, v)
        hd = np.asarray(Image.open(work / f'{who}-{v}-head.png').convert('RGB')); x, y = (c * (a[2] - a[0]) / im.shape[1] + a[0] - b[0]) / f, (r * (a[3] - a[1]) / 1600 + a[1] - b[1]) / f
        Image.fromarray(cv2.remap(hd, *grid(x, y), cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 2, 3))).save(out / f'{v}-head.jpg', quality=93, subsampling=0)


def face(who, work, out=None):
    """finds the same 468 points in the front drawing and on a plain picture of the base head it starts from"""
    import mediapipe as mp; from mediapipe.tasks.python import vision, BaseOptions; from scipy.spatial import cKDTree
    import cast_head, cast_shape; from person import Person
    find = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(work / 'face_landmarker.task')), min_face_detection_confidence=.1, min_face_presence_confidence=.1))
    def points(im): return np.array([[q.x * im.shape[1], q.y * im.shape[0]] for q in find.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im))).face_landmarks[0]])[:468]
    p = Person(*cast_head.MACRO[who]); b, e = p.faces('body'), np.concatenate([p.faces('helper-l-eye'), p.faces('helper-r-eye')]); keep = p.v[b].mean(1)[:, 1] > min(.64, p.joint('l-eye')[1] - .14); q = np.concatenate([b[keep], e]); t = np.concatenate([q[:, :3], q[:, [0, 2, 3]]]); eye = np.tile(np.r_[np.zeros(keep.sum()), np.ones(len(e))], 2)
    n = np.zeros_like(p.v); fn = np.cross(p.v[t[:, 1]] - p.v[t[:, 0]], p.v[t[:, 2]] - p.v[t[:, 0]]); [np.add.at(n, t[:, k], fn) for k in range(3)]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; mid = p.v[e].reshape(-1, 3)[:, 1].mean() - .02; px = .34 / 1024
    i, _, B = cast_shape._fill(np.stack([p.v[:, 0] / px + 512, 512 - (p.v[:, 1] - mid) / px, p.v[:, 2]], 1), t.astype(np.int64), 1024, 1024); m = i >= 0; f = t[np.maximum(i, 0)]; N, X = (n[f] * B[..., None]).sum(2), (p.v[f] * B[..., None]).sum(2); col = np.ones((1024, 1024, 3)) * [200, 150, 125]; E = (eye[np.maximum(i, 0)] > 0) & m; col[E] = 235
    for g in ('helper-l-eye', 'helper-r-eye'):                   # with eyes and brows painted on, or nobody is found
        c = p.v[np.unique(p.faces(g))].mean(0); d = np.hypot(X[..., 0] - c[0], X[..., 1] - c[1]); col[E & (d < .0062)] = [70, 50, 40]; col[E & (d < .0028)] = 10; col[(np.hypot((X[..., 0] - c[0]) / .028, (X[..., 1] - c[1] - .021) / .0045) < 1) & m & ~E] = [60, 40, 30]
    L = points(np.uint8(np.clip(np.where(m[..., None], col * (.35 + .6 * np.clip(N @ np.array([-.2, .35, .9]), 0, 1))[..., None], 128), 0, 255))); base = np.full((468, 3), np.nan)
    for k, (x, y) in enumerate(np.round(L).astype(int)):
        if 0 <= x < 1024 and 0 <= y < 1024 and i[y, x] >= 0: base[k] = X[y, x]
    _, y1, half = SCALE[who]['head']; s = points(np.asarray(Image.open(ROOT / 'art' / who / 'front-head.jpg'))); pair = cKDTree(L - [512, 0]).query((L - [512, 0]) * [-1, 1])[1]; np.savez_compressed((out or ROOT / 'art' / who) / 'face.npz', base=base, seen=np.column_stack([s[:, 0] * FINE - half, y1 - s[:, 1] * FINE]), pair=pair)


if __name__ == '__main__': sys.path.insert(0, str(ROOT / 'tools')); dict(draw=draw, sharpen=sharpen, measure=measure, face=face)[sys.argv[3]](sys.argv[1], pathlib.Path(sys.argv[2]))
