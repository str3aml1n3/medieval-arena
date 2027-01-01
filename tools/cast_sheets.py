"""Paints the archer's and the wizard's turnaround sheets over pictures of their shape (cast_shape.py), with AI Horde.

Run:  python tools/cast_sheets.py archer WORK_DIR   (numpy scipy numba Pillow; HORDE_KEY in the environment; a few minutes)

An image model asked for three matching views of one person draws three different people, and never in exactly the pose asked
for. Here the shape comes first: it is photographed from the front, the right, the back and the right without the arm, each
garment in its own flat colour, and the image model only repaints that picture (img2img). Every outline stays where the
shape has it. Writes WORK_DIR/<who>-clay.png, the whole sheet repainted
(<who>-sheet.png), and from that each view repainted once more, larger and on its own, at two strengths. Look at them and
copy the best of each to art/<who>/{front,side,back}.jpg, which tools/build_cast.py reads.
"""
import base64, io, json, os, pathlib, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import cast_shape as cs

ROOT = pathlib.Path(__file__).resolve().parent.parent
W, H, PX = 1792, 1024, 0.0022             # the sheet, and metres per pixel
BASE = 996                                # the row of the soles
VIEWS = {'front': (0, 290, 560), 'side': (-np.pi / 2, 720, 280), 'back': (np.pi, 1150, 560), 'flank': (-np.pi / 2, 1600, 280)}  # yaw, middle column, width
ARMS = ('hand', 'sleeve', 'bracer', 'wrist', 'cuffband')
COLOURS = {
    'archer': dict(head='b98a6c', hand='b5876a', foot='4a3222', neck='a87a5e', jerkin='5a3a24', tunic='b9a98a', belt='3a2417', buckle='a5813f', pouch='4b301e', sleeve='b3a283', bracer='4a2f1d', hose='3b3026', boot='4d3423', cuff='5c402b', bootstrap='2f1e13', hood='3f4d2a', mantle='44532d'),
    'wizard': dict(head='b58c74', hand='b0866e', foot='30241c', neck='a07a64', robe='27365e', hem='8d8f9c', stole='6f7692', belt='3e2717', buckle='b8b4a6', pouch='4e3421', book='5d2620', sleeve='2a3a64', cuffband='8d8f9c', wrist='5a5048', hose='2b2a30', boot='32261e', cape='1c2747', capeband='8d8f9c', collar='1c2747', beard='b9b7b2', hair='a9a7a3', brim='1d2848', hat='1f2b4d', hatband='5a3a22')}
WHO = {
    'archer': 'a lean weathered medieval ranger man with short brown stubble beard, under a raised moss green wool hood with a dagged shoulder mantle, brown leather jerkin with stitched seams and scuffs, cream linen sleeves and tunic hem, dark leather bracers with laces, wide leather belt, diagonal leather strap, brown wool hose, tall soft brown leather boots',
    'wizard': 'an old medieval wizard man with a wrinkled face, bushy eyebrows, long wavy grey beard and long grey hair, a wide-brimmed pointed dark blue felt hat with a leather band, deep blue heavy wool robe with silver embroidered runes on the trims, midnight blue shoulder cape with silver edge, wide leather belt with buckle, leather pouch and an old book, dark leather boots'}


def photograph(who, hero):
    """-> the clay picture, and the mask of what is them."""
    v, q, own, names = getattr(cs, who)(hero).mesh(); tri = np.concatenate([q[:, :3], q[:, [0, 2, 3]]])
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]); vn = np.stack([sum(np.bincount(tri[:, k], n[:, a], len(v)) for k in range(3)) for a in range(3)], 1)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    pal = np.array([[int(COLOURS[who][k][i:i + 2], 16) / 255 for i in (0, 2, 4)] for k in names]); arm = np.isin(own, [names.index(k) for k in ARMS if k in names]) | ((np.abs(v[:, 0]) > 0.25) & (v[:, 1] > 1.05))
    out = np.full((H, W, 3), 0.47); mask = np.zeros((H, W), bool)
    for name, (yaw, mid, wide) in VIEWS.items():
        t = tri[~arm[tri].any(1)] if name == 'flank' else tri
        i, _, b = cs.shoot(v, t, yaw, PX / 2, wide * 2, H * 2, BASE * 2); on = i >= 0; f = t[i[on]]
        N = (vn[f] * b[on][..., None]).sum(1) @ cs.turned(yaw).T; im = np.zeros(i.shape + (4,)); near = np.take_along_axis(own[f], b[on].argmax(1)[:, None], 1)[:, 0]
        im[on] = np.concatenate([pal[near] * (0.62 + 0.42 * np.clip(N @ [-0.15, 0.45, 0.88], 0, 1) + 0.12 * (N[:, 2:] .ravel() - 1))[:, None], np.ones((len(N), 1))], 1)
        im = im.reshape(H, 2, wide, 2, 4).mean((1, 3)); x = mid - wide // 2; part = out[:, x:x + wide]; m = im[..., 3:]; im = im[:, :part.shape[1]]; m = m[:, :part.shape[1]]
        out[:, x:x + wide] = part * (1 - m) + im[..., :3]; mask[:, x:x + wide] |= m[..., 0] > 0.5
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255)), mask


def horde(prompt, image, strength, models, steps=30, cfg=6.0, n=1, seed=None, post=()):
    """Repaints an image; -> images."""
    b = io.BytesIO(); image.save(b, 'WEBP', quality=97); w, h = image.size
    job = dict(prompt=prompt, params=dict(sampler_name='k_dpmpp_2m', karras=True, cfg_scale=cfg, width=w, height=h, steps=steps, n=n, denoising_strength=strength, post_processing=list(post), **({'seed': str(seed)} if seed else {})),
               models=models, nsfw=False, censor_nsfw=True, r2=False, source_image=base64.b64encode(b.getvalue()).decode(), source_processing='img2img')
    head = {'apikey': os.environ['HORDE_KEY'], 'Client-Agent': 'medieval-arena:1:tools', 'User-Agent': 'Mozilla/5.0 tools', 'Content-Type': 'application/json'}
    def call(path, data=None, method=None):
        for k in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request('https://aihorde.net/api/v2' + path, json.dumps(data).encode() if data else None, head, method=method), timeout=90) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code != 429 or k == 4:
                    raise RuntimeError(e.read().decode()[:300])
                time.sleep(6)
    j = call('/generate/async', job)['id']
    for _ in range(110):
        time.sleep(5); s = call('/generate/check/' + j)
        if s['done'] or s['faulted'] or not s['is_possible']:
            break
    if not s['done']:
        call('/generate/status/' + j, method='DELETE'); raise RuntimeError('not painted: %s' % s)
    return [Image.open(io.BytesIO(base64.b64decode(g['img']))).convert('RGB') for g in call('/generate/status/' + j)['generations'] if not g.get('censored')]


LOOK = 'photorealistic game character turnaround sheet, front view, side view, back view of the same character, %s, realistic fabric and leather texture, high detail, flat even lighting, plain grey background ### cartoon, clay, plastic, smooth, blurry, text, weapon, shadow on ground, glossy'

# the sheet is painted at 0.62, which gives the cloth its weave, but there the heads drift: these boxes (x0, y0, x1, y1) come
# from a second, gentler painting, by the model named
HEADS = {'archer': ('Juggernaut XL', [(580, 0, 860, 262), (1460, 0, 1792, 262), (140, 90, 430, 262)]), 'wizard': ('AlbedoBase XL 3.1', [(1010, 0, 1300, 440)])}
SAY = dict(front='seen from the front, facing the camera, symmetrical', side='exact side profile, seen from his right side, facing right', back='seen from behind, back of the head, back view, no face visible')
NOT = dict(front='', side=', two faces, second face', back=', face, ear, nose, beard, buckle')


def sheet(who, clay):
    """The first painting: all views at once, so that they agree on the man."""
    model, boxes = HEADS[who]; paint = lambda m, k: next(iter(horde(LOOK % WHO[who], clay, k, [m], seed=11)), None)
    with ThreadPoolExecutor(2) as T:
        a, b = T.map(paint, ('Juggernaut XL', model), (0.62, 0.5))
    if a is None or b is None:
        raise SystemExit('a worker held a picture back: run it again')
    out = np.asarray(a, float)
    for x0, y0, x1, y1 in boxes:
        m = np.zeros((H, W)); m[y0:y1, x0:x1] = 1; m = nd.gaussian_filter(m, 10)[..., None]; out = out * (1 - m) + np.asarray(b, float) * m
    return Image.fromarray(np.uint8(out))


def closer(who, whole, view, strength):
    """The second: one view, 1.6 times larger, then doubled by the worker's upscaler."""
    _, mid, wide = VIEWS[view]; part = whole.crop((mid - wide // 2, 24, mid + wide // 2, H)).resize((896 if wide > 400 else 448, 1600), Image.LANCZOS)
    prompt = f'photorealistic full body game character, {SAY[view]}, {WHO[who]}, realistic worn fabric and leather, visible weave and stitching, high detail, flat even lighting, plain grey background ### cartoon, clay, plastic, blurry, text, weapon, ground shadow, glossy, frame, two people{NOT[view]}'
    for k in range(3):  # a worker's filter sometimes holds back a harmless picture
        try:
            r = horde(prompt, part, strength, ['Juggernaut XL', 'AlbedoBase XL 3.1'], seed=5 + k, post=['RealESRGAN_x2plus'])
            if r:
                return r[0]
        except RuntimeError as e:
            print(view, strength, e)


if __name__ == '__main__':
    who, work = sys.argv[1], pathlib.Path(sys.argv[2]); work.mkdir(parents=True, exist_ok=True)
    clay, _ = photograph(who, cs.hero_field()); clay.save(work / f'{who}-clay.png')
    whole = sheet(who, clay); whole.save(work / f'{who}-sheet.png'); jobs = [(v, k) for v in ('front', 'side', 'back') for k in (0.38, 0.5)]
    with ThreadPoolExecutor(8) as T:
        for (v, k), im in zip(jobs, T.map(lambda j: closer(who, whole, *j), jobs)):
            print(v, k, 'painted' if im else 'missing'); im and im.save(work / f'{who}-{v}-{k}.png')
