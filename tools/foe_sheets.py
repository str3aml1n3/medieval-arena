"""The drawings of the goblin, the cave elf and the skeleton: front, side and back of one creature, drawn with AI Horde and brought to one scale.

Run:  python tools/foe_sheets.py goblin WORK_DIR draw     whole sheets, one per seed: pick one by eye, name it in SHEET
Works like cast_sheets.py and ogre_sheets.py, whose models and settings it uses (HORDE_KEY in the environment).
"""
import base64, io, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import cast_sheets as c
from PIL import Image

ONE = c.ASK.replace('of the very same man', 'of the very same {}')
WHO = {
    'goblin': ONE.format('creature', c.DOWN) + 'The creature is a small scrawny goblin, a fantasy monster, with an oversized head on a thin neck, very long pointed ears sticking out sideways, a long hooked nose, sunken yellow eyes, a wide grinning mouth with small crooked sharp teeth, a bald wrinkled scalp. Mossy olive green skin with warts and wrinkles, a hunched back, narrow shoulders, long thin sinewy arms, a small pot belly, thin bow legs and big bare feet with claws. He wears a patched dark brown leather vest with crude stitches, a rope belt with a small pouch, a ragged short brown loincloth skirt down to the knees, dirty cloth wraps around the forearms and shins.',
    'elf': ONE.format('woman', c.DOWN.replace('He ', 'She ')) + 'The woman is a dark cave elf warrior, an adult fantasy assassin from the underground, tall, slender and athletic, with smooth slate grey-violet skin, a sharp beautiful stern face with high cheekbones, pale glowing lilac eyes, long pointed ears, and silver white hair pulled back tightly from the forehead into one long thick braid down the middle of her back. She is fully clothed in armour: a fitted black leather cuirass closed up to a high collar, with dark steel plates and fine violet spider web engraving, dark steel shoulder guards, long black sleeves, black leather bracers, a wide belt with a silver spider buckle, a knee-length split skirt of dark purple cloth and leather strips, black leather trousers and tall black leather boots.',
    'skeleton': ONE.format('creature', c.DOWN) + 'The creature is an undead skeleton warrior, a human skeleton of old yellowed cracked bones without any flesh. A bare human skull with deep black eye sockets, nose hole and grinning teeth under a dented rusty iron open-faced helmet with a nose guard. He wears a battered rusty iron breastplate over a torn rusty chainmail shirt, one rusty round shoulder plate on each shoulder, a cracked leather belt with an iron buckle, a tattered faded dark red cloth kilt down to the knees. The bare arm bones and the bare leg bones are clearly visible, thick and sturdy, with bony hands and bony feet, rusty iron bracers on the forearms and rusty iron greaves on the shins.'}
ORB = 'Three photographs of the very same small magical object side by side on a plain uniform mid-grey background, all at the same scale on the same line: on the left seen exactly from the front, in the middle seen exactly from the side, on the right seen exactly from behind. The object is a floating arcane orb monster, a perfect sphere of dark blue cracked stone and crystal plates, with bright electric blue light glowing out of the deep cracks between the plates, and in the front one single big glowing cyan blue eye with a narrow vertical pupil behind heavy stone eyelids. Its back is closed plates with glowing blue cracks. Soft even studio light without shadows. Photorealistic, sharp, high detail. No text. '


def draw(who, work, seeds=range(1, 17)): c.many([((work / f'{who}-sheet{s}.png', WHO.get(who, ORB), 1536, 1024, s, ['Z-Image-Turbo'], 10, 1, 'k_euler', False), {}) for s in seeds])


# the sheet that was picked (its seed), where the three views and their heads stand on it, and how tall the creature is
SHEET = {'goblin': (5, dict(front=(30, 40, 520, 1010), side=(545, 40, 865, 1010), back=(1020, 40, 1490, 1010)), dict(front=(108, 40, 388, 320), side=(580, 40, 860, 320), back=(1110, 40, 1390, 320)), 1.25),
         'elf': (6, dict(front=(200, 20, 560, 1010), side=(680, 20, 910, 1010), back=(1010, 20, 1350, 1010)), dict(front=(286, 30, 476, 220), side=(700, 30, 890, 220), back=(1085, 30, 1275, 220)), 1.74),
         'skeleton': (11, dict(front=(115, 45, 525, 1000), side=(645, 45, 870, 1000), back=(1000, 45, 1415, 1000)), dict(front=(215, 50, 425, 260), side=(655, 50, 865, 260), back=(1105, 50, 1315, 260)), 1.86),
         'orb': (3, dict(front=(60, 280, 560, 780), side=(560, 280, 980, 780), back=(985, 280, 1485, 780)), {}, .50)}
MID = {'goblin': dict(front=253, side=650, back=1254), 'elf': dict(front=381, side=790, back=1178), 'skeleton': dict(front=320, side=762, back=1211)}     # the column of its middle
PX, HALF, ABOVE = {'goblin': .0008, 'elf': .0011, 'skeleton': .0012}, .36, .03      # metres a pixel, half the width of a measured drawing (times its height), air over its head
BRIEF = {'goblin': 'small scrawny goblin monster, mossy green warty wrinkled skin, pink hooked nose, yellow eyes, crooked teeth, patched dark brown leather vest with stitches, rope belt, ragged brown leather loincloth, cloth wraps, bare clawed feet',
         'elf': 'dark elf woman warrior, slate violet skin, silver white braided hair, pointed ears, fitted black leather cuirass with violet web engraving, dark steel shoulder guards, leather bracers, belt with silver spider buckle, dark purple cloth skirt panels, black leather boots',
         'skeleton': 'undead skeleton warrior, yellowed cracked bones, bare skull, dented rusty iron helmet, battered rusty breastplate, torn chainmail, cracked leather belt, tattered dark red cloth kilt, rusty bracers and greaves',
         'orb': 'floating arcane orb of dark blue cracked stone and crystal plates, electric blue light in the cracks'}
SAY = dict(front='seen from the front', side='strict side profile view', back='seen from behind')


def sharpen(who, work):
    seed, views, heads, _ = SHEET[who]; im = Image.open(work / f'{who}-sheet{seed}.png').convert('RGB'); how = (4, ['Juggernaut XL', 'AlbedoBase XL 3.1'], 30, 6, 'k_dpmpp_2m', True); jobs = []
    for v, say in SAY.items():
        a = im.crop(views[v]); h = 1600 if heads else 1024; w = round(a.width * h / a.height / 64) * 64; jobs.append(((work / f'{who}-{v}.png', f'full body, {say}, {BRIEF[who]}{c.STYLE}', w, h, *how), dict(src=a.resize((w, h), Image.LANCZOS), strength=.28)))
        if heads: jobs.append(((work / f'{who}-{v}-head.png', f'head close-up, {say}, {BRIEF[who]}{c.STYLE}', 1024, 1024, *how), dict(src=im.crop(heads[v]).resize((1024, 1024), Image.LANCZOS), strength=.36)))
    c.many(jobs)


def cutout(im):
    """-> where the figure is, on its soft grey ground with a soft shadow"""
    import cv2; h, w = im.shape[:2]; lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32); L = lab.reshape(-1, 3); yy, xx = np.mgrid[:h, :w]; x, y = xx.ravel() / w, yy.ravel() / h; X = np.stack([x * 0 + 1, x, y, x * x, y * y, y ** 3, x * y], 1); m = (np.minimum(x, 1 - x) < .05) | (y < .02)
    for _ in range(6): d = np.abs(L - X @ np.linalg.lstsq(X[m][::7], L[m][::7], rcond=None)[0]); e = d @ [.5, 2, 2]; m = e < 9
    e, hue, dark = e.reshape(h, w), (d[:, 1:].sum(1) * 2).reshape(h, w), d[:, 0].reshape(h, w); g = np.full((h, w), cv2.GC_PR_BGD, np.uint8); g[e > 14] = cv2.GC_PR_FGD; g[(e > 45) | (hue > 22)] = cv2.GC_FGD; g[e < 4] = cv2.GC_BGD
    low = yy > h * .86; smooth = cv2.GaussianBlur(np.abs(lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), 2)), (0, 0), 4) < 1.1; g[low & (hue < 14) & (dark < 75) & smooth] = cv2.GC_BGD
    cv2.grabCut(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK); f = ((g == 1) | (g == 3)).astype(np.uint8); f = cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); _, l, s, _ = cv2.connectedComponentsWithStats(f); f = l == 1 + np.argmax(s[1:, 4]); _, l, s, _ = cv2.connectedComponentsWithStats((~f).astype(np.uint8)); return f | (s[l, 4] < h * w * .0006)


def measure(who, work):
    """every view at one scale: soles at 0, crown at the creature's height, its middle in the middle, always looking right from the side"""
    import cv2; from scipy import ndimage as nd
    seed, views, heads, tall = SHEET[who]; out = c.ROOT / 'art' / who; out.mkdir(exist_ok=True); px = PX[who]; half = HALF * tall; top = tall + ABOVE; k = 2.4
    for v in views:
        im = np.asarray(Image.open(work / f'{who}-{v}.png').convert('RGB')); m = cutout(im); r = np.flatnonzero(m.sum(1) > 6); r0, r1 = r[0], r[-1]; b = views[v]; fx = im.shape[1] / (b[2] - b[0]); fy = im.shape[0] / (b[3] - b[1]); metre = tall / (r1 - r0); print(who, v, 'crown and soles', r0, r1, 'metre a sheet pixel %.5f' % (metre * fy)); look = -1 if v == 'side' and who in ('elf', 'skeleton') else 1
        x = np.arange(int(2 * half / px)) * px - half; y = top - np.arange(int((top + .03) / px)) * px; X, Y = np.meshgrid(x, y); cols = (MID[who][v] - b[0]) * fx + look * X / metre * fx / fy; rows = r1 - Y / metre; f = lambda a, **q: cv2.remap(a, cols.astype(np.float32), rows.astype(np.float32), cv2.INTER_AREA, **q)
        M = f(m.astype(np.float32), borderValue=0) > .5; a = f(im, borderMode=cv2.BORDER_REPLICATE); Image.fromarray(a).save(out / f'{v}.jpg', quality=92, subsampling=0); Image.fromarray(M).save(out / f'{v}-mask.png')
        hb = heads[v]; hd = np.asarray(Image.open(work / f'{who}-{v}-head.png').convert('RGB')); n = (hb[2] - hb[0]) / 1024; hy = tall - (hb[3] - hb[1]) * metre * fy * 1.02; hp = px / k; hw = (hb[2] - hb[0]) * metre * fy; X, Y = np.meshgrid(np.arange(int(hw / hp)) * hp - hw / 2 + (sheet_mid(hb) - MID[who][v]) * look * metre * fy, top - np.arange(int((top - hy) / hp)) * hp)
        sx, sy = MID[who][v] + look * X / metre / fy, b[1] + (r1 - Y / metre) / fy; a = cv2.remap(hd, ((sx - hb[0]) / n).astype(np.float32), ((sy - hb[1]) / n).astype(np.float32), cv2.INTER_AREA, borderValue=(1, 2, 3)); Image.fromarray(a).save(out / f'{v}-head.jpg', quality=92, subsampling=0); print('   head picture: left edge %.4f, %.5f a pixel' % (X[0, 0], hp))


HEAD = {'goblin': .40, 'elf': .32, 'skeleton': .34}                              # how wide the square round the head is, metres


def tiles(who):
    """the squares a drawing is cut into for its depth: (middle x, middle y, size); the last is the head"""
    t = SHEET[who][3]; s = .50 * t; return [(0, t + .02 - s / 2, s), (0, t / 2, s), (0, s / 2 - .03, s), (0 if who == 'elf' else 0, t + .015 - HEAD[who] / 2, HEAD[who])]


def depth(who, work):
    """how near each point of the drawings is, as the Horde's depth reader sees it: art/<who>/<view>-depth.png, its tiles side by side"""
    from concurrent.futures import ThreadPoolExecutor; art = c.ROOT / 'art' / who; px = PX[who]; tall = SHEET[who][3]

    def one(v, k, t):
        name, q = ('-head', px / 2.4) if k == 3 else ('', px); im = Image.open(art / f'{v}.jpg'); x, y, s = t; shift = .08 if v == 'side' and k == 3 and who == 'goblin' else 0; half = im.width * px / 2
        a = im.crop([round(n) for n in ((x + shift - s / 2 + half) / px, (tall + ABOVE - y - s / 2) / px, (x + shift + s / 2 + half) / px, (tall + ABOVE - y + s / 2) / px)]).resize((768, 768), Image.LANCZOS); b = io.BytesIO(); a.save(b, 'WEBP', quality=95)
        job = dict(prompt='a figure', params=dict(sampler_name='k_euler', cfg_scale=5, width=768, height=768, steps=1, n=1, control_type='depth', return_control_map=True, denoising_strength=1.0), models=['stable_diffusion'], nsfw=False, censor_nsfw=True, r2=False, source_image=base64.b64encode(b.getvalue()).decode(), source_processing='img2img')
        for _ in range(3):
            i = c.call('/generate/async', job)['id']; t0 = time.time()
            while time.time() - t0 < 240:
                time.sleep(5); s_ = c.call('/generate/check/' + i)
                if s_['done'] or s_['faulted']: break
            if s_['done']: return Image.open(io.BytesIO(base64.b64decode(c.call('/generate/status/' + i)['generations'][0]['img']))).convert('L').resize((512, 512))
        raise RuntimeError(f'{who} {v} {k}')
    with ThreadPoolExecutor(6) as pool:
        got = {}
        for v in SHEET[who][1]:
            for k, t in enumerate(tiles(who)): got[v, k] = pool.submit(one, v, k, t); time.sleep(1.2)
        for v in SHEET[who][1]:
            o = Image.new('L', (2048, 512)); [o.paste(got[v, k].result(), (512 * k, 0)) for k in range(4)]; o.save(art / f'{v}-depth.png'); print(who, v, flush=True)


def face(who, work):
    """the same 468 points on the elf's front drawing and on the base head (see cast_sheets.py); face_landmarker.task in WORK_DIR"""
    c.SCALE[who] = dict(head=(0, SHEET[who][3] + ABOVE, .1684)); c.FINE = PX[who] / 2.4; c.face(who, work)


sheet_mid = lambda b: (b[0] + b[2]) / 2


if __name__ == '__main__': dict(draw=draw, sharpen=sharpen, measure=measure, depth=depth, face=face)[sys.argv[3]](sys.argv[1], pathlib.Path(sys.argv[2]))
