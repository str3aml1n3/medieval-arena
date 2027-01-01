"""The ogre's drawings: front, side and back of one creature, drawn with AI Horde and brought to one scale.

Run:  python tools/ogre_sheets.py WORK_DIR draw       whole sheets, one per seed: pick one by eye, name it in SEED
      python tools/ogre_sheets.py WORK_DIR sharpen    each view and each head drawn over once more, larger
      python tools/ogre_sheets.py WORK_DIR measure    -> art/ogre/{front,side,back}.jpg (1.25 mm a pixel) and *-head.jpg (0.6 mm),
                                                      top row at 2.24, his middle in the middle
Works like cast_sheets.py, whose models and settings it uses (HORDE_KEY in the environment). Ask for no bare chest close-ups:
they come back censored.
"""
import pathlib, sys
import numpy as np
from PIL import Image
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import cast_sheets as c

ASK = c.ASK.replace('of the very same man', 'of the very same creature').format(c.DOWN) + 'The creature is an enormously fat, obese ogre, a fantasy monster. His gigantic round pot belly is the widest part of him, bulging far out in front and hanging down over his belt, with fat rolls at the sides, sagging fat chest and a huge broad back; in profile the belly sticks out far beyond his chest and his chin. Very thick long arms, big hands, short thick legs and big bare feet. Grey-green warty leathery skin with wrinkles and scars, paler on the belly. A small bald head sunk between the shoulders, angry heavy brow, small yellow eyes, broad flat nose, pointed ears, wide mouth with two large lower tusks pointing up, double chin. He wears a wide brown leather belt with a big iron buckle under his belly, a ragged brown fur kilt down to the knees, hammered iron shoulder plates with leather straps, leather bracers with iron studs on the forearms, fur wraps on the shins.'
BRIEF = 'huge fat ogre monster, grey-green warty leathery skin with fine wrinkles, pale belly, yellow eyes, ivory lower tusks, hammered iron shoulder plates with rivets, brown leather straps, wide leather belt with iron buckle, ragged brown fur kilt, studded leather bracers, fur shin wraps, bare feet'
SEED = 4                                                        # the sheet that was picked, and where the three views and their heads stand on it
VIEWS = {'front': (20, 95, 600, 965), 'side': (620, 95, 970, 965), 'back': (990, 95, 1536, 965)}; HEADS = {'front': (198, 95, 438, 335), 'side': (662, 95, 902, 335), 'back': (1150, 95, 1390, 335)}
METRE, MID, SOLES = .002619, {'front': 318, 'side': 815, 'back': 1281}, 947       # metres a pixel of the sheet (he stands 2.2), his middle's columns, his soles' row


def draw(work): c.many([((work / f'ogre-sheet{s}.png', ASK, 1536, 1024, s, ['Z-Image-Turbo'], 10, 1, 'k_euler', False), {}) for s in range(1, 17)])


def sharpen(work):
    im = Image.open(work / f'ogre-sheet{SEED}.png'); how = (4, ['Juggernaut XL', 'AlbedoBase XL 3.1'], 30, 6, 'k_dpmpp_2m', True); jobs = []
    for v, say in (('front', 'seen from the front'), ('side', 'strict side profile view'), ('back', 'seen from behind')):
        a = im.crop(VIEWS[v]); w = round(a.width * 1600 / a.height / 64) * 64; jobs.append(((work / f'ogre-{v}.png', f'full body, {say}, {BRIEF}{c.STYLE}', w, 1600, *how), dict(src=a.resize((w, 1600), Image.LANCZOS), strength=.3)))
        jobs.append(((work / f'ogre-{v}-head.png', f'head close-up, {say}, {BRIEF}{c.STYLE}', 1024, 1024, *how), dict(src=im.crop(HEADS[v]).resize((1024, 1024), Image.LANCZOS), strength=.38)))
    c.many(jobs)


def measure(work, out=c.ROOT / 'art' / 'ogre'):
    import cv2
    for v in VIEWS:
        for head, box, px, half, n in (('', VIEWS[v], .00125, .82, 1808), ('-head', HEADS[v], .0006, .32, 1100)):
            im = np.asarray(Image.open(work / f'ogre-{v}{head}.png').convert('RGB')); x = MID[v] + (np.arange(int(2 * half / px)) * px - half) / METRE; y = SOLES - (2.24 - np.arange(n) * px) / METRE; X, Y = np.meshgrid((x - box[0]) / (box[2] - box[0]) * im.shape[1] - .5, (y - box[1]) / (box[3] - box[1]) * im.shape[0] - .5)
            Image.fromarray(cv2.remap(im, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT if head else cv2.BORDER_REPLICATE, borderValue=(1, 2, 3))).save(out / f'{v}{head}.jpg', quality=93, subsampling=0)


if __name__ == '__main__': dict(draw=draw, sharpen=sharpen, measure=measure)[sys.argv[2]](pathlib.Path(sys.argv[1]))
