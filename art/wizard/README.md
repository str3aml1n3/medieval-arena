# The wizard's drawings

One man from the front, the side and behind, drawn by [AI Horde](https://aihorde.net). His model is measured from these pictures and painted with them ([tools/build_cast.py](../../tools/build_cast.py)). The game itself does not load them.

| File | What it is |
|---|---|
| `sheet.jpg` | The sheet as it was drawn: Z-Image-Turbo, 10 steps, guidance 1, 1536×1024, seed 23 |
| `front.jpg`, `side.jpg`, `back.jpg` | Each view sharpened (Juggernaut XL or AlbedoBase XL, image to image at 0.3) and brought to one scale: 1.1 mm a pixel, soles on row 1870 |
| `front-head.jpg`, `side-head.jpg`, `back-head.jpg` | The head, sharpened on its own at 0.4: 0.35 mm a pixel |
| `face.npz` | 468 numbered points of the face, found in the drawing and on the base head it is pulled from |

The prompts, and every step from the sheet to these files, are in [tools/cast_sheets.py](../../tools/cast_sheets.py).

Most image models draw three different men when asked for three views. Z-Image-Turbo draws the same man, in about one sheet out of eight.
