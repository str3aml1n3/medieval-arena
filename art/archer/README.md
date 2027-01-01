# The archer's drawings

Painted with [AI Horde](https://aihorde.net) (Juggernaut XL and AlbedoBase XL 3.1, upscaled with RealESRGAN), over pictures of the archer's own shape. [tools/build_cast.py](../../tools/build_cast.py) projects them onto the model; the game itself does not load them.

Asked in words for three matching views, these image models drew three different people in three different poses. So the order is the other way round from the [hero](../hero/README.md): first the shape, then the drawing.

1. [tools/cast_shape.py](../../tools/cast_shape.py) sculpts the archer on the hero's measured body: his head, hands, feet and joints, with each garment added as a solid.
2. [tools/cast_sheets.py](../../tools/cast_sheets.py) photographs that from the front, side and back with every garment in one flat colour, has the sheet repainted (img2img at 0.62), and then each view again, larger (at 0.38 and 0.5). The outlines stay where the shape has them.
3. The best painting of each view was picked by eye (front at 0.5, side and back at 0.38) and saved here. Another run gives other faces: painting at random is part of it.

**Who**, in both prompts (the rest of them is in `cast_sheets.py`):

A lean weathered medieval ranger man with short brown stubble beard, under a raised moss green wool hood with a dagged shoulder mantle, brown leather jerkin with stitched seams and scuffs, cream linen sleeves and tunic hem, dark leather bracers with laces, wide leather belt, diagonal leather strap, brown wool hose, tall soft brown leather boots
