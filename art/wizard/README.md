# The wizard's drawings

Painted with [AI Horde](https://aihorde.net) (Juggernaut XL and AlbedoBase XL 3.1, upscaled with RealESRGAN), over pictures of the wizard's own shape. [tools/build_cast.py](../../tools/build_cast.py) projects them onto the model; the game itself does not load them.

Asked in words for three matching views, these image models drew three different people in three different poses. So the order is the other way round from the [hero](../hero/README.md): first the shape, then the drawing.

1. [tools/cast_shape.py](../../tools/cast_shape.py) sculpts the wizard on the hero's measured body: his head, hands, feet and joints, with each garment added as a solid.
2. [tools/cast_sheets.py](../../tools/cast_sheets.py) photographs that from the front, side and back with every garment in one flat colour, has the sheet repainted (img2img at 0.62), and then each view again, larger (at 0.38 and 0.5). The outlines stay where the shape has them.
3. The best painting of each view was picked by eye (front and back at 0.5, side at 0.38) and saved here. Another run gives other faces: painting at random is part of it.

**Who**, in both prompts (the rest of them is in `cast_sheets.py`):

An old medieval wizard man with a wrinkled face, bushy eyebrows, long wavy grey beard and long grey hair, a wide-brimmed pointed dark blue felt hat with a leather band, deep blue heavy wool robe with silver embroidered runes on the trims, midnight blue shoulder cape with silver edge, wide leather belt with buckle, leather pouch and an old book, dark leather boots
