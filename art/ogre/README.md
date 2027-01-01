# The ogre's drawings

[tools/build_ogre.py](../../tools/build_ogre.py) builds the model from these pictures; the game itself does not load them. They were made on the [AI Horde](https://aihorde.net) with [tools/ogre_sheets.py](../../tools/ogre_sheets.py), which holds the prompts.

- `sheet.jpg`: the sheet that was picked (Z-Image-Turbo, seed 4): one ogre from the front, the side and behind.
- `front`, `side`, `back.jpg` and `*-head.jpg`: each view and each head drawn over once more at a larger size (Juggernaut XL or AlbedoBase XL 3.1, strength 0.3 and 0.38), then brought to one scale: 1.25 mm a pixel, the heads 0.6 mm, for an ogre who stands 2.2 m (the game makes him three).
- `club0` to `club3.jpg`: the club from four sides, painted over plain pictures of its shape from [tools/ogre_views.py](../../tools/ogre_views.py) (strength 0.42 to 0.5). Prompt: giant crude wooden war club made from a tree trunk, cracked brown bark and wood grain, iron bands and spikes, leather wrapped grip.

His drawn hands hang open, so the fists are MakeHuman's (CC0, see `tools/cast_hand.py`), made thick and closed round the club, in the drawn skin. He is built broader than drawn, with a good deal more belly (`fatter()` in build_ogre.py).
