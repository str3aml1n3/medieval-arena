# The shield's drawings

Drawn with [AI Horde](https://aihorde.net) (Juggernaut XL and AlbedoBase XL 3.1, 896×1152). [tools/build_shield.py](../../tools/build_shield.py) builds the shield from `front.jpg` and `back.jpg`; the game itself does not load them.

1. A plain template of the outline, rim, cross, boss and straps was drawn in code, so that front and back share every outline.
2. `front.jpg` and `back.jpg`: image to image over that template (strength 0.6; the front once more at 0.45 after painting out some stray stars).
3. The mesh was built from those two, and rendered from the side and at three-quarters.
4. `side.jpg`, `three-quarter.jpg` and `back-three-quarter.jpg`: image to image over those renders (strength 0.5), to check the bend, the thickness and the arch of the straps. They also showed the iron calmer than the first model had it, so its fine relief was turned down.

If you redraw the front or back, keep the outline where it is, or update the pixel positions in the build script.
