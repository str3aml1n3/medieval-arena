# The shield's drawings

Drawn with [AI Horde](https://aihorde.net) (Juggernaut XL and AlbedoBase XL 3.1). [tools/build_shield.py](../../tools/build_shield.py) builds the small steel targe from `front.jpg` and `back.jpg`; the game itself does not load them.

1. A plain template of the plate, rim, rings, boss, rivets and straps was drawn in code, so that front and back share every outline.
2. `front.jpg` and `back.jpg`: image to image over that template (strength about 0.57), patches of it turned to bare grey iron in code, then once more at 0.42 so that it reads as corroded metal and not as leather or wood.
3. It was asked for smaller and more metal after that, so the patches were turned round in code (bare steel nearly everywhere, rust kept along rim, rings and rivets) and drawn over once more (0.45 front, 0.42 back). Those are the files here.
4. The mesh was built from those two, and rendered from the side and at three-quarters.
5. `side.jpg` and `three-quarter.jpg`: image to image over renders of the rustier version (strength 0.45), to check how deep the plate is dished and how far the boss stands out.

If you redraw the front or back, keep everything where it is, or update the pixel positions in the build script.
