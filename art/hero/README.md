# The hero's drawings

Drawn by Google's Nano Banana image model (`gemini-nano-banana-3`, 16:9, 4K). [tools/build_hero.py](../../tools/build_hero.py) builds the hero from them; the game itself does not load them. `color.jpg` came first, from a screenshot of the previous model; the others were made by giving `color.jpg` back with the prompts below. If you redraw them, update the rows and columns at the top of [tools/hero_maps.py](../../tools/hero_maps.py).

**color.jpg**

Character turnaround sheet for 3D modelling. The same man three times on one plain flat mid-grey background, evenly spaced in a row: LEFT = exact front view, MIDDLE = exact side view with him facing toward the RIGHT edge of the image, RIGHT = exact back view. Strictly orthographic, no perspective, camera level at mid-body. All three figures have identical height, with the top of the head, chin, shoulders, belt, knees and soles on the same horizontal lines. Full body, head to soles visible, with margin.
Pose, identical in all views: standing upright in a symmetric A-pose, arms straight and held out from the body at 40 degrees below horizontal so there is a clear gap between arms and torso, both hands closed in fists, legs straight and a little apart with a clear gap between them, feet pointing forward, head level, neutral face, mouth closed. In the side view the near arm points straight toward the camera and downward, so it hides little of him.
Who: the medieval sell-sword of the reference picture, with natural, realistic adult proportions (about 7.5 heads tall, believable shoulder width). A weathered man near forty, dark brown hair swept back, full trimmed beard, broken nose. Red wool hood thrown back and a short shoulder mantle with a dagged hem, dark leather brigandine with rows of small brass rivets, diagonal leather strap, wide belt, short mail hem, short quilted linen skirt, quilted linen sleeves, steel spaulders, elbow cups, vambraces, bare hands, dark green wool hose, steel knee cups and greaves, brown leather boots. No sword, no scabbard, no dagger, no loose dangling parts.
Style: realistic, high detail, completely flat even shadowless lighting like a texture scan, no cast shadows, no ground, no text, no lines, no labels.

**normal.jpg**

Convert this exact image. Keep every outline, position, size and detail pixel-aligned with the input: same framing, same three figures, nothing moved, added or removed. Output the camera-space surface NORMAL MAP of the three figures, OpenGL convention: red = surface facing image right, green = facing image up, blue = facing the camera. Surfaces facing the camera are RGB(128,128,255). Both the large rounded form (chest, arms, legs, head as volumes, turning smoothly to pink/cyan/green at their outlines) and the fine detail (folds, plates, straps, rivets, quilting, mail, face, hair). Ignore all colours, materials and painted shading. Background flat RGB(128,128,255). No lighting.

**depth.jpg**

Convert this exact image. Keep every outline, position, size and detail pixel-aligned with the input: same framing, same three figures, nothing moved, added or removed. Output the metric DEPTH MAP of the three figures as smooth linear greyscale: brightness is proportional to closeness to the camera, one single shared scale for all three figures. Nearest surface pure white, farthest visible body surface dark grey, background pure black. Orthographic depth. Every body volume (torso, head, each arm, each leg, feet) must be rounded, getting continuously darker toward its outline, with smooth gradients, no outlines, no texture, no colours, no shading or lighting effects. In the front and back views the feet, chest, hood and shoulders have their true relative depth.

**metal.jpg**

Convert this exact image. Keep every outline, position and size pixel-aligned with the input: same framing, same three figures. Output a METALNESS MASK: pure white where the surface is bare steel, iron, mail or brass (spaulders, elbow cups, vambraces, knee cups, greaves, chain mail, buckles, rivets, brooch), pure black everywhere else (skin, hair, wool, linen, leather, background). Flat black and white only, no shading, no outlines.
