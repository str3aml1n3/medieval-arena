# The drawings of the goblin, the cave elf, the skeleton, their weapons and the orb

The game itself does not load these pictures. They were made on the [AI Horde](https://aihorde.net) with [tools/foe_sheets.py](../../tools/foe_sheets.py), which holds the prompts.

- `../goblin`, `../elf`, `../skeleton`: `front`, `side` and `back.jpg` are one figure from three sides, each drawn over once more at a larger size, and `*-head.jpg` the heads. `*-mask.png` is the figure without its background, `*-depth.png` an estimate of how deep each spot lies, which gives the relief. `elf/face.npz` holds the points of her face that the head is fitted to. [tools/foe_shape.py](../../tools/foe_shape.py) holds the shapes measured off them, [tools/build_foe.py](../../tools/build_foe.py) builds the models.
- Here: the cleaver, dagger, sword and shield, and the orb from the front, the side and behind. [tools/build_foe_arms.py](../../tools/build_foe_arms.py) builds them; the outlines of the blades are traced by hand.
