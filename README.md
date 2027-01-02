# Medieval Arena

An original third-person arena duel that runs in the browser. You fight a Thornbeak, a thorn-backed flightless bird-beast, in a stockade of logs and stone hung with bright bunting, under a wide blue sky that clouds over and storms. High overhead, a vast dome-shaped force barrier covers the town: mostly invisible, it shows as drifting patches of glowing, branching veins that stream and breathe like a living membrane, a glow along the horizon, and arcs of lightning that crackle across it and send ripples through it. Around it is a medieval town of timber-framed houses, a bell tower, a city wall and a castle on a hill.

**Play:** https://str3aml1n3.github.io/medieval-arena/

The Thornbeak, an original creature, was drawn by Google's Nano Banana image model: the whole bird from the side, front and back, and then the parts that drawing hides, like a model kit: the body without its legs, the same from above and below, a leg, a foot, the tail and a thorn, each with a matching normal and depth map ([art/thornbeak](art/thornbeak)). [tools/bird_maps.py](tools/bird_maps.py) measures its shape from those. [tools/build_thornbeak.py](tools/build_thornbeak.py) thins the parts to about 39k triangles, puts them together on the game's joints, projects the drawings back on as textures, recolours them for the Ashen and the Bloodcrest kinds, and exports [models/thornbeak.glb](models/thornbeak.glb) and `textures/thornbeak-*.jpg`. The start of that script says how to run it. The game animates the joints procedurally.

The hero, an original sell-sword, is a weathered man near forty with swept-back hair, a full beard and a once-broken nose. He wears a red wool hood and mantle over a riveted leather brigandine and a quilted gambeson, with mail at the hem and steel on his shoulders, arms and legs. Google's Nano Banana image model drew him from the front, side and back, then drew the same sheet again as a normal map and a depth map ([art/hero](art/hero)). A second side view, with the arm taken off, shows the belts and plates the arm hides. [tools/hero_maps.py](tools/hero_maps.py) measures his body from those: it solves for the surfaces that fit the normals, the depth and the side outline together. [tools/build_hero.py](tools/build_hero.py) thins that shape to about 64k triangles, projects the drawing back on as textures, ties it to the game's joints, models his sword and scabbard, and exports [models/hero.glb](models/hero.glb) and `textures/hero-color.jpg`, `hero-normal.jpg` and `hero-metal.jpg`. The start of that script says how to run it. The game falls back to a simple hero built in game.js if the file fails to load.

His shield, a small targe of battered steel with rust in its seams, was drawn with AI Horde from the front and back over one template, then from the side and three-quarters ([art/shield](art/shield)). [tools/build_shield.py](tools/build_shield.py) builds the dished, dented plate with its rings, boss, rivets and straps where the drawings show them, projects the drawings back on, and exports [models/shield.glb](models/shield.glb) and `textures/shield-*.jpg`.

The archer and the wizard stand on the same skeleton, so all his movements fit them. Each is built from drawings of one man from the front, the side and behind, made with AI Horde ([tools/cast_sheets.py](tools/cast_sheets.py), pictures in [art/archer](art/archer) and [art/wizard](art/wizard)). Clothes, hair and beard are measured off the drawings ([tools/cast_shape.py](tools/cast_shape.py)). The head is a real anatomical one, pulled onto the drawn face point by point ([tools/cast_head.py](tools/cast_head.py)), and the hands are bent at their finger joints until they close round a handle ([tools/cast_hand.py](tools/cast_hand.py)); both start from MakeHuman's base mesh (CC0). [tools/build_cast.py](tools/build_cast.py) paints the drawings onto all of it and exports `models/archer.glb` and `models/wizard.glb`. Their bow, quiver, arrows and staff are built in [characters.js](characters.js).

The club ogre, an original creature, is three metres of fat with a spiked tree trunk in his fist. Like the archer and the wizard he comes from drawings: one sheet of the same ogre from the front, the side and behind, made on the [AI Horde](https://aihorde.net) ([tools/ogre_sheets.py](tools/ogre_sheets.py), [art/ogre](art/ogre)). His body, face, armour and fur are measured off it ([tools/ogre_shape.py](tools/ogre_shape.py)); [tools/build_ogre.py](tools/build_ogre.py) thins that shape, puts the drawings on it as colour and relief, adds fists that close round the club, ties it all to joints and exports [models/ogre.glb](models/ogre.glb) and `textures/ogre-*.jpg` (about 63k triangles with the club).

The goblin, the cave elf and the skeleton warrior came about the same way: drawn on the AI Horde from the front, the side and behind ([tools/foe_sheets.py](tools/foe_sheets.py), [art/goblin](art/goblin), [art/elf](art/elf), [art/skeleton](art/skeleton)), measured ([tools/foe_shape.py](tools/foe_shape.py)) and built ([tools/build_foe.py](tools/build_foe.py)). Their weapons and the orb are built from drawings too ([tools/build_foe_arms.py](tools/build_foe_arms.py), [art/foes](art/foes)).

The leather and hammered steel of his sword and scabbard are tiling normal maps, also painted by Nano Banana. [tools/build_normals.py](tools/build_normals.py) asks for them, makes them tile, evens them out, and checks and if need be flips the green channel. To make new ones, run `NANOBANANA_KEY=... python3 tools/build_normals.py` (needs Pillow and numpy).

The town around the arena mixes four kinds of house: timber-framed houses, tall gable-fronted townhouses, plank-walled houses with lean-to sheds, and stone cottages. Their roofs are clay tile, slate, wooden shingle or thatch, built course by course from individual tiles that stand proud of the course below, with uneven, sagging lines. Plaster, stone, wood and iron are darkened and weathered with soot streaks, damp, moss and rust. Two stretches of the arena palisade and its gate have been rebuilt in stone. Neighbouring houses never share a type, roof covering or plaster. The stone is a matched set of colour, normal and roughness maps: the mortar is sunken and dead matte, the blocks are dry and rough, without a shine at glancing angles. Slate and clay roofs get the same treatment from their tile textures, and the hero's steel carries a scratched, smudged roughness texture, so reflections break up across every surface. The arena floor is warm brown, packed earth with patches of gravel, a ring trodden round the middle, a path in from the gate, and soggy green patches where grass still clings on. It is churned with mud and old stains, has puddles in its hollows, and is littered with straw and spent arrows, some stuck in the sand and the palisade.

The time of day follows your own clock: the sun rises at six and crosses the sky, the evening burns orange, and at night the arena is lit by the moon and the torches under a sky full of stars. The weather changes as you fight. Dry spells and showers take turns: clouds build into a grey lid, the sun is buried, the haze closes in and the light goes flat. Then rain slants across the stockade and splashes in the sand, the ground, stone and timber darken and turn slick, and the barrier strikes more often. Afterwards everything dries out slowly. The settings can also hold it dry or keep it raining.

Everything else is generated at runtime with [three.js](https://threejs.org): the other models are built from primitives, the textures are drawn on canvas, and the sounds are synthesized with the Web Audio API. The music is an original, slow and dark piece in D minor with Phrygian colour (62 BPM), written as MIDI note data and played with sampled General MIDI instruments: string ensemble, choir, pizzicato, harp, tubular bells, nylon guitar (standing in for a lute), French horn, trumpet, recorder, timpani, taiko war drums and toms. The samples come from the FluidR3_GM SoundFont (CC-BY 3.0) via [midi-js-soundfonts](https://github.com/gleitz/midi-js-soundfonts). There are three themes: day, night and a driving combat theme in the spirit of Gothic's battle music. At night crickets chirp around the arena. Apart from the music samples and the textures of the hero and the Thornbeak, there are no external art or audio assets.

## Combat
- **Rhythm combos:** attack, then strike again once the cut has landed, when the blade glints, to chain up to six strikes: a chop, two cross-cuts, a turn-around strike (a full spin that cuts everything around you), a weaving double cut (down to the left, the blade rolls over, down to the right — it can land twice), then a heavy overhead. The window lasts through the recovery and a moment after it, so there's time to find the rhythm. Pressing before the cut lands (mashing) breaks the chain and shows TOO EARLY.
- **Directional swings:** hold A or D while attacking.
- **Parry:** hold right mouse (Classic) or K / action + S (Gothic). He takes the blow on his shield, which costs much less stamina than the bare blade. Stops pecks and staggers the beast. The charge drains a lot of stamina and can break your guard.
- **Jump / step back:** Space jumps; locked on, it steps back instead, with brief invulnerability, and can cancel your swing recovery.
- **Three fighters:** choose on the title screen; the choice is remembered, and in co-op everybody picks their own. The same keys, chain and timing work for all three. All three can be played in VR.
  - **Swordsman:** sword and shield, 100 health.
  - **Archer:** 85 health. Two quick arrows, then a heavy one that pierces up to three beasts. A / D shoots while slipping to that side. Parrying with the bow costs half as much stamina again.
  - **Wizard:** 75 health. Two bolts that bend towards their target, then a fireball that burns everything around it. A / D throws three shards in a fan. His guard is a glowing ward.
  - Locked on, they shoot at the target; otherwise at the beast nearest to where they look. Arrows and bolts from behind hurt more, like the sword.
- **Lock-on:** on desktop with Classic controls it comes on whenever the sword is drawn (Tab turns it off); with Gothic controls hold the action key (LMB / E) to lock on, or press Tab to keep it on. On phones it's on by default. It stays on the same beast until that beast falls, and a gold chevron marks it. Flick the mouse left or right to switch to the next beast on that side.
- **The bar at the top** shows the beast you're locked on to; without a lock, the one you cut last, or else the nearest. In a pack it also says how many are left.
- **From behind:** a cut into a beast's back bites deeper, always staggers it, and even stops a charge.
- **Knock-down:** a charge that hits you clean, without a parry, throws you flat on your back. Press Space (or attack, or W) to get up. You can't be hurt while you're down or getting up.
- **Weight:** every blow freezes the action for a beat, longer the harder it lands. The beast squashes, flashes and springs back, streaks and a flash burst from the wound, and the camera takes a knock along the blow (*Camera shake* in the settings scales that, down to none). Boots, claws and bodies leave prints and scuffs in the dirt.
- **Reading the beast:** its eyes flare before every strike. It circles, pecks (sometimes twice), crouches and screeches before a charging lunge, and leaps back to break long combos. In a pack they take turns: at most two press you at once while the rest circle. Later beasts learn to read your wind-up and spring aside, often pecking straight back in, so pick your moments.
- **The club ogre** is slow to turn and hard to stagger: light cuts only stop him when enough land close together. He has three attacks. The *overhead slam* shakes the ground around the club's head: step aside or jump as it falls, then cut him while the club is stuck (those blows bite a quarter deeper). The *sweep* covers everything in front of him, but is light enough to parry cheaply. From a distance he roars and *charges belly first*. The slam and the charge knock you flat.
- **Goblins** are small, quick and cowardly. They come in packs, cut once or twice and run. When one crouches and shrieks, he is about to leap: step aside.
- **The skeleton warrior** keeps his shield up. Light cuts from the front glance off it: get round him, hit him while he strikes, or break the shield down with a heavy blow or three light ones, which leaves him open for a moment.
- **The cave elf** fights with two daggers: chains of cuts, a long dart and a thrown knife, which you can parry. Now and then she vanishes in a puff of shadow and steps out behind you. Turn round and raise your guard.
- **The floating orb** keeps its distance and shoots blue bolts. Sidestep them, or parry one and it flies back at the orb.
- **Rounds:** twelve of them, and then the arena is yours. New foes are first met alone or in easy company and come back mixed: a Thornbeak, two goblins, a skeleton, an orb over two goblins, the Ashen Thornbeak with one of its brood, the club ogre (round six), the cave elf, skeletons under an orb, a goblin raid led by an elf, the Bloodcrest Thornbeak with two orbs, two elves with a skeleton, and in the last round the ogre, an orb, a skeleton and an elf one after the other. After that you can fight on without end, drawn by lot and harder every time. No more than four foes are in the arena at once.

## Play together
Up to four fighters can share the arena, each on their own computer, phone or headset. Press **Play together** on the title screen and **Open a room**, then give your friends the five-letter code or the invite link. They can join before the fight or in the middle of it. The beasts get tougher with every companion and choose whom they go for; whoever falls gets up again once the others win the round. The player who opened the room hosts the fight, so it ends when they leave. To play in VR, join on the page first and then press **Enter VR**.

## Controls
There are two desktop schemes; switch between them under Controls, on the title screen or in the pause menu. Each keeps its own lock-on choice.

**Classic** (the default) is the game's original scheme: click to strike, hold right mouse to parry, and lock-on comes on by itself whenever the sword is drawn (Tab turns it off).

| Key | Action |
|---|---|
| W / S | forward / back |
| A / D | turn (strafe when locked on) |
| Q / E | strafe |
| Shift | run |
| Ctrl / F | draw / sheathe |
| LMB / J | strike (draws the sword first if needed); again as the blade glints to chain; hold A / D for a side cut |
| RMB / K (hold) | parry |
| Space | jump; step back when locked on; get up when knocked down; held with A / D: strafe |
| Tab | lock-on (on by itself while the sword is out) |
| Arrows, Enter, Esc | in the menus: move, pick, go back (Enter alone starts, fights again or resumes) |
| Mouse flick | switch the locked-on beast |

**Gothic** uses the action key, as in medieval-sim: hold left mouse or E to draw the sword and lock onto the nearest beast; clicking it never strikes. While you hold it the movement keys fight instead of walking: W strikes and, pressed again as the blade glints, runs the combo (chop, cross-cuts, turn-around, weave, heavy); A and D cut to the left and right at any point in it; S guards. A strike pressed while the sword is still coming out follows the draw.

| Key | Action |
|---|---|
| W / S | forward / back |
| A / D | turn on the spot |
| Space / RMB held + A / D | strafe |
| Shift | run |
| Ctrl / F | draw / sheathe |
| LMB / E (hold) | action key: locks on to the beast in front while held |
| action + W / A / D | strike forward / left / right (press again to chain) |
| action + S | guard |
| J | quick strike (follows the combo) |
| K | parry (or hold the action key + S) |
| Space / RMB (tap) | jump; step back when locked on; get up when knocked down |
| Tab | keep lock-on on |
| Mouse flick | switch the locked-on beast |

In both:

| Key | Action |
|---|---|
| R (hold) | look back |
| H | show / hide the controls tip |
| N | music on/off |
| M | mute all |
| Esc | pause menu (controls, settings, restart, main menu) |

**With a gamepad** (Xbox, PlayStation, Switch Pro and most others; just press a button): the left stick moves (click it to run), the right stick looks, and locked on, a push of it to the side switches beast (so does the d-pad). X, RB or RT strikes (with the left stick to the side: a side cut), hold LB or LT to parry, A or B jumps or steps back, Y draws or sheathes the sword, R3 or View toggles lock-on, d-pad up / down zooms the camera, and Start pauses. In the menus the d-pad or left stick moves, A picks, B goes back and LB / RB change tab. Hits and parries rumble the pad.

**On a phone held upright**, the controls are simplified for thumbs: a joystick in the lower-left corner moves you, and the rest of the screen is for fighting. Tap to strike (tap again as the blade glints to chain), touch and hold to guard, swipe left or right for a side cut, and swipe down to step back or get up. The sword draws itself, lock-on is always on, and ⇄ switches beast.

**Held sideways**, touch controls appear: a joystick under your left thumb and a look-pad for your right (drag to look, flick to switch beast), plus STRIKE, PARRY, STEP, DRAW, LOCK and pause buttons. The game goes full screen when you enter the arena. Resolution adapts to the frame rate on every device, so slower phones and laptops stay smooth.

**In VR (Oculus Quest 2 / WebXR):** open the page in the Meta Quest Browser and press **Enter VR** on the title or pause screen (supports both Touch controllers and optical hand tracking). Swing the sword hand physically to slash — fast swings land heavy blows, back cuts stagger and deal bonus damage, the shield on your other hand blocks whatever it faces, and raising the blade in front of you parries incoming pecks and charges. Move with the off-hand thumbstick (click to run), hold the off-hand trigger or pinch to aim a parabolic teleport arc and release to teleport, and use the dominant stick to snap or smooth turn (or push forward to teleport in *Stick + Teleport* mode). On the headset the picture size adapts to keep the frame rate steady; *Show frame rate* in the settings shows both over the off hand. Health and stamina are the red and gold bands on your sleeve. Press **X** / **B** for the 3D VR pause and settings menu (to switch between *Stick + Teleport*, *Thumbstick only*, *Teleport only*, turning mode, and sword hand), **Y** to draw or sheathe, and **A** or off-hand grip to step back or get up.

- **Archer in VR:** the bow is in the hand that doesn't hold the sword. Bring your weapon hand to the string, hold the trigger or grip (or pinch), pull back and let go. The arrow flies along the line between your two fists. A longer pull hits harder, and holding a full draw for half a second makes it a heavy arrow (both hands buzz). Hold the bow up in front of you to parry.
- **Wizard in VR:** point and press the trigger for a bolt, hold it until it buzzes and let go for a fireball, press the grip for three shards, or flick the staff to throw a bolt where you look. Hold your free hand up in front of you and the ward blocks whatever it faces.
- **Changing fighter or hands:** the VR menu (X or B) has both. With bare hands, the archer teleports by pinching with the weapon hand away from the string.

Click the game to capture the mouse for turning and camera pitch; pull the mouse up past level to drop the camera low and look up into the sky. The mouse wheel zooms.

## Development
The loading, title and pause screens show the build number and date from [version.js](version.js), so you can tell which version is deployed. Bump it with every change: `python3 tools/bump_version.py`.

The icon (`favicon.ico`, `apple-touch-icon.png`, `icon-512.png`) is drawn by [tools/build_icon.py](tools/build_icon.py): `python3 tools/build_icon.py .` (needs Pillow).

### itch.io
`python3 tools/build_itch.py` packages the game as `dist/medieval-arena-itch.zip`, an HTML5 upload for itch.io. It carries its own copies of three.js and the soundfont samples, so the page works without unpkg or GitHub Pages. The [Publish to itch.io](.github/workflows/itch.yml) workflow builds that zip on every push to `main` (or when run by hand), attaches it to the run, and pushes it with butler to the `html5` channel once two settings exist under *Settings > Secrets and variables > Actions*: the secret `ITCH_IO_KEY` (from itch.io's API keys page) and `ITCH_IO_TARGET_PATH` (`user/game`, as a variable or a secret). On the itch.io edit page, set the kind of project to HTML, tick *This file will be played in the browser* on the upload, and turn on the fullscreen button; a viewport of 1280×720 suits the game. The cover, screenshots, description and settings for the page are in [docs/itch](docs/itch/PAGE.md).

See [docs/GAME.md](docs/GAME.md) for how the game is put together. Add `?auto=1` to the URL to skip the title screen, and `?round=4` to start at a later round (round six is the ogre's; best rounds aren't kept then). `window.__game` exposes the game state, and `__game.step(seconds)` runs the world without drawing, which makes quick checks easy from the console.

Several mechanics are adapted from the medieval-sim project: sticky, front-weighted lock-on, beasts reading your swings, knock-downs, the weather, the look-back key, strikes landing where you look, raw mouse input, and the debug hooks.
