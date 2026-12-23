# Medieval Arena

An original third-person arena duel that runs in the browser. You fight a Thornbeak, a thorn-backed flightless bird-beast, in a stockade of logs and stone under a brooding, cloud-heavy sky. High overhead, a vast dome-shaped force barrier covers the town: mostly invisible, it shows as drifting patches of glowing, branching veins that stream and breathe like a living membrane, a glow along the horizon, and arcs of lightning that crackle across it and send ripples through it. Around it is a medieval town of timber-framed houses, a bell tower, a city wall and a castle on a hill.

**Play:** https://str3aml1n3.github.io/medieval-arena/

The Thornbeak is modelled in Blender by a Python script ([tools/build_thornbeak.py](tools/build_thornbeak.py)), which builds roughly 300 overlapping feathers, thorns, a hooked beak and talons around named joints and exports [models/thornbeak.glb](models/thornbeak.glb). To regenerate it, run `blender --background --factory-startup --python tools/build_thornbeak.py -- models/thornbeak.glb`. The game animates those joints procedurally.

The hero, an original sell-sword, is built the same way by [tools/build_hero.py](tools/build_hero.py), which exports [models/hero.glb](models/hero.glb) (about 140k triangles). His head and bare hands are sculpted by [tools/hero_flesh.py](tools/hero_flesh.py): bones, muscles and folds are blended like clay into one surface, and swept-back hair, a full beard, moustache and brows grow out of it as separate locks. He is a weathered man near forty, with a once-broken nose and a scar on his left cheek. Under the armour his clothed body is one piece that bends at the elbows, knees, hips and waist, and the skirt lifts with his legs. Over a diamond-quilted linen gambeson he wears a dark leather brigandine, its rows of plates held by brass rivets in threes and closed down the front with buckled straps, and a mail hem and a pleated, quilted skirt show below it. A red wool chaperon lies over his shoulders in folds, with a dagged hem that falls to a point down the back, a thrown-back hood and its long tail. His steel is ridged spaulders, lames that move with the arms, elbow cups, fluted vambraces, knee cups and greaves over tall boots. He carries a belt pouch, a rondel dagger, and a sword with a wheel pommel and a fullered blade in a matching scabbard. After building, the script bakes ambient occlusion into the vertex colours and weathers them with grime, stains, road dust on the legs and rust in the crevices of the metal. To regenerate it, run `blender --background --factory-startup --python tools/build_hero.py -- models/hero.glb`. The model uses the same joints as the primitive hero in game.js, and the game falls back to that one if the file fails to load.

The hero's quilting, wool, leather, boot leather, hammered steel, mail, skin and hair are normal maps painted by Google's Nano Banana image model. [tools/build_normals.py](tools/build_normals.py) asks for them, then makes them tile, evens them out, and checks and if need be flips the green channel, before saving them as `textures/hero-*.jpg`. To make new ones, run `NANOBANANA_KEY=... python3 tools/build_normals.py` (needs Pillow and numpy).

The town around the arena mixes four kinds of house: timber-framed houses, tall gable-fronted townhouses, plank-walled houses with lean-to sheds, and stone cottages. Their roofs are clay tile, slate, wooden shingle or thatch, built course by course from individual tiles that stand proud of the course below, with uneven, sagging lines. Plaster, stone, wood and iron are darkened and weathered with soot streaks, damp, moss and rust. Two stretches of the arena palisade and its gate have been rebuilt in stone. Neighbouring houses never share a type, roof covering or plaster. The stone is a matched set of colour, normal and roughness maps: the mortar is sunken and dead matte, every block has its own sheen, and wet streaks are slick. Slate and clay roofs get the same treatment from their tile textures, and the hero's steel carries a scratched, smudged roughness texture, so reflections break up across every surface. The arena floor is grey, packed earth with patches of gravel, a ring trodden round the middle, a path in from the gate, and soggy green patches where grass still clings on. It is churned with mud and old stains, has puddles in its hollows, and is littered with straw and spent arrows, some stuck in the sand and the palisade.

The time of day follows your own clock: the sun rises at six and crosses the sky, the evening burns orange, and at night the arena is lit by the moon and the torches under a sky full of stars. The weather changes as you fight. Dry spells and showers take turns: clouds build into a grey lid, the sun is buried, the haze closes in and the light goes flat. Then rain slants across the stockade and splashes in the sand, the ground, stone and timber darken and turn slick, and the barrier strikes more often. Afterwards everything dries out slowly. The pause menu can also hold it dry or keep it raining.

Everything else is generated at runtime with [three.js](https://threejs.org): the other models are built from primitives, the textures are drawn on canvas, and the sounds are synthesized with the Web Audio API. The music is an original, slow and dark piece in D minor with Phrygian colour (62 BPM), written as MIDI note data and played with sampled General MIDI instruments: string ensemble, choir, pizzicato, harp, tubular bells, nylon guitar (standing in for a lute), French horn, trumpet, recorder, timpani, taiko war drums and toms. The samples come from the FluidR3_GM SoundFont (CC-BY 3.0) via [midi-js-soundfonts](https://github.com/gleitz/midi-js-soundfonts). There are three themes: day, night and a driving combat theme in the spirit of Gothic's battle music. At night crickets chirp around the arena. Apart from the music samples and the hero's normal maps, there are no external art or audio assets.

## Combat
- **Rhythm combos:** attack, then strike again once the cut has landed, when the blade glints, to chain up to six strikes: a chop, two cross-cuts, a turn-around strike (a full spin that cuts everything around you), a weaving double cut (down to the left, the blade rolls over, down to the right — it can land twice), then a heavy overhead. The window lasts through the recovery and a moment after it, so there's time to find the rhythm. Pressing before the cut lands (mashing) breaks the chain and shows TOO EARLY.
- **Directional swings:** hold A or D while attacking.
- **Parry:** hold right mouse (Classic) or K / action + S (Gothic). Stops pecks and staggers the beast. The charge drains a lot of stamina and can break your guard.
- **Jump / step back:** Space jumps; locked on, it steps back instead, with brief invulnerability, and can cancel your swing recovery.
- **Lock-on:** on desktop with Classic controls it comes on whenever the sword is drawn (Tab turns it off); with Gothic controls hold the action key (LMB / E) to lock on, or press Tab to keep it on. On phones it's on by default. It stays on the same beast until that beast falls, and a gold chevron marks it. Flick the mouse left or right to switch to the next beast on that side.
- **From behind:** a cut into a beast's back bites deeper, always staggers it, and even stops a charge.
- **Knock-down:** a charge that hits you clean, without a parry, throws you flat on your back. Press Space (or attack, or W) to get up. You can't be hurt while you're down or getting up.
- **Reading the beast:** its eyes flare before every strike. It circles, pecks (sometimes twice), crouches and screeches before a charging lunge, and leaps back to break long combos. Later beasts learn to read your wind-up and spring aside, often pecking straight back in, so pick your moments.
- **Rounds:** odd rounds bring a pack of plain Thornbeaks, one more each time (one, two, three, then four); even rounds bring a single harder bird alone: an Ashen Thornbeak in round two, a Bloodcrest Thornbeak from round four, each stronger than the last. Each kind has its own size: the plain Thornbeak is chest-high to the hero, the lean, long-legged Ashen one about shoulder-high, and the heavy-set Bloodcrest stands a head taller than him; no two birds in a pack are quite the same size.

## Controls
There are two desktop schemes; switch between them in the pause menu (Esc → Controls). Each keeps its own lock-on choice.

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
| H | show / hide the controls tip (also in the pause menu) |
| N | music on/off |
| M | mute all |
| Esc | pause menu (controls, volume, look sensitivity, brightness, weather, lock-on, restart) |

**With a gamepad** (Xbox, PlayStation, Switch Pro and most others; just press a button): the left stick moves (click it to run), the right stick looks, and locked on, a push of it to the side switches beast (so does the d-pad). X, RB or RT strikes (with the left stick to the side: a side cut), hold LB or LT to parry, A or B jumps or steps back, Y draws or sheathes the sword, R3 or View toggles lock-on, d-pad up / down zooms the camera, and Start pauses. On the title and game-over screens A starts; in the pause menu B resumes. Hits and parries rumble the pad.

**On a phone held upright**, the controls are simplified for thumbs: a joystick in the lower-left corner moves you, and the rest of the screen is for fighting. Tap to strike (tap again as the blade glints to chain), touch and hold to guard, swipe left or right for a side cut, and swipe down to step back or get up. The sword draws itself, lock-on is always on, and ⇄ switches beast.

**Held sideways**, touch controls appear: a joystick under your left thumb and a look-pad for your right (drag to look, flick to switch beast), plus STRIKE, PARRY, STEP, DRAW, LOCK and pause buttons. The game goes full screen when you enter the arena. Resolution adapts to the frame rate on every device, so slower phones and laptops stay smooth.

Click the game to capture the mouse for turning and camera pitch; pull the mouse up past level to drop the camera low and look up into the sky. The mouse wheel zooms.

## Development
The loading, title and pause screens show the build number and date from [version.js](version.js), so you can tell which version is deployed. Bump it with every change: `python3 tools/bump_version.py`.

The icon (`favicon.ico`, `apple-touch-icon.png`, `icon-512.png`) is drawn by [tools/build_icon.py](tools/build_icon.py): `python3 tools/build_icon.py .` (needs Pillow).

### itch.io
`python3 tools/build_itch.py` packages the game as `dist/medieval-arena-itch.zip`, an HTML5 upload for itch.io. It carries its own copies of three.js and the soundfont samples, so the page works without unpkg or GitHub Pages. The [Publish to itch.io](.github/workflows/itch.yml) workflow builds that zip on every push to `main` (or when run by hand), attaches it to the run, and pushes it with butler to the `html5` channel once two settings exist under *Settings > Secrets and variables > Actions*: the secret `ITCH_IO_KEY` (from itch.io's API keys page) and `ITCH_IO_TARGET_PATH` (`user/game`, as a variable or a secret). On the itch.io edit page, set the kind of project to HTML, tick *This file will be played in the browser* on the upload, and turn on the fullscreen button; a viewport of 1280×720 suits the game. The cover, screenshots, description and settings for the page are in [docs/itch](docs/itch/PAGE.md).

See [docs/GAME.md](docs/GAME.md) for how the game is put together. Add `?auto=1` to the URL to skip the title screen. `window.__game` exposes the game state, and `__game.step(seconds)` runs the world without drawing, which makes quick checks easy from the console.

Several mechanics are adapted from the medieval-sim project: sticky, front-weighted lock-on, beasts reading your swings, knock-downs, the weather, the look-back key, strikes landing where you look, raw mouse input, and the debug hooks.
