# Game architecture

Everything runs from one ES module, `game.js` (plus `net.js` for co-op, `characters.js` for the archer and wizard and `foes.js` for the goblin, elf, skeleton and orb), on three.js 0.160 (loaded from unpkg through the import map in
`index.html`). There is no build step. The only files the game loads are `models/hero.glb`, `models/thornbeak.glb`, `models/ogre.glb`, those of `foes.js` and their textures (`textures/hero-*.jpg`, `textures/thornbeak-*.jpg`, `textures/ogre-*.jpg`),
plus the music samples streamed from midi-js-soundfonts. Everything else (geometry, textures, sounds) is generated at
runtime. If a model fails to load, the game falls back to its primitive version.

## Startup (`preload`)
1. Build the town, then load both GLB models.
2. Spawn a throw-away beast and put the sword in the hero's hand, so every material is in the scene.
3. Compile all shaders up front (`renderer.compileAsync`). Physical materials are slow to compile on Windows/ANGLE, and
   this avoids a freeze the first time a beast appears.
4. Start the audio graph. The music samples keep streaming in the background.

The loading screen shows a still of the arena (`textures/loading-wide.jpg`, `loading-tall.jpg` for upright screens) before
any of this runs. `loadTo(pct)` moves the bar, and each model or texture that arrives moves it too. A small inline script in
`index.html` rotates the tips and, if a file never arrives or WebGL is missing, swaps the bar for a message and *Try again*.

## Menus
- Loading, title (`#title`), game over (`#fallen`) and pause share one layout: `.screen` > `.shade` + `.col`. On a phone held upright the name is at the top and the buttons under the thumbs.
- Settings and controls are one sheet with four tabs (`openSheet(tab)` / `closeSheet()`), opened from any menu by a `data-sheet` button.
- A button with `data-sure` asks once more before it acts. `data-quit` goes back to the title (`quitToTitle`).
- `openMenu()` is the menu on top, or null in a fight. While one is open the keyboard goes to `menuKey` and the gamepad to the same `menuMove` / `menuPick` / `menuBack`.
- Behind the title the camera drifts in front of the hero (`updateCamera`), who stands clear of the menu. It holds still with *reduced motion* on.
- With the sword away and nothing to do, on the title and in the arena, he stands in `POSE.atEase`: a hand on the hilt, glancing about and shifting his weight (`atEase(t)`). `P.ease` blends it in and out.
- The buttons' worn metal is a `::before` plate, masked with the wear texture from `uiSkins()`.

## Frame (`loop` → `tick` → `drawFrame`)
`tick(rdt)` advances the world by one step. `dt` is the game time: hit-stop (0.06 to 0.17 s, by the weight of the blow) slows it to 6 % and slow motion (the
killing blow) to 35 %. The camera, HUD and damage numbers run on real time (`rdt`).

`drawFrame` renders in two passes. A depth-only pre-pass draws every opaque mesh with a colourless material, and then
the real pass shades each pixel exactly once. Transparent things, particles, lines, the sky and the barrier only go
through the second pass, on layer 1.

## The world is fixed
While the world is built, `Math.random` is a seeded generator (mulberry32, `TOWN_SEED`). This covers the ground shape, the clutter, the town (each house's type, roof, plaster and size) and the mountains, so every visit shows the same town. Real randomness comes back for play once the town stands. `?seed=N` tries another layout. Within each ring a house type returns no sooner than 3 houses on.

## Wall bases (`groundBlend`)
Where the palisade, stone and plank walls meet the ground, the shader blends in the earth instead of leaving a seam. Ragged, noisy mud creeps up the bottom of each wall and goes matte, and the normals bend toward the ground's, so the base takes the light like the floor does. A matching trodden-mud band runs along the inside of the wall. It's real time, so it works with the moving sun.

## Terrain
`groundH(x, z)` is the single height function. Its small bumps are value noise (`fbm2`), as is `macro()`, the large-scale colour variation, because sine sums showed up as regular waves and stripes. The terrain mesh, feet, blood decals, pebbles, puddles and the rain
splashes all use it.

## Hero
The hero is a joint hierarchy, either `buildHero()` (primitives) or `buildHeroGLB()` (Blender model with the same joint
names). Animation is procedural:

- **Poses** (`POSE`) are sets of joint Euler angles. `blend` mixes two poses, and `applyHero` damps the joints toward
  the target pose at a rate `k`.
- **Strikes** (`SWINGS`, `COMBO`) are a wind-up pose followed by a sequence of strike poses. `cuts` marks which
  segments can wound. The weaving cut lands twice, and the turn-around strike spins the whole body (`visYaw`).
- **Locomotion** is layered over the upper-body pose: hip swing, knee fold, pelvis twist, arm swing, lean into
  acceleration and bank into turns. There is also breathing, an idle weight shift, and writhing after a hit.

### The archer and the wizard (`characters.js`)
`createCast` returns their entries for `CHARACTERS` (`load()` fetches a character, `build()` makes a rig) and the shots. `wearCharacter(id)` swaps the contents of `hero`; `chooseCharacter(id)` is the title screen's picker and saves `settings.char`. A rig may bring its own `poses` (`posed(name)` falls back to `POSE`), `combo`, `sides`, `swings`, `guardCost`, `stride` (shorter steps in a robe), `hand` (which one holds the weapon) and `weapon` (its name on screen).

- **Strikes** with a `shot` go through the same attack state as the sword's. At the moment a blade would land, `cast.loose` lets it fly, and it wounds through `Beast.takeHit`. `times` are wind-up, strike and recovery in seconds.
- **Arms** are led, not posed. `hold` gives each fist a place and a direction in the fighter's own frame, and `lead` bends shoulder, elbow and wrist to get there, blending to the pose when he is hurt, falls or jumps.
- **The bow** bends with its `nock`: whatever moves the nock draws string and limbs (a morph target), which is how companions see it too.
- **Shots** start in one function, shared with companions through `net.share('shot', ...)`. `KINDS` has each kind's size, drop, homing and blast. Used-up shots are kept for the next ones.
- **Cloth:** the models mark what hangs loose (`_SWING`), and `clothMotion` moves it.
- **Models:** each has two meshes, `Clothes` (`textures/<id>-*.jpg`) and `Skin` (head, eyes, hands and hair, `textures/<id>-skin-*.jpg`). The cape and the skirts are single sheets drawn from both sides: with a lining, flutter pushed one side through the other.

### Player states (`P.state`)
| State | What happens |
|---|---|
| `idle` / `block` | Move, turn, parry (right mouse). Stamina regenerates. |
| `draw` | Draw or sheathe the sword. |
| `attack` | Wind-up `w`, strike `a`, recovery `r`. Pressing attack after the strike chains the next strike. Pressing during the wind-up or strike breaks the chain (no mashing). |
| `dodge` | Step back (Space), with 0.28 s of invulnerability. |
| `hurt` | Stunned. A hit from behind uses the pitched-forward `hurtB` pose. |
| `down` | Knocked flat by a charge that landed clean. Space, attack or W gets him up after 0.7 s, and he rises on his own after 2.4 s. Untouchable while down. |
| `getup` | 0.5 s rising crouch, still untouchable. |
| `dead` | Thrashes, then lies still. |

## Input
- **Keyboard and mouse:** the action key works as in medieval-sim. `actionHeld()` is true while left mouse or E is down. It locks on, and with the sword out it turns W / A / D into strikes (`AtkF` / `AtkL` / `AtkR` in `pressed`) and S into a guard; holding a direction when the action key goes down strikes at once. A quick click on its own (under 250 ms, no direction) is a forward strike. Ctrl or F draws the sword. `beforeunload` asks before the tab closes mid-fight, because Ctrl+W can't be blocked.
- **Touch** (`touch`): shown on coarse-pointer devices and as soon as the screen is touched. A floating joystick on the left 45 % of the screen feeds `touch.stick`, which is analog: the speed follows how far the stick is pushed, and pushing it to the rim runs. The rest of the screen is a look-pad that calls the same `look()` as the mouse. The buttons feed `pressed` the same way the keyboard does. On short screens the menus tighten, and in portrait a rotate hint covers the game.
- **Portrait phones:** `touch.portrait` is on when a touch device is taller than it is wide. The joystick zone is the lower-left quarter, and the rest of the screen is gestures. A tap strikes. A touch held 180 ms guards (`touch.parry`); tap or hold is judged from the events' own timestamps. A swipe of 38 px or more sideways is a side cut, and a swipe down is a step back. Lock-on is forced on, and `fitFov()` widens the vertical field of view so the horizontal one stays around 64° or more.
- **Chaining:** the window opens 50 ms after the cut (`winStart = w + a + 0.05`), when the blade glints. A press up to 70 ms before that is queued (`P.queued`) and fires as the window opens; anything earlier sets `P.failed` (TOO EARLY). The window lasts to the end of the recovery, and `chainGrace` adds 0.3 s after it. PERFECT means the strike landed in the first 35 % of the window.
- **Dynamic resolution** (`adaptResolution`): where the browser offers GPU timer queries (`EXT_disjoint_timer_query_webgl2`), the scaler decides on the GPU's own time per frame. It shrinks after two windows over 14 ms and grows while the next step would stay under 11 ms. Without timer queries it uses the median frame time, so hitches don't count, and needs two slow windows in a row. A frame rate pinned at 30, 50 or 60 Hz never shrinks the picture. Each change is logged in `window.__resLog`. The pause menu can fix the resolution instead: the choices are absolute pixel ratios (1×, 0.75×, 0.5×, and up to the screen's own ratio, capped at 1.5×). `?perf=1` or F3 shows a readout: fps, frame and GPU times, resolution, weather, and the last decision. The rain's shader is compiled at load.

## Look
- **Colour grading:** `CustomToneMapping` (a patched shader chunk) is the filmic curve plus saturation, cool shadows and warm highlights. It runs in each material's own tone-mapping step, so there is no extra pass. The sky, barrier and particles write their colours directly and aren't graded.
- **Contact shadows** (`contacts`, `updateContacts`): ambient occlusion under the fighters, worked out in the arena floor's shader from where bodies and feet are (bodies only on touch devices). A fallen body's shadow and blood lie under the body itself (`Beast.middle()`), not where it stood. Crates and barrels have soft discs. It is not full-screen SSAO, which would need an extra pass.
- **Rim light** (`rimHighlight`): a Fresnel term on the fighters, cool and faint on the hero, warm on the birds, scaled by `Daylight.st.rim`. The same function draws the gold lock-on glow and the hit flash.
- **Marks** (`Marks`): boot prints, bird tracks, scuffs and scorches. One instanced mesh with a small atlas; each fades with age.
- **Bunting:** one instanced mesh, waved in the vertex shader by `grassWind`. Grass also bends away from whoever walks through it.
- **GPU particles** (`GpuParticles`: `fxAdd`, `fxDust`): written once at birth, moved entirely in the vertex shader. `fxNorm` (blood, feathers, rain splashes) stays on the CPU, because blood has to know when it lands.
- **Bolts** (`ArenaBolt`): now and then the barrier grounds itself in the arena, away from everyone, and leaves a scorch. It does no damage.
- **Building something new at load:** wrap it in `unseeded(...)`. Even making a mesh draws random numbers (its id), which would rearrange the town.

## Impact and secondary motion
- `impact(p, dir, power)` is the flash, ring and streaks; `cameraPunch(dir, power)` is the camera's shove and lens snap, on a spring in real time and scaled by the Camera shake setting.
- `squash(o, v)` squashes the hero (`P`) or a bird; `springSquash` brings it back. `Beast.ln` draws a bird out along its charge or peck.
- The birds' tails trail their turns on a spring (`Beast.lag`). The hero's mantle, hem and scabbard follow another (`updateCloth`); `clothWeights` finds the cloth in his one-piece body at load.

- **Bars:** Gothic-style bars (`barSkins`). The worn iron frame with tapered, riveted ends is a canvas used as a CSS `border-image`. The grainy, bevelled fills are canvases too, and they are cut by `clip-path` rather than squeezed.
- **Worn UI:** `uiSkins()` draws a grain texture, a quieter backdrop grain and two wear masks (chips, pits, scratches) and hands them to CSS as variables. Big lettering is a rubbed gold gradient clipped to the text and eroded by the wear mask; buttons, touch buttons and panels get the grain and a lighter wear.
- **Wet ground:** `wetGround()` patches the ground materials. A world-space noise mask decides which hollows go dark and glossy first as the rain soaks in (`groundWet`), and `rebakeEnv()` re-captures the sky reflection whenever the cloud cover changes by 0.2, so wet ground reflects a grey sky, not a blue one.
- **Build stamp:** `version.js` (build number and UTC date) is shown on the loading, title and pause screens. `tools/bump_version.py` bumps it.
- **Hero shape:** head, body and hands are one mesh, measured by tools/hero_maps.py from normal and depth maps of him (art/hero). `buildFace`, an earlier head sculpted in code, is kept but nothing calls it now.
- **Hero body** (`bendBody`): the `Body` mesh becomes a skinned mesh on the same joints the poses drive. Each vertex follows up to three joints (`_JOINT`, `_WEIGHT`, numbered as `BODY_JOINTS`). He was drawn with his arms held out, so the shoulders and elbows carry `bind`, their turn in that pose. `grip` on a hand is where the fist holds the sword. `setSwordInHand(inHand, true)` lets the sword glide between hand and scabbard (`easeSword`); `POSE.draw` puts the fist on the hilt, so refit it if the model or the scabbard moves.
- **Bare steel** (`mirrored`, `bladeSteel`, `bladeFacets`): steel looks like steel only through what it mirrors, and `scene.environment` is sky all round, which reads as grey paint. Materials passed through `mirrored(...)` get a second environment map with the palisade, houses and ground in it, baked by `rebakeEnv` along with the sky's. The blade has flat, crisp bevels (its normals are made at load), an anisotropic polish along its length, and a texture drawn once across its width: honed edges, bevels, fuller. Use `mirrored` for any new bare metal.
- **Shield** (`SHIELD`, `loadShield`, `hero.shield`): one mesh from tools/build_shield.py. `setShieldOnArm` moves it between his back (on `Spine`) and his left forearm (on `ElbowL`) with the sword. `holdShield` runs after `applyHero` and sets the left arm so that the shield faces where `SHIELD.guard`, `.carry` or `.swing` says, whatever the chest is doing; knocked down or reeling, the pose's own arm shows. Set `hero.shield.visible = false` for a character without one: blocks then cost what the bare blade costs (16 / 38 stamina instead of 10 / 26). `hero.netParts` lists it for multiplayer.
- **Thornbeak** (`loadBeast`, `buildBeast`): one skinned mesh (`Skin`) and two pairs of eye meshes, measured by tools/bird_maps.py from drawings, normal and depth maps (art/thornbeak). Every bird shares the geometry and textures and has its own skeleton and material. Each vertex follows up to three joints (`_JOINT`, `_WEIGHT`, numbered as `BEAST_JOINTS`), and `bind` on a joint is its turn about X in the drawn pose. Each of `PALETTES` has its own 2048² colour map; the normal and roughness maps are shared. The lock-on highlight strengthens its rim light to gold at the silhouette edges only, so the plumage keeps its colour and texture. The stand-in used if the model fails to load has procedural feather and keratin textures (`triplanarDetail`).
- **Club ogre** (`loadOgre`, `buildOgre`, `Ogre extends Beast`): one skinned mesh (`Skin`), eyes, and the club, a child of `HandR` at `grip`. `bind` on the arm joints is their turn about Z in the drawn pose; with every joint at 0 the arms hang down and the club points forward. `OGRE_POSE` holds his poses, `animate` adds the waddle, the breath and the belly (`jig`, a spring that steps and blows push, and `sag`, which way is down seen from his hips: it hangs, slides to a side, and spreads flat when he lies on his back; its shape at rest is `hang` in tools/build_ogre.py). His states carry the birds' names where the rest of the game asks for them: `peck` is the sweep, `lunge` the slam, `rush` the belly charge; `*Wind` is always a wind-up. Everything `animate` needs is in plain fields of the object, which is what co-op sends; the slam's shake, marks and dust ring go to everyone through `slamGround`. `Beast.move` and `Beast.settle` are the parts both kinds share.
- **Hero textures** (`loadHeroTextures`): colour, normal and metal (green = roughness, blue = metal), 2048² each, laid out by tools/build_hero.py. The sword and scabbard use two tiling normal maps instead. A texture that fails to load is skipped.
- **Mountains:** one ring of terrain pushed up by ridged noise, with vertex colours for the forested foothills, the rock and the snow.
- **Reflections:** materials avoid the plastic look. There's no clearcoat on the armour, leather or boots; the stone and roof sheen is neutral and weaker; and the sky reflection on dull surfaces is turned down. A patch to `lights_fragment_end` adds approximate specular occlusion: the sky reflection on non-metals fades with the direct light reaching the point, down to a third in full shadow.
- **Grass:** each tuft is a clump of 11 curved, tapering blades with vertex colours, swaying in the wind in the vertex shader (`grassWind`). The tufts skip the depth pre-pass, which would draw them without the sway. Short tufts also grow in the arena's green patches.
- **Arena floor:** `arenaPatches(x, z)` gives the gravel, green and track weights that tint the floor and place those tufts.

## Lock-on
On desktop, lock-on is off by default: holding the action key locks on, and Tab keeps it on. On touch devices it's on by default, and always on in portrait. The locked beast glows a soft, breathing gold, and the beast you would lock next glows fainter (`Beast.hl`). The lock is **sticky**: `lockTarget` stays on one
beast until that beast dies or is more than 15 m away. It doesn't jump to whichever beast is nearest this frame. A new
lock goes to the beast with the lowest `distance × (2.2 − facing)` score, which means the nearest beast roughly in
front (the scoring comes from medieval-sim's `acquireLock`). While locked, the mouse doesn't turn the hero; a quick
horizontal flick (`flickX` > 140 px, decaying fast) calls `switchTarget(side)`, which picks the next beast in that
direction. A gold chevron (`#lockmark`) floats over the locked beast.

## Beasts (`class Beast`)
The Thornbeak is a state machine: `wait` → `enter` → `circle` ⇄ `approach` → `peckWind` → `peck` → `peckRec`, plus
`lungeWind` → `lunge` → `lungeRec`, `backoff`, `stagger`, `hop`, `taunt` and `dead`. Its eyes flare during every
wind-up. A beast's level (given in the round table) raises HP, damage (`dmgMul`) and aggression (`aggr`).

- **Rounds** (`ROUNDS` in game.js): a table of who comes, at what level, and how long after the one before. `LAST_ROUND` wins the arena (`arenaWon`, state `won`, the card `#won` or the VR menu `won`); `fightOn` goes on with `endlessRound(n)`. In co-op the fight goes on by itself after a longer breather. Keep to four foes: the ground shadows (`CONTACTS`) and a headset are made for that.
- **foes.js** (`createFoes(g)`): `Fighter extends Beast` runs the goblin, the elf and the skeleton from two tables: `MOVES` (distance, warning, blow, reach, arc, damage, what may follow) and `POSES` (joint turns; `W` = wind-up, `S` = the blow's end). A light move runs through `peckWind`, `peck`, `peckRec`, a heavy one through `lungeWind`, `lunge`, `lungeRec`, and the move's name is in `act`, so parries, warning arrows, co-op and VR need nothing of their own. `K` holds each kind's numbers.
  - What a kind of enemy may set for the rest of the game: `mid` (where blows and shots aim, metres), `tall` (marks and words above it), `hitH` (half its height for arrows), `hitR` (VR hit spheres: body, head, legs, height of the legs), `topples = false` (its heavy blow doesn't knock you down), `bleed()` and `cry()`; on the rig `plant` (a foot always stands on the ground), `onBack`, `crumple` (falls in its own way).
  - **What flies** (`foeShot`): the orb's bolt, a parried bolt on its way back, the elf's knife. Every screen shows them; only where the enemies are run do they hurt. `afar` marks such a blow, so that a parry doesn't stagger someone ten metres away.
  - **Models:** one skinned mesh on named joints each, as the ogre's; weapons are nodes of `models/foe-arms.glb`, held at `grip`. Rebuild with `python3 tools/build_foe.py goblin|elf|skeleton` and `python3 tools/build_foe_arms.py`, then `node tools/build_lods.mjs`.

- **Reading the hero** (after medieval-sim's `fight()`): each swing aimed at a beast that is circling or approaching
  gets one roll against `skill`, made during the wind-up (`reacted` holds the swing id). On a success the beast springs
  aside and back with brief invulnerability, and often pecks straight back as it lands. `skill` starts at 4 % and rises
  7 points per round, up to 45 %.
- **Combo breaker:** after three quick hits it may leap back out of the chain.
- **Packs take turns:** at most two birds press the attack at once (`PACK_ATTACKERS`), only one of them with a charge;
  the rest circle until there is room.
- **Mercy:** after a hit that leaves the hero reeling, no other hit lands until 0.3 s after he is back in control
  (`P.mercyT`), so a pack can't chain him. A raised guard still parries in that time, and can still be broken.
- **Hyper-armour:** a charging beast doesn't flinch from normal blows.
- **From behind:** a cut landing in the beast's back half does 1.35× damage, always staggers it, and gets past both the
  hyper-armour and the combo breaker.

## Day and night (`Daylight`)
The sun follows the player's clock. It rises at 6:00, peaks at about 54° at noon, and sets at 18:00, with a golden hour around sunrise and sunset. `SUN_DIR` drives the sky shader (sun disc, orange horizon, cloud undersides, darkening, stars, the moon opposite the sun) and the single directional light. That light is the sun by day and a dim blue moon by night. The fog, the sky and ground light, the exposure and the torches all follow. `Daylight.update()` runs every 2 s. `?hour=21.5` (or `__game.setHour`) fixes the time.

**Shadows** are real sun or moon shadows from the shadow map. The map is re-rendered every other frame. Nothing is baked.

## Weather (`Weather`)
After medieval-sim's weather. In **Changing** mode (the default), dry spells (100–220 s) and showers (60–130 s) take
turns. `cloud` moves toward 0 or 1 over about 28 s. `rain` follows it once the cloud cover passes half, and `wet`
soaks in quickly and dries over about a minute. Together they drive:

- the sky shader's `overcast` uniform (grey sky, buried sun, a closed cloud lid),
- the fog colour and density, and the sun, fill and sky light,
- the roughness and darkening of the sand, grass, stone and wood,
- 1500 rain streaks looping through a box that follows the camera, slanted by the wind,
- splash particles in the sand around the hero,
- two filtered noise beds for the sound of the rain,
- how often the barrier strikes.

**Dry** and **Rain** in the pause menu force one or the other.

## Light shafts (`Shafts`)
The occlusion pass draws only the characters and large meshes (layer 2), at 1/5 resolution. It switches off entirely once the sky is more than about half overcast.
These are screen-space volumetric light. A quarter-resolution pass draws the sun as a bright disc with every opaque mesh in black in front of it, and is redrawn every other frame. A radial blur from the sun's screen position is then added over the frame. The pass is skipped when the sun is behind the camera, has set, or is hidden by cloud; the pause menu can also turn it off.

## Barrier
`Weather.agitation` (clouds and rain) controls how agitated the dome is. Under a clear sky it is faint and patchy, it moves slowly, and strikes are rare. In a storm it surfaces widely, seethes faster on its own clock, and strikes come every second or two, often in bursts.
The barrier is a dome shader: a veined, breathing membrane that only shows in drifting patches. Lightning arcs are
random walks along the sphere, and each one also rings the dome and lights the clouds. As in medieval-sim, 75 % of the
strikes land where the camera is looking, and the crackle is panned toward the strike.

## Audio
There are **three music themes**. *Day* is the calm D-minor piece. *Night* is emptier and darker: a hushed drone, the choir breathing in and out, falling harp notes and a rare recorder. *Combat* is in the Gothic battle style: driving staccato strings, war drums on and off the beat, horn calls and timpani rolls. Themes change on a bar line and their layers cross-fade; combat cuts in at the next bar. At night, **crickets** chirp around the arena (`Ambience`). They go quiet in rain and while the game is paused.

All sound effects are synthesized (`nz` filtered noise, `tn` tones, `voice` formant synthesis for the hero's cries).
`nz` can pan. The score is MIDI note data played on sampled General MIDI instruments, and its intensity follows the
fight. A hidden tab suspends the AudioContext.

## Co-op (`net.js`)
Up to four players fight the same beasts, browser to browser over WebRTC. [PeerJS](https://peerjs.com) (`vendor/peerjs.min.js`, loaded only when a room is opened or joined) introduces them through its public meeting server; after that the game's data goes directly between them, or through PeerJS's relay where a network allows nothing else. The room's five letters are the host's PeerJS id, and `?join=ABCDE` fills them in.

- **Who decides what:** the host runs the enemies and the rounds. Each player runs his own hero, so moving, striking, parrying and dodging never wait for the network. A guest's blow is felt at once and counted by the host; a beast's blow is judged by the game of whoever it hits, at the moment he sees it land.
- **Playback:** states go out 30 times a second and are played back 50 to 300 ms late, by how steady the connection is (`Timeline`). Events (rounds, blows, sounds) wait for their moment on the same clock.
- **Players:** `P.char` and the turn of every joint in `rig.j`, so a new pose, animation or character needs nothing here. A new character is an entry in `CHARACTERS` whose `build()` returns a fresh rig. The sword, `rig.shield` and whatever is in `rig.netParts` are copied with their place, parent joint and visibility. A player in VR sends his head and what he holds; his knees, legs and arms are worked out from those (`poseVR`, `reach`).
- **Enemies:** make them with `spawnEnemy(type, ...numbers or strings)`, with the class in `ENEMIES`. All plain fields (numbers, strings, booleans, `Vector3`) are copied to the guests, where only `animate` runs, so keep everything `animate` needs in such fields. Fields that `animate` changes itself stay local. Names that start with `_` are never sent.
- **Inside `update()`** of an enemy, `P` is whichever player it is after (`net.asPlayer`), and `hitPlayer` reaches that player. For a blow that can catch several, put the check in `eachPlayer(() => { ... })`.
- **Projectiles and spells:** `const shoot = net.share('arrow', fn)` runs `fn` here and with the same plain arguments on every other screen. `net.remote` is true there, so that only the shooter deals damage.
- **Balance:** each companion gives every beast 55 % more health, and one more may attack at a time. The fallen get up when the round is won; the fight is lost when all are down. Menus don't pause it, and the host's game keeps running in a hidden tab.
- **Testing:** run a meeting server with the npm package `peer` and open `?peer=localhost:9000` in two windows.

## Settings (the Settings sheet, saved in `localStorage` as `arena-settings`)
Music and sound volume, mouse sensitivity, brightness (tone-mapping exposure), weather, and lock-on.

## VR (WebXR / Oculus Quest 2)
`vr` (created inside `unseeded(...)` in `game.js`) manages WebXR sessions using `local-floor` reference space and `renderer.setAnimationLoop(loop)`. Entering VR hides the third-person hero, moves `camera` and `hero.sword` into `vr.rig`, puts all scene objects on layer 0 for stereo rendering (skipping the depth pre-pass and monocular light shafts), and switches HUD/popups/banners/menus to diegetic 3D canvas quads and sprites.

- **Controllers & hand tracking:** the player's arms are `vr-arms.js`: one skinned hand on WebXR's 25 joints plus a forearm with the fighter's sleeve (`tools/vr_arms.py`, from the pictures in `art/vr-arms`). Tracked fingers drive the joints (`Arm.track`); round a controller they take a pose (`POSES`: `fist`, `string`, `open`, `ease`, the last one following trigger and grip), chosen in `updateArms`. `Arm.reach` turns the forearm towards an elbow guessed from the head. The files are fetched only where a headset is found or VR is entered. Left arms are mirrored from the right. The sword's hilt runs exactly along the controller's handle, which is the -Z axis of WebXR's grip space (Meta's Touch models agree within 2.5°; don't add a cant). The shield hangs on the other hand (`updateShieldMount`): its strap along the handle, its front where the back of the hand faces. For tracked bare hands the sword attaches to a smoothed palm-anchored basis computed from `wrist`, `index-finger-metacarpal`, `middle-finger-metacarpal`, and `pinky-finger-metacarpal`.
- **Swept collision & physical parry:** `vr.postPhysics` runs a 4-substep segment-vs-sphere sweep between the previous and current blade poses against each living beast's body, head, and lower torso. Damage scales with peak tip speed, flank hits, and headstrikes, with an anti-wiggle cooldown/reversal check. Holding the blade in front of an incoming peck/lunge parries it actively or passively via `vr.isGuardingToward(e)`, which answers `'shield'`, `'sword'` or `false`.
- **Bow and staff:** `updateHeld` reads both fists in the rig's space (`readFist`: +Z up along what is held, -Y past the knuckles) and hands them to the fighter's own `hero.vr(rig, I)` in `characters.js` (`KIT.archer.vr`, `KIT.wizard.vr`), which places the weapon, watches the string, the flick or the trigger, and sends the shot with `send`. `vrOff` says the weapon is in the other hand, `hint` is the line shown over the off hand at first and in the pause menu. `equip()` hangs whatever the fighter carries in the player's hands and runs again when he is changed in the VR menu; `cast.leaveVR` gives it back. A raised ward makes `isGuardingToward` answer `'ward'`. While the string is drawn, no hand teleports.
- **Panels** (`vr-ui.js`): the pause and fallen menus, beast bar, banners and hit numbers are drawn on canvases in the style of the flat menus (Cinzel and Alegreya Sans, dark leather, worn gold, the iron bars from `barSkins()`); `game.js` only passes the words and values. `UI.menu()` returns its buttons with their places, which `updateMenuRay()` tests the pointer against, so a changed layout needs nothing else. Panels use `uiMat` (no tone mapping, no fog) and are redrawn only when a value changes, and once more when the web fonts arrive.
- **Health and stamina in VR** are part of the sleeve, not a panel: two bands round the off arm's cuff (`UI.sleeve()` draws them as enamel or thread, `Arm.inlay()` in `vr-arms.js` wraps them round each sleeve at the height in `CUFF`), lit by the scene like the sleeve. A faint line of small print over the hand (`UI.note()`) explains bow and staff for the first ten seconds, and shows the frame rate if *Show frame rate* is on. The round is on the banner and in the pause menu.
- **VR performance** (`vr-lite.js`): the target is a Quest 2, 72 pictures a second for each eye. `LITE` is on in the headset's own browser (`?lite=1` / `?lite=0` to force it) and changes shaders, which are built once at load: the sun's shadow is 4 hardware-filtered reads, the sky's reflection a real cube map (`envCube`), torches only glint on metal. The rest works in VR on any machine and is switched by `lightenVR`:
  - `buildWorld` looks from 32 places in the arena, keeps the triangles of the town that showed up anywhere (570,000 → 225,000) and merges them by material. The town's own meshes are hidden meanwhile. **Static things must be in the scene by the end of "Raising the town"**; anything that moves must stay out of `townParts`, or it stands still in VR and its shadow is missing.
  - `SunShadow` (LITE) keeps the town's shadows in a map of their own, drawn again only when the sun has moved, and adds the fighters to a copy of it every other frame.
  - `SkyCubes` paints sky and barrier into cube maps a tile per frame. It patches their shaders by text, and throws if that text has changed.
  - `fighters()` picks a lighter version of every character by distance (`models/lods.*`). **Run `node tools/build_lods.mjs` after any change to a model**; until then the changed one is drawn whole.
  - `VRScale` asks for 72 Hz and shrinks the picture a step at a time when frames come late. *Show frame rate* in the settings shows both over the off hand.
  - `node tools/vr_measure.js` counts draw calls and triangles in an emulated Quest 2 and saves a picture.
- **Testing without a headset:** `vr.simulateEnter()`, then move `vr.slots[i].grip` and `.ctrl`, give a slot an `inputSource` with `gamepad.buttons`, or `fakeJoints` for bare hands. Wait for `vr.armsReady()` before looking at the arms.
- **Locomotion:** roomscale HMD deltas, off-hand thumbstick movement (`vrMove`: `both` | `stick` | `teleport`), snap (30°) or smooth turning (`vrTurn`), and a 24-step parabolic teleport arc with arena/obstacle/beast validation and a brief comfort blink.

## Debug hooks
| Hook | Effect |
|---|---|
| `?auto=1` | Skip the title screen and start fighting at once. |
| `window.__game` | `{ cast, chooseCharacter, P, beasts, hero, camera, scene, THREE, game, settings, Weather, POSE, startRound, resetGame, startAttack, hitPlayer, currentTarget, switchTarget, acquireLock, barrierSpawn, lockTarget, lockOn, press(code), hold(code, on), step(seconds) }` |
| `__game.step(s)` | Run the world for `s` seconds in 1/60 s steps without drawing. Inputs from `press` (one tick) and `hold` apply. |
| `__game.bolt(x, z)`, `__game.Marks` | Ground the barrier at a spot; add marks by hand. |
| `window.__freezeAI = true` | Stop the beasts. |
| `window.__noRender = true` | Skip drawing (keeps software-rendered tests responsive). |
| `window.__dbgCam = { pos, target }` | Fix the camera. |
| `__game.bench(n)` | Average frame cost (simulation + drawing) over n frames, with draw calls and triangles. |

For example, to check the knock-down from the console:

```js
const G = __game, e = G.beasts[0];
e.setState('lunge'); G.hitPlayer(e, 20, true);   // P.state → 'down'
G.step(1); G.press('Space'); G.step(0.6);        // → 'getup' → 'idle'
```
