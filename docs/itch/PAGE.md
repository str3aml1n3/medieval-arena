# itch.io page

What to put on the itch.io edit page (itch.io → Dashboard → the game → Edit game). itch.io has no API for page
settings, so these are entered by hand; butler (the `Publish to itch.io` workflow, using `ITCH_IO_KEY` and `ITCH_IO_TARGET_PATH`) only uploads the build.

## Images
- **Cover image:** [cover.jpg](cover.jpg) (1260×1000, the 630×500 ratio itch.io asks for, at 2×). Set it under
  *Edit game → Cover image*; it is what shows in search, browse lists and link previews.
- **Banner:** [banner.png](banner.png) (1280×300). Set it under *Edit theme* (the button on the game page itself
  while logged in) → *Banner*.
- **Screenshots:** the eight files in [screenshots/](screenshots/), uploaded in their numbered order.
- **Background:** [background.jpg](background.jpg) (1920×1080), for *Edit theme → Background → image*.
- **Embed background:** [embed-background.jpg](embed-background.jpg) (1280×720, the game frame's size), the picture behind
  the *Run game* button, if the theme editor offers an image for it; otherwise use the Embed BG colour below.
- **YouTube thumbnail:** [youtube-thumbnail.jpg](youtube-thumbnail.jpg) (1280×720), for the trailer upload.
- **Trailer:** itch.io embeds video only from YouTube or Vimeo. Upload the trailer there and paste its link into
  *Edit game → Gameplay video or trailer*.

## Details
| Field | Value |
|---|---|
| Title | Medieval Arena |
| Project URL | medieval-arena |
| Short description or tagline | One blade, one beast, no retreat. A third-person sword duel against thorn-backed bird-beasts. |
| Classification | Games |
| Kind of project | HTML |
| Release status | In development |
| Pricing | No payments (or "$0 or donate") |
| Genre | Action |
| Tags | 3D, fighting, medieval, swords, third-person, singleplayer, boss-battle, fantasy, atmospheric, procedural-generation |
| AI generation disclosure | Answer to match how the game was made (the code and models were written with AI assistance, and the hero and the Thornbeak were drawn by an AI image model, with their models and textures made from those drawings) |
| Inputs | Keyboard, Mouse, Touchscreen |
| Accessibility | Configurable controls: yes (Classic / Gothic schemes). Adjustable brightness / volume: yes |
| Community | Comments |
| Visibility | Public (start on Draft, check the embed, then switch) |

## Theme (Edit theme, on the game page)
Match the game's dark-and-gold look instead of itch.io's default light grey:
| Setting | Value |
|---|---|
| Banner | banner.png, centered |
| Background colour | `#140d0d` |
| Background image | background.jpg: *Repeat* off, *Position* top center (it fades into `#140d0d` at the bottom) |
| Background 2 (panels) | `#1f1515` |
| Text | `#e6d8bd` |
| Link | `#d7ab5a` |
| Button | `#b8862f` |
| Embed background (BG color of the game frame) | `#140d0d`, so the frame matches the game's own loading screen |
| Font | any serif from the font list (Cinzel, the game's font, is not offered) |

## Embed options (on the html5 upload)
- Tick **This file will be played in the browser**
- Embed options: **Manually set size**, 1280 × 720
- Tick **Mobile friendly** (orientation: Default), **Automatically start on page load** off
- Tick **Fullscreen button** and **Click to launch in fullscreen** off
- Frame options: leave **SharedArrayBuffer support** off (the game doesn't need it)

## Description
> Paste below; itch.io's editor accepts this as plain text with line breaks.

**Medieval Arena** is a third-person sword duel in a stockade of logs and stone, under a living force barrier that crackles with lightning.

A Thornbeak, a thorn-backed flightless bird-beast, has been driven into the arena. Draw your sword and learn its rhythm: strike, wait for the glint, strike again. Mash, and the chain breaks.

**Features**
- Rhythm combos of up to six strikes: chops, cross-cuts, a spinning turn-around strike, a weaving double cut and a heavy overhead
- Parries that stagger, step-backs with i-frames, lock-on, and deeper cuts from behind
- Beasts that read your wind-up, circle, peck, screech and charge
- Twelve rounds of mixed foes: three kinds of Thornbeak, goblin packs, shield-bearing skeletons, a cave elf who steps out of the shadows, floating orbs whose bolts you can parry back, and a club ogre. Win them all, then fight on without end
- Time of day follows your clock: dawn, burning evenings, moonlit nights by torchlight
- Changing weather: showers soak the sand, stone and timber, and the barrier strikes more often
- An original dark orchestral score in D minor, with a driving combat theme
- Plays on desktop and on phones, upright or sideways

**Controls (desktop, Classic)**
- WASD: move and turn · Q / E: strafe · Shift: run · Ctrl: draw sword
- Left click: strike (click again on the glint to chain) · hold A / D while striking: side cut
- Hold right click: parry · Space: jump, or step back when locked on · Tab: lock-on · Esc: menu
- Prefer Gothic-style action-key controls? Esc → Controls → Gothic

**Credits**
Music samples: FluidR3_GM SoundFont (CC-BY 3.0) via midi-js-soundfonts. Built with three.js.
