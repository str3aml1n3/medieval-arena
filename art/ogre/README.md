# The ogre's paint

[tools/build_ogre.py](../../tools/build_ogre.py) puts these pictures on the model; the game itself does not load them. Each was made from a plain picture of the sculpted shape, drawn by [tools/ogre_views.py](../../tools/ogre_views.py), with img2img on the [AI Horde](https://aihorde.net) (models Juggernaut XL and AlbedoBase XL 3.1, 1024 x 1024, 34 steps, cfg 6, `k_euler_a`), so the outlines stay where the shape has them. Denoising strength: 0.44 for the body, 0.5 for the face from the front, 0.42 for the other views of the head, 0.42 to 0.5 for the club. Of two to four tries per view the one closest to its outline was kept.

The names say where from: `t` torso, `l` legs, `a` arm (`L` / `R`, `f` front, `b` back), `h` head; `tql` and `tqr` are three-quarter views. Cameras are in `VIEWS` in ogre_views.py.

**Prompt** (the first words change with the view)

close-up portrait, front view, angry face of an ogre monster, yellow eyes, tusks, wrinkled brow, grey-green leathery warty skin with wrinkles, scars and veins, paler scaly belly, rough worn brown leather strap and bracers, ragged brown fur hide kilt, linen leg wraps, hammered iron spiked shoulder plate, realistic dark fantasy creature, highly detailed texture, pores, film prop, flat even lighting, no shadows, plain grey background

Negative: cartoon, toy, plastic, smooth, blurry, text, watermark, extra limbs, weapon, hair, nipples, face on back

The club: giant crude wooden war club made from a tree trunk, cracked brown bark and wood grain, iron bands and spikes, leather wrapped grip, and the same ending.
