# The hands and sleeves seen in VR

Pictures from [AI Horde](https://aihorde.net) (Juggernaut XL, AlbedoBase XL and AlbedoBase XL 3.1). [tools/vr_arms.py](../../tools/vr_arms.py) builds `models/vr-arms.glb` and `textures/vr-*.jpg` from them; the game itself does not load this folder.

1. `generic-hand.glb` is the right hand of the [WebXR Input Profiles](https://github.com/immersive-web/webxr-input-profiles) (MIT, Copyright (c) 2019 Amazon), on the 25 joints a headset tracks.
2. `hand-*.jpg`: image to image (strength 0.5) over its outline from the back, the palm, the thumb's side and the little finger's side, so every point of the skin finds itself in a picture.
3. `sword-back.jpg`, `archer-back.jpg`, `wizard-back.jpg`: one picture per fighter at strength 0.64 over blocks of flat colour, which leaves the design to the image generator. What they wear follows `art/hero`, `art/archer` and `art/wizard`.
4. The other three sides of each sleeve: the first picture, turned over and narrowed, redrawn at 0.45. That keeps straps, seams and cuffs in the same place all the way round.
5. The sleeves' shape is measured from the pictures: width from the back and the palm, depth from the two sides, folds and dents from light and dark.

A new sleeve: four pictures of 1344 x 768 with the fingers to the right, a line in `SLEEVES` in the tool and one in `SLEEVE` in `vr-arms.js`.
