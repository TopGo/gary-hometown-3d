# From an AI-generated video to a 3D place

I'm making an interactive film game, and all of its footage is AI-generated. Over the past two days Claude Opus 5.6 looked at those AI videos and rebuilt the places in them as 3D scenes: you can move the camera, walk through them, and export them to a game engine. This folder holds the method and the code, with the lightest of the three places, an internet café, as a complete example.

[中文](README.md) (the full version) · How the building collapse was made: [boom/](boom/README.md) (Chinese)

![AI frame on the left, 3D on the right](../docs/images/v2s_side.jpg)

Left: one frame of the AI video. Right: the 3D scene from the same camera. Every screen, poster, drink and notice in the scene is a made-up design.

## Run it

You need Blender 5.2 LTS, Python 3.10+ and ffmpeg. Set up the environment as described in the [main README](../README.en.md), then:

```bash
cd video-to-scene
curl -LO https://github.com/garycaogan/gary-hometown-3d/releases/download/v1.1/cafe-tex.zip && unzip -q cafe-tex.zip

./v2s match examples/cafe_match.json --draw out/match.jpg            # solve the camera from that frame
./v2s overlay cafe s1_cafe                                           # draw the floor-plan wireframe over the frame
./v2s preview --cam s1_cafe --res 640x360 --spp 24 --out out/s1.jpg  # build the café and render one image
```

The last step took about a minute and a half on a 16 GB Mac mini. The first run is slower because Blender compiles its GPU kernels. If you only want the result, download `cafe.blend` or `cafe.glb` from [Releases](https://github.com/garycaogan/gary-hometown-3d/releases).

## The method in eight steps

1. **Solve the camera.** Pick a frame with hard edges. Mark points whose real position or real size you know (a 50 cm monitor, a 44 cm keyboard, a wall corner) and let `match_camera.py` find where the camera stood. Good enough: near objects within 2% of the frame width, far corners within 3%. Our frame: 20 points, median error 0.5%.
2. **Agree on one floor plan.** AI redraws a room every time, so windows and doors move between shots. Decide on one plausible plan first, then check that every shot finds its camera inside it. Seven shots of one apartment took half an hour.
3. **Block it out, then split the work.** Grey boxes first. Then one agent per module, one file each, sharing the same coordinates and props. The café took three agents about 2 hours 20 minutes.
4. **Engine-ready materials from day one.** Only base colour, ORM and normal textures; dirt and wear are painted in; repeated objects share one mesh. Export glTF, load it back, render the same camera and compare. The café has 0.67 M unique triangles, 2.13 M placed, and needs about 540 MB of compressed textures. Lights don't travel in glTF, so they are saved to a separate JSON table. We have not run it inside a game engine yet.
5. **Light and grade separately,** so changing the colour never means rendering again.
6. **Walk through it.** Key points in `walk.json`; hand shake, footsteps and overshooting turns are added on top.
7. **Render in the cloud.** 72 to 105 seconds per 1080p frame on a T4. All three places together cost about 20 US dollars.
8. **Have someone else find the flaws.** An agent that built nothing compares the renders with real photos and lists what a stranger would notice first: cables that end in mid-air, a QR code in a 2010 café, boxes sunk halfway into the shelf. Fix, repeat once or twice.

## What still looks fake

Posters are flat silhouettes up close, the chairs are too uniformly red, the street outside is a flat image, and screens blow out in the late-night light.

Code is MIT, scene files and textures are CC BY 4.0. The modelling code was written by an AI in a hurry: it runs, but it isn't pretty. Tested on macOS only.
