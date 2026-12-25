# Old Home, Jiangnan

A 46-second single take: someone back in the village for the holidays gets up from the table, walks out into the yard, looks up at the persimmon tree, and walks back into the kitchen. It looks like casual phone footage. Every frame is a 3D scene rendered in Blender. Claude Opus 5.6 wrote all the code for the scene, the camera and the sound; no image or video generation model was used.

[**Watch it on X**](https://x.com/GaryAIytb/status/2135698097284194445) · [中文](README.md)

![Preview](docs/images/preview.webp)

**New in this repository:** [video-to-scene/](video-to-scene/README.en.md) takes the opposite route. It starts from an AI-generated video, solves the camera, and rebuilds the place as a 3D scene you can walk through and export to a game engine. It comes with a complete internet café and a simulated building collapse.

![AI frame on the left, 3D scene on the right](docs/images/v2s_side.jpg)

The rest of this page is about Old Home. This repository has the whole project: scene code, camera path, lighting, the phone-look post-processing, sound, and the scripts plus a step-by-step guide for rendering on several cloud GPUs. The code comments and most documents are in Chinese.

## What we worked on

- **The place.** An old farmhouse, kitchen, courtyard and persimmon tree in rural Zhejiang, more than 5,000 objects, built in Python. All the Chinese furniture and household things are our own models.
- **Light measured against about fifty real photos.** Real shadows were nearly two stops lighter than ours, and slightly blue where ours were yellow. Fixing that made the biggest difference of all five versions.
- **A phone, not an eye.** The exposure lags when you walk outside, then settles; there is sensor noise, smeary noise reduction, sharpening halos and compression, checked against real iPhone and Pixel footage.
- **Rendering on nine cloud GPUs.** 1,380 frames in about three hours on preemptible T4s, which pick up where a reclaimed machine left off. GPU time came to about $34 including test renders; cross-region traffic is billed separately.
- **Blind tests.** We mixed 12 evenly spaced frames with real phone photos and asked AI judges that had not worked on the film. They spotted all 12. What gave it away, and what is still wrong, is in [docs/我们做的调整.md](docs/我们做的调整.md) (Chinese). We have not tested it on people.

## Run it

You need Blender 5.2 LTS, Python 3.10+ and about 3 GB of disk space. It has run on macOS and Linux; Windows is untested.

```bash
git clone https://github.com/garycaogan/gary-hometown-3d.git && cd gary-hometown-3d
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python tools/ph.py need          # Poly Haven assets, CC0, about 480 MB
curl -LO https://github.com/garycaogan/gary-hometown-3d/releases/download/v1.0/scene-tex.zip && unzip -q scene-tex.zip

# one small picture of the table first
./bl preview --mods house_in,hall --cam 0,4.52,1.22 --look -0.03,3.65,0.98 --res 480x270 --spp 16 --out out/table.jpg
# then frames from the film, with the whole scene
./bl shots --frames 60,720,960 --res 960x540 --spp 64 --out out/shots
```

Set `BLENDER=/path/to/blender` if it is not found. Building the whole scene is tight on 16 GB of RAM; 1080p frames need close to 10 GB of VRAM. For the full film, follow [docs/云渲染.md](docs/云渲染.md) (Chinese, but the commands read on their own).

To just look around, download `laojia.blend` (916 MB, textures packed) from [Releases](https://github.com/garycaogan/gary-hometown-3d/releases), open it and press numpad 0.

## Licence and thanks

Code is MIT. The scene file, textures and documents are CC BY 4.0; see [LICENSE-场景和文档.md](LICENSE-场景和文档.md). Eight of the 34 sound recordings carry only an uploader's public-domain label, so the repository links to them instead of including any audio.

Inspired by [backyard-pov](https://github.com/RezAIT00/agent-demos/tree/main/prompts/backyard-pov) by [Rez](https://x.com/RezAIT00). Thanks to Blender, Poly Haven, the Cleveland Museum of Art and the people who recorded the sounds; names are in [CREDITS.md](CREDITS.md).

Made by [Gary 曹淦](https://github.com/garycaogan), [@GaryAIytb](https://x.com/GaryAIytb) on X.
