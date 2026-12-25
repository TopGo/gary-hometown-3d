# 致谢

创作灵感来自 [Rez](https://x.com/RezAIT00) 的 [backyard-pov](https://github.com/RezAIT00/agent-demos/tree/main/prompts/backyard-pov)，推荐去看原片。

- [Blender](https://www.blender.org/) 5.2 LTS 和它的 Cycles 渲染器。`audio/toolbox.py` 里的阵风曲线按 Cycles 的噪声和哈希算法（Apache-2.0）重写成了 numpy。
- [Poly Haven](https://polyhaven.com/)：扫描贴图、小模型和天空，全部 CC0，每一样的作者在 `assets/ASSETS.csv`。
- [克利夫兰美术馆](https://www.clevelandart.org/open-access)开放获取：杨伯润《秋山图》（1999.14）、王翚仿王蒙山水（1953.629）。
- 34 段录音的作者，名单在 `audio/sources.csv`：Freesound（经 [FSD50K](https://zenodo.org/records/4060432) 数据集）、[iNaturalist](https://www.inaturalist.org/) 的观察者，以及 [radio aporee](https://aporee.org/maps/) 声音地图的录音人，尤其是吴燦政（Wu, Tsan-Cheng）在台湾乡下录的清晨。
- 当尺子用的 52 张照片的拍摄者，名单在 `review/photo_sources.csv`。照片没有收进仓库。

## video-to-scene

- [Blender](https://www.blender.org/) 5.2 LTS。
- [Poly Haven](https://polyhaven.com/)，CC0：asphalt_04、bamboo_veneer、oak_veneer_01、plastered_wall_04。作者在 `video-to-scene/assets/ASSETS.csv`。其余模型和贴图都是自己建、自己画的；屏幕、海报、告示、饮料、零食、泡面全是虚构的牌子。
- `examples/cafe_ai.jpg` 是 AI 生成的画面，里面没有真人。
- 楼塌的声音：21 段录音，全部 CC0，来自 Freesound（经 [FSD50K](https://zenodo.org/records/4060432) 数据集），作者和出处在 `video-to-scene/boom/sources.csv`。仓库里不含音频，用脚本下。
- [NVIDIA Warp](https://github.com/NVIDIA/warp)（Apache-2.0）跑烟火，[PyBullet](https://pybullet.org/)（zlib）跑刚体。两样都要自己装，仓库里没有它们的代码。
- 塌楼的快慢对照过维基共享资源上的 [Sprengung Altes Theater Heilbronn 1970](https://commons.wikimedia.org/wiki/File:Sprengung_Altes_Theater_Heilbronn_1970.webm)，只看，没有收进仓库。
