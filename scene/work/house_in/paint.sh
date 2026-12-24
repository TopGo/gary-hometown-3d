#!/bin/zsh
# paint.sh 作业名…   在云端工作机上合成贴图，取回放进 scene/tex/house_in/。合成脚本是同目录的 paint.py，跑的时候临时放成 scene/mod_house_in_paint.py，跑完拿走。
cd ${0:A:h}/../../..; T=scene/tex/house_in; LG=/tmp/hi_paint_$1.log
cp scene/work/house_in/paint.py scene/mod_house_in_paint.py; echo "$@" > $T/_jobs.txt
./bl cloud --mods house_in_paint --cam=0,0,1 --look=0,1,1 --spp 1 --res 64x36 --out /tmp/hi_paint_$1.jpg > $LG 2>&1
.venv/bin/python scene/work/house_in/fetch.py "$@" >> $LG 2>&1; grep -q "rc 1" $LG && echo "!!! 有作业失败" >> $LG; echo "paint done $*" >> $LG
[[ $(pgrep -f "work/house_in/paint.sh" | grep -cv "^$$\$") == 0 ]] && rm -f scene/mod_house_in_paint.py $T/_jobs.txt
