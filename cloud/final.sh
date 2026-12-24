#!/bin/zsh
# 正片排程：final.sh save | first | fill [名字=final]
#   save   在云端搭好场景存成 scenes/<名字>.blend（贴图都打包在里面）
#   first  先每 6 帧渲一张铺满全程，看有没有穿帮
#   fill   再补齐；掉了的、漏了的也用它
cd ${0:A:h}/..; N=${2:-final}; B=scenes/$N.blend
IN="samples=160 adaptive=0 res_x=1920 res_y=1080"; OUT="samples=96 adaptive=0.01 minspp=64 res_x=1920 res_y=1080"
case $1 in
 save)  ./bl cloudshots --frames 1 --res 640x360 --spp 8 --save $N.blend --out render/${N}_save ;;
 first) python3 cloud/farm.py job $N $B 1-295:6 chunk=6 pri=1 ${=IN}; python3 cloud/farm.py job $N $B 1111-1380:6 chunk=6 pri=1 ${=IN}; python3 cloud/farm.py job $N $B 301-1105:6 chunk=6 pri=1 ${=OUT} ;;
 fill)  python3 cloud/farm.py fill $N $B 1-300 chunk=10 pri=2 ${=IN}; python3 cloud/farm.py fill $N $B 1111-1380 chunk=10 pri=2 ${=IN}; python3 cloud/farm.py fill $N $B 301-1110 chunk=10 pri=2 ${=OUT} ;;
esac
