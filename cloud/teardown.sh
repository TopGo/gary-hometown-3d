#!/bin/bash
# 收尾：取消所有机器，删存储桶和镜像仓库，再查一遍有没有剩下的。
# 桶里的东西删了找不回来，先用 farm.py pull 把渲好的帧取回本机。
#   cloud/teardown.sh         先列出要删什么，问一声再删
#   cloud/teardown.sh --yes   不问，直接删
#   cloud/teardown.sh --check 只查剩了什么，不删
set -uo pipefail
cd "$(dirname "$0")"
eval "$(python3 -c "import config as c; c.check(); print(f'P={c.PROJECT} B={c.BUCKET} H={c.HOME} REPO={c.REPO} G=\"{c.GCLOUD}\"')")"

left() {
  echo "--- 还在跑或在排队的机器（空的才对）"; python3 farm.py ls
  echo "--- 存储桶 gs://$B"; "$G" storage buckets describe "gs://$B" --format 'value(name)' 2>/dev/null || echo "没有了"
  echo "--- 镜像仓库 $REPO"; "$G" artifacts repositories describe "$REPO" --location "$H" --project "$P" --format 'value(name)' 2>/dev/null || echo "没有了"
}
left
[[ "${1:-}" == --check ]] && exit
if [[ "${1:-}" != --yes ]]; then read -r -p "上面这些全部删掉？输入 yes 继续：" A; [[ "$A" == yes ]] || exit 1; fi
python3 farm.py down all
"$G" storage rm -r -q "gs://$B" >/dev/null 2>&1 && echo "桶已删"
"$G" artifacts repositories delete "$REPO" --location "$H" --project "$P" --quiet >/dev/null 2>&1 && echo "镜像仓库已删"
sleep 20; echo; echo "=== 再查一遍"; left
echo "Cloud Build 还会留一个 ${P}_cloudbuild 桶，里面是几 KB 的构建包，不想留就手动删。打开过的接口不用不花钱。"
