#!/bin/bash
# 一次性开通：打开接口、建存储桶和镜像仓库、给 Vertex 读镜像的权限、建镜像、上传渲染脚本。重复跑没关系，建过的会跳过。
#   cloud/setup.sh          全套
#   cloud/setup.sh code     只重新上传 agent.py、render_task.py（改了脚本以后跑这个，工作机 30 秒内自己换新）
set -euo pipefail
cd "$(dirname "$0")"
eval "$(python3 -c "import config as c; c.check(); print(f'P={c.PROJECT} B={c.BUCKET} H={c.HOME} REPO={c.REPO} IMAGE={c.IMAGE} G=\"{c.GCLOUD}\"')")"

push() { "$G" storage cp -q agent.py render_task.py "gs://$B/code/"; echo "脚本已传到 gs://$B/code/"; }
if [[ "${1:-}" == code ]]; then push; exit; fi

echo "1/5 打开接口（Vertex AI、Cloud Build、Artifact Registry、Storage）"
"$G" services enable aiplatform.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com storage.googleapis.com --project "$P"
echo "2/5 存储桶 gs://${B}（${H}）"
"$G" storage buckets describe "gs://$B" >/dev/null 2>&1 || "$G" storage buckets create "gs://$B" --project "$P" --location "$H" --uniform-bucket-level-access
echo "3/5 镜像仓库 ${REPO}（${H}）"
"$G" artifacts repositories describe "$REPO" --location "$H" --project "$P" >/dev/null 2>&1 || "$G" artifacts repositories create "$REPO" --repository-format docker --location "$H" --project "$P"
# Vertex 用它自己的服务账号拉镜像；新项目第一次要先让 Google 把这个账号建出来
N=$("$G" projects describe "$P" --format 'value(projectNumber)')
"$G" beta services identity create --service aiplatform.googleapis.com --project "$P" >/dev/null 2>&1 || true
for A in "service-$N@gcp-sa-aiplatform-cc.iam.gserviceaccount.com" "service-$N@gcp-sa-aiplatform.iam.gserviceaccount.com"; do
  "$G" artifacts repositories add-iam-policy-binding "$REPO" --location "$H" --project "$P" --member "serviceAccount:$A" --role roles/artifactregistry.reader >/dev/null 2>&1 \
    && echo "    $A 可以读镜像" || echo "    $A 还不存在，先跳过（第一次起机器拉镜像失败的话，等几分钟重跑一遍 setup.sh）"
done
echo "4/5 建镜像（Ubuntu + Blender 5.2.6，第一次约 5 分钟）"
if "$G" artifacts docker images describe "$IMAGE" --project "$P" >/dev/null 2>&1; then echo "    已经有了"; else
  "$G" builds submit image --project "$P" --config image/cloudbuild.yaml --substitutions "_IMAGE=$IMAGE" --quiet
fi
echo "5/5 上传渲染脚本"; push
echo "好了。下一步：python3 cloud/farm.py up t4 $H"
