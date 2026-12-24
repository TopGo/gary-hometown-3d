"""云渲染的配置。写在 cloud/config.env 里（照 config.env.example 抄一份），同名的环境变量优先。"""
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = str(HERE.parent)


def _load():
    values = {}
    file = HERE / "config.env"
    if file.exists():
        for line in file.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    values.update({k: v for k, v in os.environ.items() if k.startswith("HOMETOWN_")})
    return values


_v = _load()
PROJECT = _v.get("HOMETOWN_PROJECT", "")
BUCKET = _v.get("HOMETOWN_BUCKET", "")
HOME = _v.get("HOMETOWN_REGION", "us-central1")                         # 存储桶和镜像仓库在哪个区
REGIONS = _v.get("HOMETOWN_GPU_REGIONS", "us-central1,us-east1,us-west1").replace(" ", "").split(",")      # 到哪些区起机器
REPO = _v.get("HOMETOWN_REPO", "hometown-render")
IMAGE = f"{HOME}-docker.pkg.dev/{PROJECT}/{REPO}/cycles:5.2.6"
GCLOUD = _v.get("HOMETOWN_GCLOUD") or shutil.which("gcloud") or "gcloud"
TAG = "hometown"                                                       # 起的作业都用这个开头，看守和清理只认它


def check():
    if not PROJECT or not BUCKET:
        raise SystemExit("还没有配置：把 cloud/config.env.example 抄成 cloud/config.env，填上项目编号和存储桶名字")
