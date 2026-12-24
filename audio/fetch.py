#!/usr/bin/env python3
"""按 sources.csv 把原始录音下载到 audio/raw/，转成 wav。已经有的跳过。

  python audio/fetch.py            全部 34 段（约 200 MB）
  python audio/fetch.py --cc0      只要写明 CC0 的 26 段

另外 8 段来自 archive.org 上的 radio aporee 声音地图，页面标的是「公有领域标记」。那是上传者自己贴的
标签，不是授权书，所以仓库里不放这几段音频，只给链接。拿去公开发布之前请自己再确认一遍。
"""
import argparse
import csv
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
AGENT = {"User-Agent": "hometown-3d-fetch/1.0"}


def fetch(row):
    name, link = row["名字"], row["下载"]
    target = RAW / f"{name}.wav"
    if target.exists() and target.stat().st_size > 0:
        return name, "已有"
    download = RAW / f".{name}{Path(link).suffix}"
    try:
        with urllib.request.urlopen(urllib.request.Request(link, headers=AGENT), timeout=300) as answer:
            with open(download, "wb") as f:
                shutil.copyfileobj(answer, f)
        ready = RAW / f".{name}.ready.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(download), "-ar", "48000", "-c:a", "pcm_s24le", str(ready)], check=True)
        ready.replace(target)
        return name, f"{target.stat().st_size / 1e6:.1f} MB"
    except Exception as error:
        return name, f"失败：{error}"
    finally:
        download.unlink(missing_ok=True)


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--cc0", action="store_true", help="只下写明 CC0 的")
    chosen = options.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("找不到 ffmpeg，先装上（macOS：brew install ffmpeg；Ubuntu：apt install ffmpeg）")
    RAW.mkdir(exist_ok=True)
    with open(HERE / "sources.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["可再分发"] == "是" or not chosen.cc0]
    failed = 0
    with ThreadPoolExecutor(4) as pool:
        for name, result in pool.map(fetch, rows):
            print(f"{name:14s} {result}", flush=True)
            failed += result.startswith("失败")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
