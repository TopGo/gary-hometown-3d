#!/usr/bin/env python3
"""从 Poly Haven（全部 CC0）下载贴图、模型、全景图到 assets/ph/。已经有的跳过。

  python tools/ph.py need                        搭场景用到的全部（约 700 MB，照 assets/ASSETS.csv）
  python tools/ph.py need 画贴图                  重画独一份贴图时才要的底料
  python tools/ph.py tex 2k rough_wood dirt      单独下几样，新的会自动记进 assets/ASSETS.csv
  python tools/ph.py model 1k old_tyre
  python tools/ph.py hdri 4k kloofendal_38d_partly_cloudy_puresky
"""
import csv
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
LEDGER = ASSETS / "ASSETS.csv"
COLUMNS = ["类别", "名字", "分辨率", "作者", "来源", "许可", "用处"]
MAPS = {"Diffuse": "diff", "nor_gl": "nor", "Rough": "rough", "Displacement": "disp", "AO": "ao",
        "Metal": "metal", "Alpha": "alpha", "Translucent": "trans"}


def get(url):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "hometown-3d-fetch/1.0"})
            return urllib.request.urlopen(request, timeout=180).read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 + 3 * attempt)


def about(kind, name):
    return json.loads(get(f"https://api.polyhaven.com/{kind}/{name}"))


def closest(options, wanted):
    return wanted if wanted in options else sorted(options, key=lambda s: int(s.rstrip("k")))[0]


def links(kind, name, size):
    """(网址, 存到哪) 的列表"""
    files, folder = about("files", name), ASSETS / "ph" / kind
    if kind == "hdri":
        choice = files["hdri"][size]
        ext = "exr" if "exr" in choice else "hdr"
        return [(choice[ext]["url"], folder / f"{name}_{size}.{ext}")]
    if kind == "model":
        gltf = files["gltf"][closest(files["gltf"], size)]["gltf"]
        rest = [(part["url"], folder / name / where) for where, part in gltf.get("include", {}).items()]
        return [(gltf["url"], folder / name / f"{name}.gltf")] + rest
    found = []
    for theirs, ours in MAPS.items():
        if theirs in files:
            choice = files[theirs][closest(files[theirs], size)]
            order = ("png", "jpg") if theirs == "Displacement" else ("jpg", "png")
            ext = next((e for e in order if e in choice), next(iter(choice)))
            found.append((choice[ext]["url"], folder / name / f"{ours}.{ext}"))
    return found


def fetch(job):
    kind, name, size = job
    try:
        size_on_disk = 0
        for url, target in links(kind, name, size):
            if not target.exists() or target.stat().st_size == 0:
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                part.write_bytes(get(url))
                part.replace(target)
            size_on_disk += target.stat().st_size
        return job, f"{size_on_disk / 1e6:.1f} MB"
    except Exception as error:
        return job, f"失败：{error!r}"


def ledger():
    if not LEDGER.exists():
        return []
    with open(LEDGER, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("need", "tex", "model", "hdri"):
        sys.exit(__doc__)
    rows = ledger()
    if sys.argv[1] == "need":
        purpose = sys.argv[2] if len(sys.argv) > 2 else "搭场景"
        jobs = [(r["类别"], r["名字"], r["分辨率"]) for r in rows if r["用处"] == purpose]
    else:
        jobs = [(sys.argv[1], name, sys.argv[2]) for name in sys.argv[3:]]
    failed = 0
    with ThreadPoolExecutor(6) as pool:
        for (kind, name, size), result in pool.map(fetch, jobs):
            print(f"{kind:6s}{name:42s}{result}", flush=True)
            failed += result.startswith("失败")
            if not result.startswith("失败") and name not in {r["名字"] for r in rows}:
                authors = " / ".join(about("info", name).get("authors", {}))
                rows.append(dict(zip(COLUMNS, [kind, name, size, authors, f"https://polyhaven.com/a/{name}", "CC0", "自己加的"])))
    with open(LEDGER, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(jobs) - failed} 样齐了" + (f"，{failed} 样没下来，重跑一遍会接着下" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
