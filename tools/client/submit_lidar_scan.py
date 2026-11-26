#!/usr/bin/env python
"""Send an Object Scanner scan made with the external LiDAR to the GS server (training_mode=external_lidar)
and, with --wait, download the coloured point cloud and the GS model when they are ready.

The scan folder is the one the app writes (GS_<date>_<time>/): images/, transforms.json, lidar_frames/*.txt.
Images go to POST /jobs/{id}/upload, transforms.json and the LiDAR frames to POST /jobs/{id}/scan_files,
then POST /jobs/{id}/upload/complete starts the job. This is the same sequence the app should use.

Server address: --server or env GS_SERVER (http://<EXTERNAL_IP>:8080, see CLAUDE.md).

Examples
  python tools/client/submit_lidar_scan.py data/GS_20261123_140527 --wait --out results/
  python tools/client/submit_lidar_scan.py data/GS_20261123_140527 --cloud-only --wait --out results/
  # scan already copied to the server: no upload
  python tools/client/submit_lidar_scan.py --server-path /data/datasets/GS_20261123_140527_raw --name GS_20261123_140527
Needs: requests.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

IMG_EXT = {".jpg", ".jpeg", ".png"}
DONE = {"completed", "failed", "cancelled", "colmap_failed", "training_failed"}


def post_files(url, paths, field="files", batch=25):
    for i in range(0, len(paths), batch):
        files = [(field, (p.name, open(p, "rb"))) for p in paths[i:i + batch]]
        try:
            r = requests.post(url, files=files, timeout=600)
        finally:
            for _, (_, fh) in files:
                fh.close()
        r.raise_for_status()
        print(f"  {min(i + batch, len(paths))}/{len(paths)}", end="\r")
    print()
    return r.json()


def download(url, dest):
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    print(f"  saved {dest} ({Path(dest).stat().st_size / 1e6:.0f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan", nargs="?", help="local scan folder (images/, transforms.json, lidar_frames/)")
    ap.add_argument("--server", default=os.environ.get("GS_SERVER"), help="http://host:8080 (or env GS_SERVER)")
    ap.add_argument("--server-path", help="scan folder already on the server (no upload)")
    ap.add_argument("--name", help="job name (default: the scan folder's name)")
    ap.add_argument("--cloud-only", action="store_true", help="lidar_config.train_gs = false: stop after the cloud")
    ap.add_argument("--init-points", choices=["seen", "all"], default="seen")
    ap.add_argument("--lidar-config", default="{}", help="extra lidar_config JSON (merged)")
    ap.add_argument("--brush-config", default='{"total_steps": 30000, "max_resolution": 1920}', help="JSON object")
    ap.add_argument("--wait", action="store_true", help="poll until done and download the results")
    ap.add_argument("--out", default=".", help="where --wait saves the results")
    ap.add_argument("--batch", type=int, default=25)
    a = ap.parse_args()
    if not a.server:
        sys.exit("--server or GS_SERVER is required")
    if not a.scan and not a.server_path:
        sys.exit("give a local scan folder or --server-path")
    if a.server_path and (":" in a.server_path or "\\" in a.server_path or not a.server_path.startswith("/")):
        # Git Bash (MSYS) rewrites a leading "/data/..." argument into "C:/Program Files/Git/data/..."
        sys.exit(f"--server-path must be a Linux path on the server, got {a.server_path!r}. "
                 "From Git Bash run with MSYS_NO_PATHCONV=1 (or use PowerShell/cmd).")
    S = a.server.rstrip("/")
    name = a.name or Path(a.scan or a.server_path).name
    lidar_cfg = {"train_gs": not a.cloud_only, "init_points": a.init_points, **json.loads(a.lidar_config)}
    req = {"name": name, "training_mode": "external_lidar", "lidar_config": lidar_cfg,
           "brush_config": json.loads(a.brush_config)}
    if a.server_path:
        req["dataset_path"] = a.server_path
    job = requests.post(f"{S}/jobs", json=req, timeout=60)
    job.raise_for_status()
    job_id = job.json()["job_id"]
    print("job", job_id)

    if not a.server_path:
        scan = Path(a.scan)
        images = sorted(p for p in (scan / "images").iterdir() if p.suffix.lower() in IMG_EXT)
        frames = sorted((scan / "lidar_frames").glob("*.txt"))
        print(f"uploading {len(images)} images")
        post_files(f"{S}/jobs/{job_id}/upload", images, batch=a.batch)
        print(f"uploading transforms.json + {len(frames)} LiDAR frames")
        info = post_files(f"{S}/jobs/{job_id}/scan_files", [scan / "transforms.json"] + frames, batch=a.batch)
        print("  server has", info.get("total_lidar_frames"), "LiDAR frames, transforms:", info.get("has_transforms"))
        r = requests.post(f"{S}/jobs/{job_id}/upload/complete", timeout=60)
        r.raise_for_status()
        print("upload complete:", r.json())

    if not a.wait:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cloud_saved, last = False, ""
    while True:
        j = requests.get(f"{S}/jobs/{job_id}", timeout=60).json()
        line = f"{j['status']} {j['progress']['overall_progress']:.0f}% {j['progress']['message'][:100]}"
        if line != last:
            print(time.strftime("%H:%M"), line)
            last = line
        if not cloud_saved and (j["config"].get("outputs") or {}).get("lidar_pointcloud"):
            download(f"{S}/jobs/{job_id}/pointcloud", out / f"{name}_lidar_pointcloud.ply")
            (out / f"{name}_lidar_report.json").write_text(
                json.dumps(requests.get(f"{S}/jobs/{job_id}/lidar_report", timeout=60).json(), indent=1))
            cloud_saved = True
        if j["status"] in DONE:
            break
        time.sleep(30)
    if j["status"] == "completed" and j.get("model_path"):
        download(f"{S}/jobs/{job_id}/model", out / f"{name}_gs.ply")
    elif j["status"] != "completed":
        sys.exit(f"job ended with {j['status']}: {j['progress'].get('error')}")


if __name__ == "__main__":
    main()
