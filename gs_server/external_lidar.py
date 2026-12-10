"""
external_lidar mode: Object Scanner captures made with the external LiDAR accessory ->
a coloured LiDAR point cloud and, optionally, a Gaussian Splatting model.

Input (a scan folder on the server's disk via `dataset_path`, or uploaded: images via /upload,
transforms.json + lidar_frames/*.txt via /jobs/{id}/scan_files):

  images/frame_*.jpg     camera frames. The pixels are stored landscape and carry EXIF orientation 6;
                         poses and intrinsics refer to the STORED pixels, so EXIF is ignored everywhere.
  transforms.json        ARKit poses: camera-to-world, NeRF axes (x right, y up, z back), metres,
                         gravity +Y, unix_timestamp_us per frame. The app writes the matrices
                         column-major (ARKit simd layout); both layouts are detected.
  lidar_frames/<idx>_<unix_us>.txt
                         raw frames, one point per line: "i = .., j = .., tof = .., theta = .., phi = ..".
                         theta is the ELEVATION above the sensor's x-y plane (not the colatitude):
                         x = tof*cos(theta)*cos(phi), y = tof*cos(theta)*sin(phi), z = tof*sin(theta).
                         The sensor looks along +z with a ~72 deg cone. Points are in scan order.

Pipeline (run()):
  1. COLMAP SfM on EXIF-free copies of the frames, starting from the ARKit intrinsics.
  2. Final poses: COLMAP's (photo-accurate) brought into the ARKit frame by a similarity fit on the
     camera centres; frames COLMAP did not register keep their ARKit pose corrected by the
     COLMAP-ARKit offset interpolated in time. Too few registered frames -> ARKit poses only.
  3. LiDAR -> camera calibration with the camera trajectory: every point is placed with the camera
     pose at its own capture time (deskew; the sweep ends at the file timestamp), world point =
     pose(t) @ X @ p. X's rotation comes from a global search (a sharp map occupies the fewest
     voxels), then X, the lever arm and the clock offset are refined point-to-plane against the
     other frames' points, for a small grid of sweep durations / clock offsets.
  4. Full cloud: all points placed, statistical outliers removed.
  5. Colour: frames undistorted with COLMAP's lens model; every point takes the depth-tested,
     1/distance^2-weighted mean colour of the frames that see it.
  6. Outputs: output/lidar_pointcloud.ply (all points, grey where no frame saw them) and
     output/lidar_report.json. With lidar_config.train_gs the job continues: a training dataset
     (undistorted frames, transforms.json, LiDAR + COLMAP points, overexposure masks) is written to
     inputs/lidar_dataset and Brush trains on it like hybrid_known_poses.

Numbers from the first two scans (GS_20261123_140527, GS_20260805_105828): cloud sharpness 0.7 /
1.55 cm (median point-to-surface distance between frames), COLMAP vs ARKit 4.4 / 2.7 cm.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from .config import get_config
from .known_pose_triangulation import (
    _compute_density_clamped_log_scales, _generate_overexposure_masks, _parse_points3d_txt,
    _write_ply_xyzrgb,
)
from .models import ColmapProgress, ColmapStage, JobStatus

if TYPE_CHECKING:
    from .job_manager import Job, JobManager

logger = logging.getLogger(__name__)

FLIP = np.diag([1.0, -1.0, -1.0])  # OpenCV camera axes <-> NeRF/ARKit camera axes (self-inverse)

DEFAULTS = {
    "train_gs": True,             # False: stop after the coloured cloud
    "init_points": "seen",        # GS init: "seen" (LiDAR points a frame saw) or "all" (others take neighbour colours)
    "min_range_m": 0.3,
    "max_range_m": None,
    "rotation_samples": 30000,
    "sweep_s_candidates": [0.3, 0.46, 0.6],
    "offset_s_candidates": [-0.2, -0.1, 0.0, 0.1, 0.2],
    "sift_max_features": 8192,
    "min_registered_fraction": 0.3,
    "sor_k": 16,
    "sor_std_ratio": 2.5,
    "colmap_min_track_length": 3,
    # GS start cloud cap: Brush keeps each splat attribute in one GPU buffer and the SH coefficients
    # (45 floats a splat) hit wgpu's ~2 GB buffer limit at ~11.9 M splats (BufferTooBig on a 578-frame
    # scan with init_points "all"); a few million well-spread points train as well and much faster.
    "max_init_points": 3_000_000,
    # calibration uses at most this many LiDAR frames, evenly spaced (all frames are still placed);
    # 580 frames took 42 min on the VM
    "calib_max_frames": 80,
    # a COLMAP model is used only if it agrees with ARKit (median after the similarity fit)
    "colmap_max_rotation_deg": 5.0,
    "colmap_max_centre_m": 0.25,
    "colmap_max_focal_ratio_error": 0.15,   # |fx_colmap/fx_arkit - 1| and |fy/fx - 1| above this -> reject
}


def lidar_options(job_config: dict) -> dict:
    opts = dict(DEFAULTS)
    opts.update({k: v for k, v in (job_config.get("lidar") or {}).items() if v is not None or k == "max_range_m"})
    return opts


# ── Scan input ───────────────────────────────────────────────────────────────

_POINT_RE = re.compile(r"tof\s*=\s*([-+\d.eE]+)\s*,\s*theta\s*=\s*([-+\d.eE]+)\s*,\s*phi\s*=\s*([-+\d.eE]+)")


def parse_lidar_frame(path: Path) -> np.ndarray:
    """(N, 3) float64 points in the sensor frame, in file (= scan/time) order."""
    vals = np.array(_POINT_RE.findall(Path(path).read_text(errors="ignore")), dtype=np.float64)
    if vals.size == 0:
        return np.zeros((0, 3))
    tof, th, ph = vals[:, 0], vals[:, 1], vals[:, 2]
    return np.stack([tof * np.cos(th) * np.cos(ph), tof * np.cos(th) * np.sin(ph), tof * np.sin(th)], axis=1)


def _matrix_layout(mats: list) -> str:
    """'row' (translation in the last column) or 'column' (ARKit simd dump: translation in the last row)."""
    col = row = 0
    for m in mats:
        m = np.asarray(m, dtype=np.float64)
        if np.allclose(m[3, :3], 0) and np.abs(m[:3, 3]).sum() > 1e-9:
            row += 1
        elif np.allclose(m[:3, 3], 0) and np.abs(m[3, :3]).sum() > 1e-9:
            col += 1
    return "column" if col > row else "row"


def load_scan(scan_dir: Path, images_dir: Path) -> dict:
    t = json.loads((scan_dir / "transforms.json").read_text(encoding="utf-8"))
    frames = t.get("frames") or []
    if not frames:
        raise ValueError("transforms.json has no frames")
    layout = _matrix_layout([f["transform_matrix"] for f in frames])
    names, ts, mats = [], [], []
    missing_ts = 0
    for f in frames:
        name = Path(f["file_path"]).name
        if not (images_dir / name).exists():
            continue
        if "unix_timestamp_us" not in f:
            missing_ts += 1
            continue
        m = np.asarray(f["transform_matrix"], dtype=np.float64)
        names.append(name)
        ts.append(int(f["unix_timestamp_us"]))
        mats.append(m.T if layout == "column" else m)
    if missing_ts:
        raise ValueError(f"{missing_ts} frames in transforms.json have no unix_timestamp_us (needed to sync the LiDAR)")
    if len(names) < 10:
        raise ValueError(f"only {len(names)} frames of transforms.json have an image in {images_dir}")
    order = np.argsort(ts)
    f0 = frames[0]
    intr = {k: float(t.get(k, f0.get(k))) for k in ("fl_x", "fl_y", "cx", "cy", "w", "h")}

    lidar_dir = scan_dir / "lidar_frames"
    lidar = []
    for p in sorted(lidar_dir.glob("*.txt")) if lidar_dir.is_dir() else []:
        parts = p.stem.split("_")
        if len(parts) >= 2 and parts[-1].isdigit():
            lidar.append((int(parts[-1]), p))
    lidar.sort()
    if not lidar:
        raise ValueError(f"no LiDAR frames (<idx>_<unix_us>.txt) in {lidar_dir}")
    t0 = int(ts[order[0]])
    return {
        "names": [names[i] for i in order],
        "t": (np.array(ts, dtype=np.int64)[order] - t0) / 1e6,
        "M": np.array(mats)[order],
        "intr": intr,
        "layout": layout,
        "lidar_t": (np.array([x[0] for x in lidar], dtype=np.int64) - t0) / 1e6,
        "lidar_paths": [x[1] for x in lidar],
    }


def write_exif_free_copies(names: list, src_dir: Path, dst_dir: Path):
    """COLMAP must see the stored (landscape) pixels; copies without EXIF make that independent of the
    COLMAP build's EXIF handling."""
    import cv2
    dst_dir.mkdir(parents=True, exist_ok=True)
    for n in names:
        im = cv2.imread(str(src_dir / n), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            raise ValueError(f"cannot read image {n}")
        cv2.imwrite(str(dst_dir / n), im, [cv2.IMWRITE_JPEG_QUALITY, 95])


# ── COLMAP text model ────────────────────────────────────────────────────────

def read_colmap_txt(txt_dir: Path):
    cams = {}
    for line in (txt_dir / "cameras.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            p = line.split()
            cams[int(p[0])] = (p[1], int(p[2]), int(p[3]), np.array([float(x) for x in p[4:]]))
    images = {}
    lines = [l for l in (txt_dir / "images.txt").read_text().splitlines() if not l.startswith("#")]
    for i in range(0, len(lines) - 1, 2):
        p = lines[i].split()
        if len(p) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, p[1:8])
        Rcw = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        c2w = np.eye(4)
        c2w[:3, :3] = Rcw.T
        c2w[:3, 3] = -Rcw.T @ np.array([tx, ty, tz])
        images[p[9]] = (c2w, int(p[8]))
    return cams, images


# ── Poses ────────────────────────────────────────────────────────────────────

def umeyama(src: np.ndarray, dst: np.ndarray):
    """dst ~ s * R @ src + t"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(d0.T @ s0 / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / s0.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def fuse_poses(scan: dict, colmap_c2w: dict, min_fraction: float, max_rot_deg: float = 5.0,
               max_centre_m: float = 0.25):
    """Returns (poses (N,4,4) NeRF axes in the ARKit world, source per frame, sim3 or None, stats)."""
    names, M, t = scan["names"], scan["M"], scan["t"]
    common = [n for n in names if n in colmap_c2w]
    stats = {"frames": len(names), "colmap_registered": len(common)}
    if len(common) < max(10, min_fraction * len(names)):
        stats["pose_source"] = "arkit (COLMAP registered too few frames)"
        return M.copy(), ["arkit"] * len(names), None, stats
    A = np.array([M[names.index(n)][:3, 3] for n in common])
    C = np.array([colmap_c2w[n][:3, 3] for n in common])
    s, R, tr = umeyama(C, A)
    for _ in range(3):  # trim the worst 20 % (ARKit drift) and refit
        res = np.linalg.norm(s * C @ R.T + tr - A, axis=1)
        keep = res <= np.percentile(res, 80)
        s, R, tr = umeyama(C[keep], A[keep])
    res = np.linalg.norm(s * C @ R.T + tr - A, axis=1)
    known = {}
    rot_err = []
    for n in common:
        c2w = colmap_c2w[n]
        m = np.eye(4)
        m[:3, :3] = R @ c2w[:3, :3] @ FLIP
        m[:3, 3] = s * R @ c2w[:3, 3] + tr
        known[n] = m
        rot_err.append(np.degrees((Rotation.from_matrix(m[:3, :3]) *
                                   Rotation.from_matrix(M[names.index(n)][:3, :3]).inv()).magnitude()))
    agree = {"centre_cm_median": float(np.median(res) * 100), "rotation_deg_median": float(np.median(rot_err))}
    # centre tolerance grows with the scene (ARKit drifts over long walks); the rotation test is the sharp one
    centre_tol = max(max_centre_m, 0.02 * float(np.ptp(A, axis=0).max()))
    if np.median(rot_err) > max_rot_deg or np.median(res) > centre_tol:
        # e.g. GS_20261203_140024: half the frames registered into a mirrored model, 163 deg off ARKit
        stats.update({"pose_source": "arkit (COLMAP model disagrees with ARKit)", "colmap_vs_arkit_rejected": agree})
        return M.copy(), ["arkit"] * len(names), None, stats
    idx_known = np.array([i for i, n in enumerate(names) if n in known])
    corr = {i: known[names[i]] @ np.linalg.inv(M[i]) for i in idx_known}
    out, src = [], []
    for i, n in enumerate(names):
        if n in known:
            out.append(known[n]); src.append("colmap"); continue
        before, after = idx_known[idx_known < i], idx_known[idx_known > i]
        if len(before) and len(after):
            a, b = before[-1], after[0]
            w = (t[i] - t[a]) / (t[b] - t[a])
            rc = Slerp([0, 1], Rotation.concatenate([Rotation.from_matrix(corr[a][:3, :3]),
                                                     Rotation.from_matrix(corr[b][:3, :3])]))([w])[0].as_matrix()
            C_ = np.eye(4); C_[:3, :3] = rc; C_[:3, 3] = (1 - w) * corr[a][:3, 3] + w * corr[b][:3, 3]
        else:
            C_ = corr[before[-1] if len(before) else after[0]]
        out.append(C_ @ M[i]); src.append("arkit+correction")
    stats.update({
        "pose_source": "colmap in the ARKit frame",
        "colmap_to_arkit_scale": float(s),
        "colmap_vs_arkit_centre_cm": {"median": float(np.median(res) * 100), "p90": float(np.percentile(res, 90) * 100),
                                      "max": float(res.max() * 100)},
        "colmap_vs_arkit_rotation_deg": {"median": float(np.median(rot_err)), "max": float(np.max(rot_err))},
        "frames_filled_from_arkit": int(len(names) - len(common)),
    })
    return np.array(out), src, (s, R, tr), stats


class Traj:
    """Camera-to-world pose at any time (SLERP rotation, linear position), clamped to the capture."""

    def __init__(self, t: np.ndarray, M: np.ndarray):
        self.t, self.M = t, M
        self.slerp = Slerp(t, Rotation.from_matrix(M[:, :3, :3]))

    def __call__(self, tq: np.ndarray):
        tq = np.clip(tq, self.t[0], self.t[-1])
        return self.slerp(tq).as_matrix(), np.stack([np.interp(tq, self.t, self.M[:, k, 3]) for k in range(3)], -1)


# ── LiDAR calibration ────────────────────────────────────────────────────────

def place(frames, lts, traj, RX, tX, delta, dur):
    """frames: list of (points (n,3), u (n,) relative time in the sweep 0..1). Returns world points per frame."""
    out = []
    for k, (p, u) in enumerate(frames):
        Rc, pc = traj(lts[k] + delta + dur * (u - 1.0))
        out.append(np.einsum("nij,nj->ni", Rc, p @ RX.T + tX) + pc)
    return out


def _normals(points, k=12):
    tree = cKDTree(points)
    _, nn = tree.query(points, k=k, workers=-1)
    nb = points[nn] - points[nn].mean(1, keepdims=True)
    w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
    return tree, v[:, :, 0], (w[:, 1] - w[:, 0]) / (w[:, 2] + 1e-12)


def _cross_frame_pairs(W):
    fid = np.concatenate([np.full(len(w), k) for k, w in enumerate(W)])
    allp = np.concatenate(W)
    tree, nrm, plan = _normals(allp)
    dd, nn = tree.query(allp, k=8, workers=-1)
    other = fid[nn] != fid[:, None]
    first = np.argmax(other, axis=1)
    rows = np.arange(len(allp))
    return allp, nrm, plan, other[rows, first], nn[rows, first], dd[rows, first]


def sharpness(frames, lts, traj, RX, tX, delta, dur):
    """Median / p90 distance (cm) from a point to the local surface of the OTHER frames' points."""
    allp, nrm, plan, has, j, dist = _cross_frame_pairs(place(frames, lts, traj, RX, tX, delta, dur))
    d = np.abs(np.einsum("ni,ni->n", allp - allp[j], nrm[j]))
    m = has & (plan[j] > 0.3) & (dist < 0.3)
    if m.sum() < 100:
        return float("inf"), float("inf")
    return float(np.median(d[m]) * 100), float(np.percentile(d[m], 90) * 100)


def search_rotation(frames, lts, traj, dur, delta, n_rot, voxel=0.10, center=None, spread_deg=None):
    """LiDAR->camera rotation: the candidate whose aggregated map occupies the fewest voxels. Global
    (uniform over SO(3)) or, with center/spread_deg, local (uniform in a ball around center)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    P, Rc, pc = [], [], []
    for k in range(0, len(frames), 2):
        p, u = frames[k]
        r, c = traj(lts[k] + delta + dur * (u - 1.0))
        P.append(p); Rc.append(r); pc.append(c)
    P = torch.tensor(np.concatenate(P), dtype=torch.float32, device=dev)
    Rc = torch.tensor(np.concatenate(Rc), dtype=torch.float32, device=dev)
    pc = torch.tensor(np.concatenate(pc), dtype=torch.float32, device=dev)
    rng = np.random.default_rng(1)
    if center is None:
        q = rng.normal(size=(n_rot, 4))
        cand = Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    else:
        d = rng.normal(size=(n_rot, 3))
        d *= (np.radians(spread_deg) * rng.uniform(0, 1, (n_rot, 1)) ** (1 / 3)) / np.linalg.norm(d, axis=1, keepdims=True)
        cand = (Rotation.from_rotvec(d) * Rotation.from_matrix(center)).as_matrix()
        cand[0] = center
    grid = torch.tensor(cand, dtype=torch.float32, device=dev)
    scores = torch.empty(n_rot, device=dev)
    B = 64 if dev == "cuda" else 16
    with torch.no_grad():
        for b0 in range(0, n_rot, B):
            w = torch.einsum("nij,bnj->bni", Rc, torch.einsum("bij,nj->bni", grid[b0:b0 + B], P)) + pc
            key = torch.floor(w / voxel).to(torch.int64) + 4096
            ks, _ = torch.sort((key[..., 0] * 8192 + key[..., 1]) * 8192 + key[..., 2], dim=1)
            scores[b0:b0 + B] = 1 + (ks[:, 1:] != ks[:, :-1]).sum(1)
    order = torch.argsort(scores)
    return grid[order[0]].cpu().numpy().astype(np.float64), scores[order].cpu().numpy()


def refine(frames, lts, traj, RX0, tX0, delta0, dur, iters=5, fit_delta=True):
    """Point-to-plane least squares of (rotation, lever arm, clock offset) against the other frames'
    points, correspondences rebuilt every outer iteration with a shrinking gate."""
    x = np.concatenate([Rotation.from_matrix(RX0).as_rotvec(), tX0, [delta0]])
    for it in range(iters):
        RX, tX, de = Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6], x[6]
        allp, nrm, plan, has, j, dist = _cross_frame_pairs(place(frames, lts, traj, RX, tX, de, dur))
        gate = 0.25 * (0.6 ** it) + 0.03
        src = np.where(has & (dist < gate) & (plan[j] > 0.3))[0]
        if len(src) < 100:
            break
        tgt, tn = allp[j[src]], nrm[j[src]]

        def resid(xx):
            W = np.concatenate(place(frames, lts, traj, Rotation.from_rotvec(xx[:3]).as_matrix(), xx[3:6],
                                     xx[6] if fit_delta else de, dur))
            return np.clip(np.einsum("ni,ni->n", W[src] - tgt, tn), -gate, gate)

        x = least_squares(resid, x, loss="huber", f_scale=0.02, x_scale=[0.02] * 6 + [0.01],
                          diff_step=1e-3, max_nfev=60).x
    return Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6], float(x[6])


def calibrate(lidar_frames, lts, traj, opts, log=print):
    """lidar_frames: list of (points, u) with u = position in the full sweep (0..1). Fits on at most
    opts["calib_max_frames"] evenly spaced frames (the mount and clock are the same in all of them) and
    reports the sharpness on all frames: on a sparse subset fewer, far-apart frames overlap, which reads
    about twice as high (job c53ef32c: 3.15 cm on 80 frames, 1.64 cm on all 580 for the same calibration)."""
    every = []
    rng = np.random.default_rng(0)
    for p, u in lidar_frames:
        if len(p) > 3000:
            i = np.sort(rng.choice(len(p), 3000, replace=False))
            p, u = p[i], u[i]
        every.append((p, u))
    lts_all = lts
    sub = every
    n_max = int(opts.get("calib_max_frames") or len(every))
    if len(every) > n_max:
        pick = np.unique(np.linspace(0, len(every) - 1, n_max).round().astype(int))
        sub = [every[i] for i in pick]
        lts = lts[pick]
        log(f"calibration on {len(pick)} of the LiDAR frames")
    t0 = time.time()
    RX0, scores = search_rotation(sub, lts, traj, 0.46, 0.0, int(opts["rotation_samples"]))
    # the global grid is ~8 deg apart and point-to-plane refinement converges poorly from there, so
    # narrow down with the same score on finer voxels first
    for spread, vox in ((10.0, 0.06), (3.0, 0.04), (1.0, 0.03)):
        RX0, _ = search_rotation(sub, lts, traj, 0.46, 0.0, 3000, voxel=vox, center=RX0, spread_deg=spread)
    log(f"rotation search: best {scores[0]:.0f} voxels vs median {np.median(scores):.0f} ({time.time() - t0:.0f} s)")
    best = None
    for dur in opts["sweep_s_candidates"]:
        for delta in opts["offset_s_candidates"]:
            RX, tX, de = refine(sub, lts, traj, RX0, np.zeros(3), delta, dur, iters=2, fit_delta=False)
            sh = sharpness(sub, lts, traj, RX, tX, de, dur)
            if best is None or sh[0] < best[0][0]:
                best = (sh, dur, delta, RX, tX)
    sh, dur, delta, RX, tX = best
    RX, tX, delta = refine(sub, lts, traj, RX, tX, delta, dur, iters=5, fit_delta=True)
    sh = sharpness(every, lts_all, traj, RX, tX, delta, dur)
    sh0 = sharpness(every, lts_all, traj, RX, tX, delta, 0.0)
    log(f"calibration: sweep {dur} s, offset {delta:+.3f} s, sharpness {sh[0]:.2f} cm on all {len(every)} frames "
        f"(no deskew {sh0[0]:.2f})")
    return {"RX": RX, "tX": tX, "delta": delta, "dur": dur, "sharpness_cm": sh, "sharpness_no_deskew_cm": sh0,
            "search_best_voxels": float(scores[0]), "search_median_voxels": float(np.median(scores)),
            "frames_fitted": len(sub), "frames_scored": len(every)}


# ── Cloud, colour ────────────────────────────────────────────────────────────

def remove_outliers(xyz, k, std_ratio):
    d, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    m = d[:, 1:].mean(1)
    return m <= m.mean() + std_ratio * m.std()


def undistort_frames(names, src_dir, dst_dir, colmap_cam, intr):
    """Undistorted copies (no EXIF) + the pinhole intrinsics they follow."""
    import cv2
    dst_dir.mkdir(parents=True, exist_ok=True)
    W, H = int(intr["w"]), int(intr["h"])
    if colmap_cam is not None and colmap_cam[0] == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = colmap_cam[3][:8]
        W, H = colmap_cam[1], colmap_cam[2]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        dist = np.array([k1, k2, p1, p2])
        Knew, _ = cv2.getOptimalNewCameraMatrix(K, dist, (W, H), 0.0, (W, H))
        m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, Knew, (W, H), cv2.CV_32FC1)
    else:
        Knew = np.array([[intr["fl_x"], 0, intr["cx"]], [0, intr["fl_y"], intr["cy"]], [0, 0, 1]])
        m1 = m2 = None
    for n in names:
        im = cv2.imread(str(src_dir / n), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if m1 is not None:
            im = cv2.remap(im, m1, m2, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(dst_dir / n), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"fl_x": float(Knew[0, 0]), "fl_y": float(Knew[1, 1]), "cx": float(Knew[0, 2]), "cy": float(Knew[1, 2]),
            "w": W, "h": H}


def colorize(pts, names, poses, img_dir, K, zb_scale=4):
    """Depth-tested, 1/z^2-weighted mean colour over all frames that see each point. Returns
    (rgb float 0..1, number of frames that saw the point)."""
    import cv2
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    P = torch.tensor(pts, dtype=torch.float32, device=dev)
    acc = torch.zeros((len(P), 3), device=dev)
    wsum = torch.zeros(len(P), device=dev)
    nview = torch.zeros(len(P), dtype=torch.int32, device=dev)
    fx, fy, cx, cy, W, H = K["fl_x"], K["fl_y"], K["cx"], K["cy"], int(K["w"]), int(K["h"])
    w2, h2 = W // zb_scale, H // zb_scale
    with torch.no_grad():
        for n, M in zip(names, poses):
            c2w = M.copy(); c2w[:3, :3] = c2w[:3, :3] @ FLIP  # -> OpenCV camera axes
            Rcw = torch.tensor(c2w[:3, :3].T, dtype=torch.float32, device=dev)
            tcw = -Rcw @ torch.tensor(c2w[:3, 3], dtype=torch.float32, device=dev)
            q = P @ Rcw.T + tcw
            z = q[:, 2]
            u = fx * q[:, 0] / z + cx
            v = fy * q[:, 1] / z + cy
            idx = torch.nonzero((z > 0.2) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)).squeeze(1)
            if len(idx) == 0:
                continue
            pix = (v[idx] / zb_scale).long().clamp(0, h2 - 1) * w2 + (u[idx] / zb_scale).long().clamp(0, w2 - 1)
            zb = torch.full((w2 * h2,), 1e9, device=dev)
            zb.scatter_reduce_(0, pix, z[idx], reduce="amin")
            zb = -torch.nn.functional.max_pool2d(-zb.view(1, 1, h2, w2), 3, 1, 1).view(-1)
            idx = idx[z[idx] <= zb[pix] * 1.03 + 0.03]
            img = cv2.cvtColor(cv2.imread(str(img_dir / n)), cv2.COLOR_BGR2RGB)
            img = torch.tensor(img, dtype=torch.float32, device=dev).permute(2, 0, 1)[None] / 255.0
            g = torch.stack([u[idx] / (W - 1) * 2 - 1, v[idx] / (H - 1) * 2 - 1], -1).view(1, -1, 1, 2)
            col = torch.nn.functional.grid_sample(img, g, align_corners=True).view(3, -1).T
            w = 1.0 / z[idx] ** 2
            acc[idx] += col * w[:, None]
            wsum[idx] += w
            nview[idx] += 1
    return (acc / wsum.clamp_min(1e-9)[:, None]).clamp(0, 1).cpu().numpy(), nview.cpu().numpy()


def write_transforms(path: Path, names, poses, K, src):
    intr = dict(fl_x=K["fl_x"], fl_y=K["fl_y"], cx=K["cx"], cy=K["cy"], w=int(K["w"]), h=int(K["h"]),
                k1=0.0, k2=0.0, p1=0.0, p2=0.0)
    frames = [dict(file_path=f"images/{n}", transform_matrix=M.tolist(), pose_source=s, **intr)
              for n, M, s in zip(names, poses, src)]
    path.write_text(json.dumps(dict(camera_model="OPENCV", **intr, ply_file_path="points3d.ply", frames=frames),
                               indent=1), encoding="utf-8")


# ── Pipeline (sync core, testable without the server) ────────────────────────

def build_cloud(scan: dict, images_dir: Path, colmap_txt: Optional[Path], work: Path, opts: dict, log=print) -> dict:
    """Everything after SfM: poses, calibration, cloud, colour, undistorted frames. Returns a dict with
    the cloud (xyz, rgb, nview), poses, intrinsics, the Sim3 and the report."""
    report = {"frames": len(scan["names"]), "lidar_frames": len(scan["lidar_paths"]),
              "transforms_layout": scan["layout"]}
    colmap_c2w, colmap_cam = {}, None
    if colmap_txt is not None:
        cams, imgs = read_colmap_txt(colmap_txt)
        colmap_c2w = {n: c for n, (c, _) in imgs.items()}
        if cams:
            colmap_cam = max(cams.values(), key=lambda c: c[1] * c[2])
            if len(cams) > 1:
                log(f"warning: {len(cams)} COLMAP cameras, using one for undistortion")
    focal_note = None
    if colmap_cam is not None:
        fx, fy = colmap_cam[3][0], colmap_cam[3][1] if colmap_cam[0] in ("OPENCV", "PINHOLE", "FULL_OPENCV") else colmap_cam[3][0]
        tol = float(opts["colmap_max_focal_ratio_error"])
        if abs(fx / scan["intr"]["fl_x"] - 1) > tol or abs(fy / fx - 1) > tol:
            focal_note = {"colmap_fx": float(fx), "colmap_fy": float(fy), "arkit_fx": scan["intr"]["fl_x"]}
            log(f"COLMAP intrinsics rejected (fx {fx:.0f}, fy {fy:.0f} vs ARKit {scan['intr']['fl_x']:.0f}): using ARKit poses")
            colmap_c2w, colmap_cam = {}, None
    poses, src, sim3, pstats = fuse_poses(scan, colmap_c2w, opts["min_registered_fraction"],
                                          float(opts["colmap_max_rotation_deg"]), float(opts["colmap_max_centre_m"]))
    if focal_note:
        pstats["pose_source"] = "arkit (COLMAP intrinsics implausible)"
        pstats["colmap_intrinsics_rejected"] = focal_note
    report["poses"] = pstats
    if sim3 is None:
        colmap_cam = None  # COLMAP's intrinsics belong to a model we are not using
    log(f"poses: {pstats['pose_source']}, {pstats['colmap_registered']}/{pstats['frames']} frames registered by COLMAP")
    traj = Traj(scan["t"], poses)

    # LiDAR frames inside the camera time span
    keep = (scan["lidar_t"] >= scan["t"][0] - 0.5) & (scan["lidar_t"] <= scan["t"][-1] + 0.5)
    lts = scan["lidar_t"][keep]
    paths = [p for p, k in zip(scan["lidar_paths"], keep) if k]
    if len(paths) < 3:
        raise ValueError(f"only {len(paths)} LiDAR frames fall inside the camera's time span")
    frames = []
    for p in paths:
        x = parse_lidar_frame(p)
        u = np.linspace(0.0, 1.0, len(x))  # scan order = time order inside the sweep
        r = np.linalg.norm(x, axis=1)
        m = r > float(opts["min_range_m"])
        if opts.get("max_range_m"):
            m &= r < float(opts["max_range_m"])
        frames.append((x[m], u[m]))
    span = scan["t"][-1] - scan["t"][0]
    report["lidar_time_coverage"] = float(np.clip((lts[-1] - lts[0]) / max(span, 1e-6), 0, 1))
    report["lidar_frames_used"] = len(frames)

    cal = calibrate(frames, lts, traj, opts, log)
    report["calibration"] = {
        "lidar_to_camera_rotvec_deg": np.degrees(Rotation.from_matrix(cal["RX"]).as_rotvec()).round(3).tolist(),
        "lidar_to_camera_rotation_deg": float(np.degrees(Rotation.from_matrix(cal["RX"]).magnitude())),
        "lever_arm_cm": (cal["tX"] * 100).round(2).tolist(),
        "clock_offset_s": round(cal["delta"], 4), "sweep_s": cal["dur"],
        "sharpness_cm": {"median": round(cal["sharpness_cm"][0], 3), "p90": round(cal["sharpness_cm"][1], 3)},
        "sharpness_without_deskew_cm": {"median": round(cal["sharpness_no_deskew_cm"][0], 3),
                                        "p90": round(cal["sharpness_no_deskew_cm"][1], 3)},
        "rotation_search_voxels": {"best": cal["search_best_voxels"], "median": cal["search_median_voxels"]},
        "frames_fitted": cal["frames_fitted"], "sharpness_frames": cal["frames_scored"],
        "matrix_lidar_to_camera": np.vstack([np.hstack([cal["RX"], cal["tX"][:, None]]), [0, 0, 0, 1]]).tolist(),
    }
    full = place(frames, lts, traj, cal["RX"], cal["tX"], cal["delta"], cal["dur"])
    xyz = np.concatenate(full)
    ok = remove_outliers(xyz, int(opts["sor_k"]), float(opts["sor_std_ratio"]))
    xyz = xyz[ok]
    log(f"cloud: {ok.size} points placed, {xyz.shape[0]} after outlier removal")

    K = undistort_frames(scan["names"], images_dir, work / "undistorted", colmap_cam, scan["intr"])
    rgb, nview = colorize(xyz, scan["names"], poses, work / "undistorted", K)
    seen = nview > 0
    log(f"colour: {seen.mean() * 100:.1f} % of the points seen by a frame (median {np.median(nview[seen]) if seen.any() else 0:.0f} frames)")
    report["points"] = {"placed": int(ok.size), "after_outlier_removal": int(xyz.shape[0]),
                        "seen_by_a_frame_pct": round(float(seen.mean() * 100), 2),
                        "median_frames_per_point": float(np.median(nview[seen])) if seen.any() else 0.0}
    report["intrinsics_pinhole"] = K
    report["lens_from_colmap"] = colmap_cam[3].round(6).tolist() if colmap_cam is not None else None
    return {"xyz": xyz.astype(np.float32), "rgb": rgb, "nview": nview, "poses": poses, "src": src, "K": K,
            "sim3": sim3, "report": report, "calibration": cal}


def init_cloud(res: dict, colmap_txt: Optional[Path], opts: dict, hybrid_opts: dict):
    """GS initialisation: LiDAR points (seen, or all with neighbour colours) + COLMAP's sparse points
    moved into the ARKit frame where the LiDAR has nothing nearby. Returns (xyz, rgb uint8, log_scales|None, stats)."""
    xyz, rgb, nview = res["xyz"], res["rgb"], res["nview"]
    seen = nview > 0
    if opts["init_points"] == "all" and seen.any() and (~seen).any():
        _, nn = cKDTree(xyz[seen]).query(xyz[~seen], k=8, workers=-1)
        rgb = rgb.copy()
        rgb[~seen] = rgb[seen][nn].mean(1)
        L, LC = xyz, rgb
    else:
        L, LC = xyz[seen], rgb[seen]
    LC = (LC * 255).round().astype(np.uint8)
    cxyz = np.zeros((0, 3), np.float32)
    crgb = np.zeros((0, 3), np.uint8)
    if colmap_txt is not None and res["sim3"] is not None and (colmap_txt / "points3D.txt").exists():
        cxyz, crgb, track = _parse_points3d_txt(colmap_txt / "points3D.txt")
        s, R, t = res["sim3"]
        keep = track >= int(opts["colmap_min_track_length"])
        cxyz, crgb = (s * cxyz[keep].astype(np.float64) @ R.T + t).astype(np.float32), crgb[keep]
        cams = res["poses"][:, :3, 3]
        box = np.vstack([L, cams])
        lo, hi = box.min(0), box.max(0)
        mg = 0.5 * (hi - lo)
        inb = np.all((cxyz >= lo - mg) & (cxyz <= hi + mg), axis=1)
        cxyz, crgb = cxyz[inb], crgb[inb]
    n_lidar = len(L)
    cap = int(opts.get("max_init_points") or 0)
    if cap and len(L) + len(cxyz) > cap:
        keep = voxel_thin(L, max(cap - len(cxyz), cap // 2))
        L, LC = L[keep], LC[keep]
    n_lidar_capped = len(L)
    if len(cxyz) and len(L):
        spacing = float(cKDTree(L).query(L[:: max(1, len(L) // 200000)], k=2, workers=-1)[0][:, 1].mean())
        d, _ = cKDTree(cxyz).query(L, k=1, workers=-1)
        far = d > 1.5 * spacing
        L, LC = L[far], LC[far]
    X = np.concatenate([L, cxyz]) if len(cxyz) else L
    XC = np.concatenate([LC, crgb]) if len(cxyz) else LC
    scales = None
    if hybrid_opts.get("init_scale_clamp_enabled", True):
        scales = _compute_density_clamped_log_scales(X, hybrid_opts.get("init_scale_clamp_percentile", 90.0))
    return X, XC, scales, {"lidar_points": int(n_lidar), "lidar_points_after_cap": int(n_lidar_capped),
                           "lidar_points_kept": int(len(L)), "colmap_points": int(len(cxyz)), "total": int(len(X))}


def voxel_thin(xyz: np.ndarray, target: int) -> np.ndarray:
    """Indices of at most `target` points, one per voxel, with the voxel size found by bisection: keeps
    even coverage (dense patches lose points, sparse ones keep theirs), unlike a random subsample."""
    if len(xyz) <= target:
        return np.arange(len(xyz))
    lo_v, hi_v = 1e-4, float(np.ptp(xyz, axis=0).max()) or 1.0
    best = None
    for _ in range(30):
        v = (lo_v * hi_v) ** 0.5
        key = np.floor((xyz - xyz.min(0)) / v).astype(np.int64)
        _, first = np.unique(key[:, 0] * 2_097_152 * 2_097_152 + key[:, 1] * 2_097_152 + key[:, 2], return_index=True)
        if len(first) > target:
            lo_v = v
        else:
            hi_v, best = v, first
            if len(first) > 0.95 * target:
                break
    if best is None:
        best = np.random.default_rng(0).choice(len(xyz), target, replace=False)
    return np.sort(best)


# ── Server glue ──────────────────────────────────────────────────────────────

class ExternalLidarProcessor:
    def __init__(self, job_manager: "JobManager"):
        self._jm = job_manager
        self._config = get_config()
        self._colmap = str(self._config.paths.colmap_exe)
        self._gpu_opt_names = None

    @staticmethod
    def scan_paths(job: "Job"):
        """(scan_dir with transforms.json + lidar_frames/, images_dir). The first run records the source in
        config["scan_path"], because config["dataset_path"] is later pointed at the training dataset."""
        if not job.config.get("scan_path"):
            src = job.config.get("dataset_path")
            job.config["scan_path"] = src if src else str(job.job_dir / "inputs" / "scan")
        scan_dir = Path(job.config["scan_path"])
        # a scan folder on disk has its own images/; uploaded frames live in the job's images dir
        images_dir = scan_dir / "images" if (scan_dir / "images").is_dir() else job.images_dir
        return scan_dir, images_dir

    async def _progress(self, job, msg, pct, status=None, stage=None):
        await self._jm.update_job_progress(
            job.job_id, status=status, message=f"External LiDAR: {msg}", overall_progress=pct,
            colmap_progress=ColmapProgress(stage=stage, message=msg) if stage else None)

    async def _run_colmap(self, args: list):
        cmd = [self._colmap] + [str(a) for a in args]
        print(f"[EXT-LIDAR] Running: {' '.join(cmd)}")
        proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        tail = []
        async for line in proc.stdout:
            text = line.decode("utf-8", errors="ignore").rstrip()
            if text:
                tail = (tail + [text])[-25:]
        await proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"COLMAP {args[0]} failed ({proc.returncode}):\n" + "\n".join(tail))
        return tail

    async def _gpu_options(self):
        """COLMAP >= 3.12 renamed SiftExtraction/SiftMatching.use_gpu to FeatureExtraction/FeatureMatching."""
        if self._gpu_opt_names is None:
            proc = await asyncio.create_subprocess_exec(self._colmap, "feature_extractor", "-h",
                                                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            out = (await proc.communicate())[0].decode("utf-8", errors="ignore")
            self._gpu_opt_names = (("--FeatureExtraction.use_gpu", "--FeatureMatching.use_gpu")
                                   if "FeatureExtraction.use_gpu" in out else
                                   ("--SiftExtraction.use_gpu", "--SiftMatching.use_gpu"))
        return self._gpu_opt_names

    async def _sfm(self, job, scan, images_dir, work: Path, opts) -> Optional[Path]:
        """COLMAP SfM; returns the TXT export of the largest sub-model, or None."""
        colmap_cfg = job.config.get("colmap", {})
        use_gpu = "1" if colmap_cfg.get("use_gpu", self._config.colmap.use_gpu) else "0"
        loop = asyncio.get_running_loop()
        sfm_images = work / "sfm_images"
        await loop.run_in_executor(None, write_exif_free_copies, scan["names"], images_dir, sfm_images)
        db, sparse = work / "sfm.db", work / "sparse"
        sparse.mkdir(parents=True, exist_ok=True)
        i = scan["intr"]
        ext_gpu, match_gpu = await self._gpu_options()
        await self._progress(job, "COLMAP feature extraction", 8.0, stage=ColmapStage.FEATURE_EXTRACTION)
        args = ["feature_extractor", "--database_path", db, "--image_path", sfm_images,
                "--ImageReader.camera_model", "OPENCV", "--ImageReader.single_camera", "1",
                "--ImageReader.camera_params", f"{i['fl_x']},{i['fl_y']},{i['cx']},{i['cy']},0,0,0,0",
                ext_gpu, use_gpu, "--SiftExtraction.max_num_features", str(opts["sift_max_features"])]
        if colmap_cfg.get("max_image_size"):
            args += ["--SiftExtraction.max_image_size", str(colmap_cfg["max_image_size"])]
        await self._run_colmap(args)
        matcher = colmap_cfg.get("matcher_type") or ("exhaustive" if len(scan["names"]) <= 400 else "sequential")
        await self._progress(job, f"COLMAP {matcher} matching", 14.0, stage=ColmapStage.FEATURE_MATCHING)
        margs = [f"{matcher}_matcher", "--database_path", db, match_gpu, use_gpu]
        if matcher == "sequential":
            margs += ["--SequentialMatching.overlap", str(colmap_cfg.get("sequential_overlap", 20))]
        await self._run_colmap(margs)
        await self._progress(job, "COLMAP mapper", 20.0, stage=ColmapStage.SPARSE_RECONSTRUCTION)
        try:
            await self._run_colmap(["mapper", "--database_path", db, "--image_path", sfm_images, "--output_path", sparse])
        except RuntimeError as e:
            logger.warning(f"COLMAP mapper failed, continuing with ARKit poses: {e}")
            return None
        best, best_n = None, 0
        for m in sorted(p for p in sparse.iterdir() if p.is_dir()):
            txt = work / f"sparse_txt_{m.name}"
            txt.mkdir(exist_ok=True)
            await self._run_colmap(["model_converter", "--input_path", m, "--output_path", txt, "--output_type", "TXT"])
            n = sum(1 for l in (txt / "images.txt").read_text().splitlines() if l and not l.startswith("#")) // 2
            if n > best_n:
                best, best_n = txt, n
        return best

    async def run(self, job: "Job") -> bool:
        """True: job left at COLMAP_DONE with config['dataset_path'] = the training dataset (train_gs), or
        completed (cloud only). False: job marked failed."""
        loop = asyncio.get_running_loop()
        opts = lidar_options(job.config)
        work = job.job_dir / "lidar_work"
        dataset = job.job_dir / "inputs" / "lidar_dataset"
        for d in (work, dataset):
            if d.exists():
                shutil.rmtree(d)
        work.mkdir(parents=True)
        out_dir = job.output_dir
        cloud_path, report_path = out_dir / "lidar_pointcloud.ply", out_dir / "lidar_report.json"
        t_start = time.time()
        try:
            scan_dir, images_dir = self.scan_paths(job)
            await self._progress(job, "reading the scan", 3.0, status=JobStatus.COLMAP_RUNNING,
                                 stage=ColmapStage.FEATURE_EXTRACTION)
            scan = await loop.run_in_executor(None, load_scan, scan_dir, images_dir)
            colmap_txt = await self._sfm(job, scan, images_dir, work, opts)
            await self._progress(job, "camera poses and LiDAR calibration", 30.0)

            def log(msg):
                print(f"[EXT-LIDAR] {msg}")

            res = await loop.run_in_executor(None, build_cloud, scan, images_dir, colmap_txt, work, opts, log)
            rgb8 = np.where((res["nview"] > 0)[:, None], (res["rgb"] * 255).round(), 128).astype(np.uint8)
            out_dir.mkdir(parents=True, exist_ok=True)
            await loop.run_in_executor(None, _write_ply_xyzrgb, cloud_path, res["xyz"], rgb8, None)
            report = res["report"]
            report["seconds_to_cloud"] = round(time.time() - t_start, 1)
            report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
            job.config.setdefault("outputs", {}).update(
                {"lidar_pointcloud": str(cloud_path), "lidar_report": str(report_path)})
            msg = (f"coloured point cloud ready: {len(res['xyz']):,} points, sharpness "
                   f"{report['calibration']['sharpness_cm']['median']:.2f} cm (GET /jobs/{{id}}/pointcloud)")
            await self._progress(job, msg, 45.0)

            if not opts["train_gs"]:
                await self._jm.mark_completed(job.job_id, None, 0)
                await self._jm.update_job_progress(job.job_id, message=f"Completed: {msg} - GS training not requested")
                return True

            hyb = job.config.get("hybrid_known_poses", {})
            X, XC, scales, istats = await loop.run_in_executor(None, init_cloud, res, colmap_txt, opts, hyb)
            (dataset / "images").parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(work / "undistorted"), str(dataset / "images"))
            write_transforms(dataset / "transforms.json", scan["names"], res["poses"], res["K"], res["src"])
            await loop.run_in_executor(None, _write_ply_xyzrgb, dataset / "points3d.ply", X, XC, scales)
            if hyb.get("overexposure_mask_enabled", True):
                await loop.run_in_executor(None, _generate_overexposure_masks, dataset / "images", dataset / "masks",
                                           hyb.get("overexposure_threshold", 250))
            report["gs_init"] = istats
            report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
            shutil.rmtree(work / "sfm_images", ignore_errors=True)
            job.config["dataset_path"] = str(dataset)
            await self._jm.update_job_progress(
                job.job_id, status=JobStatus.COLMAP_DONE, overall_progress=50.0,
                message=(f"External LiDAR: dataset ready ({istats['lidar_points_kept']:,} LiDAR + "
                         f"{istats['colmap_points']:,} COLMAP points), cloud at GET /jobs/{{id}}/pointcloud"),
                colmap_progress=ColmapProgress(stage=ColmapStage.IMAGE_UNDISTORTION, stage_progress=100.0,
                                               message="Completed"))
            return True
        except Exception as e:
            logger.exception("external_lidar failed")
            await self._jm.update_job_progress(job.job_id, status=JobStatus.COLMAP_FAILED, error=str(e),
                                               message=f"External LiDAR error: {e}")
            return False
